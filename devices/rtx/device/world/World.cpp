/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "World.h"

#include <helium/utility/IntrusivePtr.h>
#include <helium/utility/TimeStamp.h>
// ptx
#include "Intersectors_ptx.h"
#include "array/ObjectArray.h"
#include "gpu/gpu_objects.h"
#include "gpu/volumeLightMeasure.h"
#include "optix_visrtx.h"
#include "surface/Surface.h"
#include "utility/AnariTypeHelpers.h"
#include "volume/TransferFunction1D.h"
#include "world/Group.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <glm/gtc/matrix_inverse.hpp>
#include <set>

#ifdef USE_MDL
#include "material/MDL.h"
#endif // defined(USE_MDL)

namespace visrtx {

ptx_blob intersection_ptx()
{
  return {Intersectors_ptx, sizeof(Intersectors_ptx)};
}

// Helper functions ///////////////////////////////////////////////////////////

// Build input over the first `numInstances` entries of the array. A prefix
// rather than a separate buffer: the light-proxy instance is appended LAST by
// populateOptixInstances, so dropping it is a count, not a copy.
static std::vector<OptixBuildInput> createOBI(
    HostDeviceArray<OptixInstance> &optixInstances, size_t numInstances)
{
  auto optixInstancesDevice = optixInstances.deviceSpan();

  if (numInstances == 0 || optixInstancesDevice.size() == 0)
    return {};

  OptixBuildInput buildInput{};

  buildInput.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
  buildInput.instanceArray.instances = (CUdeviceptr)optixInstancesDevice.data();
  buildInput.instanceArray.numInstances = numInstances;

  return {buildInput};
}

static std::vector<OptixBuildInput> createOBI(
    HostDeviceArray<OptixInstance> &optixInstances)
{
  return createOBI(optixInstances, optixInstances.deviceSpan().size());
}

// World definitions //////////////////////////////////////////////////////////

World::World(DeviceGlobalState *d)
    : Object(ANARI_WORLD, d),
      m_zeroSurfaceData(this),
      m_zeroVolumeData(this),
      m_zeroLightData(this),
      m_instanceData(this)
{
  m_zeroGroup = new Group(d);
  m_zeroInstance = new Instance(d);

  m_zeroInstance->setParamDirect("group", m_zeroGroup.ptr);
  // Internal objects never pass through anariCommitParameters(): mirror
  // staging into the committed snapshot so a later buffered re-commit
  // (running under a ReadCommittedScope) doesn't read an empty one.
  m_zeroInstance->snapshotParameters();
  m_zeroInstance->commitParameters();
  m_zeroInstance->finalize();

  // never any public ref to these objects
  m_zeroGroup->refDec(helium::RefType::PUBLIC);
  m_zeroInstance->refDec(helium::RefType::PUBLIC);
}

World::~World() = default;

bool World::getProperty(const std::string_view &name,
    ANARIDataType type,
    void *ptr,
    uint64_t size,
    uint32_t flags)
{
  if (name == "bounds" && type == ANARI_FLOAT32_BOX3) {
    if (flags & ANARI_WAIT) {
      deviceState()->commitBuffer.flush();
      rebuildWorld();
    }
    if (preparationFailed())
      return false;
    auto bounds = m_surfaceBounds;
    bounds.extend(m_volumeBounds);
    std::memcpy(ptr, &bounds, sizeof(bounds));
    return true;
  }

  // Light instances after the build: authored lights plus synthesized Geometry
  // Lights (m_instanceLightGPUData). The framebuffer cannot distinguish a
  // non-emissive surface from a zero-radiance light, so tests assert the
  // exclusion here.
  bool volumeCount = false;
#ifdef VISRTX_TEST_VOLUME_EMITTER_SNAPSHOT
  volumeCount = name == "visrtx.test.volumeEmitterCount";
#endif
  if ((name == "numLightInstances" || volumeCount) && type == ANARI_UINT32) {
    if (flags & ANARI_WAIT) {
      deviceState()->commitBuffer.flush();
      rebuildWorld();
    }
    if (preparationFailed())
      return false;
    const auto count = uint32_t(
        volumeCount ? m_volumeEmitters.size() : m_instanceLightGPUData.size());
    std::memcpy(ptr, &count, sizeof(count));
    return true;
  }

  return Object::getProperty(name, type, ptr, size, flags);
}

void World::commitParameters()
{
  m_zeroSurfaceData = getParamObject<ObjectArray>("surface");
  m_zeroVolumeData = getParamObject<ObjectArray>("volume");
  m_zeroLightData = getParamObject<ObjectArray>("light");
  m_instanceData = getParamObject<ObjectArray>("instance");
}

void World::finalize()
{
  const bool addZeroInstance =
      m_zeroSurfaceData || m_zeroVolumeData || m_zeroLightData;
  if (addZeroInstance)
    reportMessage(ANARI_SEVERITY_DEBUG, "visrtx::World will add zero instance");

  if (m_zeroSurfaceData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World found %zu surfaces in zero instance",
        m_zeroSurfaceData->totalSize());
    m_zeroGroup->setParamDirect("surface", getParamDirect("surface"));
  } else
    m_zeroGroup->removeParam("surface");

  if (m_zeroVolumeData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World found %zu volumes in zero instance",
        m_zeroVolumeData->totalSize());
    m_zeroGroup->setParamDirect("volume", getParamDirect("volume"));
  } else
    m_zeroGroup->removeParam("volume");

  if (m_zeroLightData) {
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World found %zu lights in zero instance",
        m_zeroLightData->totalSize());
    m_zeroGroup->setParamDirect("light", getParamDirect("light"));
  } else
    m_zeroGroup->removeParam("light");

  m_zeroInstance->setParam("id", getParam<uint32_t>("id", ~0u));
  m_zeroInstance->snapshotParameters(); // internal object, see World()
  // Re-commit explicitly: the zero instance observes nothing, so no buffered
  // re-commit would ever consume the staged id (it stayed at the ctor default
  // before this).
  m_zeroInstance->commitParameters();
  m_zeroInstance->finalize();

  m_zeroGroup->snapshotParameters(); // internal object, see World()
  m_zeroGroup->commitParameters();
  m_zeroGroup->finalize();

  m_instances.clear();

  if (m_instanceData) {
    std::for_each(m_instanceData->handlesBegin(),
        m_instanceData->handlesEnd(),
        [&](auto *o) {
          if (o && o->isValid())
            m_instances.push_back((Instance *)o);
        });
  }

  if (addZeroInstance)
    m_instances.push_back(m_zeroInstance.ptr);

  m_objectUpdates.lastTLASBuild = 0;
  m_objectUpdates.lastBLASCheck = 0;
}

WorldGPUData World::gpuData() const
{
  WorldGPUData retval;

  retval.surfaceInstances = m_instanceSurfaceGPUData.dataDevice();
  retval.numSurfaceInstances = m_instanceSurfaceGPUData.size();
  retval.surfacesTraversable = m_traversableSurfaces;

  retval.volumeEmitters = m_volumeEmitters.dataDevice();
  retval.numVolumeEmitters = m_volumeEmitters.size();
  retval.hasTraversalOwnedVolumeSource = m_hasTraversalOwnedVolumeSource;
  retval.volumeInstances = m_instanceVolumeGPUData.dataDevice();
  retval.numVolumeInstances = m_instanceVolumeGPUData.size();
  retval.volumesTraversable = m_traversableVolumes;

  retval.lightInstances = m_instanceLightGPUData.dataDevice();
  retval.numLightInstances = m_instanceLightGPUData.size();

  retval.hdriLightInstances = m_instanceHdriLightGPUData.dataDevice();
  retval.numHdriLightInstances = m_instanceHdriLightGPUData.size();

  retval.lightProxies = m_lightProxyGPUData.dataDevice();
  retval.numLightProxies = m_lightProxyGPUData.size();

  retval.lightPickCdf = m_lightPickCdf.dataDevice();
  retval.lightPickDelta = m_lightPickDelta.dataDevice();
  retval.totalLightPower = m_totalLightPower;
  retval.hdriPower = m_hdriPower;
  retval.sceneRadius = m_sceneRadius;

  return retval;
}

bool World::preparationFailed() const
{
  if (m_bvhBuildFailed)
    return true;
  for (auto *instance : m_instances) {
    if (instance->group()->preparationFailed())
      return true;
  }
  return false;
}

void World::rebuildWorld()
{
  if (!deviceState()->preparation.collect())
    return;
  if (m_bvhBuildFailed)
    m_objectUpdates.lastTLASBuild = 0;
  m_bvhBuildFailed = false;
  const auto &state = *deviceState();

  const auto &updates = state.objectUpdates;
  const auto lastCheck = m_objectUpdates.lastBLASCheck;
  if (updates.lastSurfaceBLASChange >= lastCheck
      || updates.lastVolumeBLASChange >= lastCheck
      || updates.lastLightSetChange >= lastCheck) {
    m_objectUpdates.lastTLASBuild = 0; // BLAS changed, so need to build TLAS
    if (!rebuildBLASs())
      return;
  } else if (preparationFailed()) {
    // No step ran to report a result, so ask. A failure can outlast the BLAS
    // check: area data collected for a Geometry Light fails its geometry after
    // the check advanced, and a group shared with another owner can fail there.
    return;
  }

  if (m_objectUpdates.lastTLASBuild <= state.objectUpdates.lastTLASChange) {
    m_surfaceBounds = box3();
    m_volumeBounds = box3();
    m_illuminatedBounds = box3();
    m_traversableSurfaces = {};
    m_traversableVolumes = {};

    // Light instances and their proxies must exist BEFORE the surfaces TLAS is
    // populated: the proxy BLAS is instanced into that TLAS. Their Pick Power
    // is deliberately NOT computed here -- it is scaled by the scene radius,
    // which only exists once the TLAS has been built. See buildLightPickCdf().
    if (!buildInstanceLightGPUData() || !buildLightProxies()
        || !populateOptixInstances())
      return;
    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World building surface BVH over %zu instances",
        m_optixSurfaceInstances.size());
    if (!buildOptixBVH(createOBI(m_optixSurfaceInstances),
            m_bvhSurfaces,
            m_traversableSurfaces,
            m_surfaceBounds,
            this)) {
      m_bvhBuildFailed = true;
      return;
    }
    reportMessage(
        ANARI_SEVERITY_DEBUG, "visrtx::World building surface gpu data");
    buildInstanceSurfaceGPUData();

    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World building volume BVH over %zu instances",
        m_optixVolumeInstances.size());
    if (!buildOptixBVH(createOBI(m_optixVolumeInstances),
            m_bvhVolumes,
            m_traversableVolumes,
            m_volumeBounds,
            this)) {
      m_bvhBuildFailed = true;
      return;
    }
    reportMessage(
        ANARI_SEVERITY_DEBUG, "visrtx::World building volume gpu data");
    buildInstanceVolumeGPUData();

    // Both TLASs have reported their bounds, so the extent of the illuminated
    // scene can be resolved and the infinite lights weighted against it.
    if (!buildIlluminatedBounds())
      return;
    buildLightPickCdf();
    // These records are consumed only by tracing, not by the intervening BVH
    // builds. Upload their final values together, including proxy flag edits.
    if (!uploadArrays(m_instanceSurfaceGPUData,
            m_instanceVolumeGPUData,
            m_volumeEmitters,
            m_instanceLightGPUData,
            m_instanceHdriLightGPUData,
            m_lightProxyGPUData,
            m_lightPickCdf,
            m_lightPickDelta))
      return;

    reportMessage(ANARI_SEVERITY_DEBUG,
        "visrtx::World finished building world over %zu instances",
        m_instances.size());

    m_objectUpdates.lastTLASBuild = helium::newTimeStamp();
  }
}

bool World::populateOptixInstances()
{
  m_numTriangleInstances = 0;
  m_numCurveInstances = 0;
  m_numUserInstances = 0;
  m_numVolumeInstances = 0;

  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    const auto *group = inst->group();
    const size_t numTransforms = inst->numTransforms();
    if (group->containsTriangleGeometry())
      m_numTriangleInstances += numTransforms;
    if (group->containsCurveGeometry())
      m_numCurveInstances += numTransforms;
    if (group->containsUserGeometry())
      m_numUserInstances += numTransforms;
    if (group->containsVolumes())
      m_numVolumeInstances += numTransforms;
  });

  // The light-proxy BLAS rides in the surfaces TLAS as ONE extra instance,
  // behind a visibility mask (ADR 0009). It is deliberately not a surface
  // instance: buildInstanceSurfaceGPUData's array and its cursor invariant stay
  // exactly as they were.
  const bool hasLightProxies = m_traversableLightProxies != 0;

  m_numGeometrySurfaceInstances =
      m_numTriangleInstances + m_numCurveInstances + m_numUserInstances;

  m_optixSurfaceInstances.resize(
      m_numGeometrySurfaceInstances + (hasLightProxies ? 1 : 0), false);
  m_optixVolumeInstances.resize(m_numVolumeInstances, false);

  auto prepInstance = [](auto &i,
                          int instID,
                          size_t t,
                          auto handle,
                          int sbtOffset) -> OptixInstance {
    OptixInstance inst{};

    mat3x4 xfm = glm::transpose(i->xfm(t));
    std::memcpy(inst.transform, &xfm, sizeof(xfm));

    auto *group = i->group();
    inst.traversableHandle = handle;
    inst.flags = OPTIX_INSTANCE_FLAG_NONE;
    inst.instanceId = instID;
    inst.sbtOffset = sbtOffset;
    inst.visibilityMask = VISRTX_MASK_GEOMETRY;

    return inst;
  };

  int instID = 0;
  int instVolID = 0;
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    const auto *group = inst->group();
    auto *osi = m_optixSurfaceInstances.dataHost();
    auto *ovi = m_optixVolumeInstances.dataHost();
    for (size_t t = 0; t < inst->numTransforms(); t++) {
      if (group->containsTriangleGeometry()) {
        osi[instID] = prepInstance(inst,
            instID,
            t,
            group->optixTraversableTriangle(),
            SBT_TRIANGLE_OFFSET);
        instID++;
      }
      if (group->containsCurveGeometry()) {
        osi[instID] = prepInstance(
            inst, instID, t, group->optixTraversableCurve(), SBT_CURVE_OFFSET);
        instID++;
      }
      if (group->containsUserGeometry()) {
        osi[instID] = prepInstance(
            inst, instID, t, group->optixTraversableUser(), SBT_CUSTOM_OFFSET);
        instID++;
      }
      if (group->containsVolumes()) {
        ovi[instVolID] = prepInstance(inst,
            instVolID,
            t,
            group->optixTraversableVolume(),
            SBT_CUSTOM_OFFSET);
        instVolID++;
      }
    }
  });

  if (hasLightProxies) {
    // One instance covering the whole proxy BLAS. Identity transform: proxy
    // AABBs were built in world space already, since each proxy carries its own
    // light's instance transform.
    //
    // The mask is the union of both proxy bits. Per-light `visible` is resolved
    // per primitive at intersection time rather than by splitting the BLAS in
    // two: toggling `visible` then never rebuilds an acceleration structure.
    OptixInstance &proxyInstance = m_optixSurfaceInstances.dataHost()[instID];
    proxyInstance = OptixInstance{};
    const mat3x4 identity = glm::transpose(mat4(1.f));
    std::memcpy(proxyInstance.transform, &identity, sizeof(identity));
    proxyInstance.traversableHandle = m_traversableLightProxies;
    proxyInstance.flags = OPTIX_INSTANCE_FLAG_NONE;
    proxyInstance.instanceId = instID;
    proxyInstance.sbtOffset = SBT_LIGHT_PROXY_OFFSET;
    proxyInstance.visibilityMask =
        VISRTX_MASK_LIGHT_PROXY_VISIBLE | VISRTX_MASK_LIGHT_PROXY_HIDDEN;
    instID++;
  }

  return uploadArrays(m_optixSurfaceInstances, m_optixVolumeInstances);
}

bool World::rebuildBLASs()
{
  reportMessage(ANARI_SEVERITY_DEBUG, "visrtx::World rebuilding BLASs");

  // A failure does not stop the rest: the next attempt then finds every other
  // group already built.
  bool rebuilt = true;
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    const bool surfacesBuilt = group->rebuildSurfaceBVHs();
    const bool volumesBuilt = group->rebuildVolumeBVH();
    group->rebuildLights();
    if (!surfacesBuilt || !volumesBuilt)
      rebuilt = false;
  });

  // Only a check that found nothing failed is remembered, so the next
  // rebuildWorld() comes back here until every group builds.
  if (rebuilt)
    m_objectUpdates.lastBLASCheck = helium::newTimeStamp();
  return rebuilt;
}

void World::buildInstanceSurfaceGPUData()
{
  m_instanceSurfaceGPUData.resize(
      m_numTriangleInstances + m_numCurveInstances + m_numUserInstances, false);

  auto makeInstanceGPUData = [](const DeviceObjectIndex *s,
                                 const UniformAttributes &ua,
                                 uint32_t id,
                                 uint32_t arrayOffset = 0) {
    InstanceSurfaceGPUData retval;

    retval.surfaces = s;
    retval.attrUniform[0] = ua.attribute0.value_or(vec4(0, 0, 0, 1));
    retval.attrUniformPresent[0] = ua.attribute0.has_value();
    retval.attrUniform[1] = ua.attribute1.value_or(vec4(0, 0, 0, 1));
    retval.attrUniformPresent[1] = ua.attribute1.has_value();
    retval.attrUniform[2] = ua.attribute2.value_or(vec4(0, 0, 0, 1));
    retval.attrUniformPresent[2] = ua.attribute2.has_value();
    retval.attrUniform[3] = ua.attribute3.value_or(vec4(0, 0, 0, 1));
    retval.attrUniformPresent[3] = ua.attribute3.has_value();
    retval.attrUniform[4] = ua.color.value_or(vec4(0, 0, 0, 1));
    retval.attrUniformPresent[4] = ua.color.has_value();

    constexpr const auto setupUniformArray =
        [](const helium::IntrusivePtr<Array1D> &array) -> AttributeData {
      AttributeData ad = {};
      if (array.ptr) {
        ad.type = array->elementType();
        ad.data = array->dataGPU();
        ad.numChannels = numANARIChannels(array->elementType());
      }
      return ad;
    };

    retval.attrUniformArrayPresent[0] = ua.attribute0Array.ptr != nullptr;
    retval.attrUniformArray[0] = setupUniformArray(ua.attribute0Array);
    retval.attrUniformArrayPresent[1] = ua.attribute1Array.ptr != nullptr;
    retval.attrUniformArray[1] = setupUniformArray(ua.attribute1Array);
    retval.attrUniformArrayPresent[2] = ua.attribute2Array.ptr != nullptr;
    retval.attrUniformArray[2] = setupUniformArray(ua.attribute2Array);
    retval.attrUniformArrayPresent[3] = ua.attribute3Array.ptr != nullptr;
    retval.attrUniformArray[3] = setupUniformArray(ua.attribute3Array);
    retval.attrUniformArrayPresent[4] = ua.colorArray.ptr != nullptr;
    retval.attrUniformArray[4] = setupUniformArray(ua.colorArray);

    retval.id = id;
    retval.localArrayId = arrayOffset;

    return retval;
  };

  int instID = 0;
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    auto *sd = m_instanceSurfaceGPUData.dataHost();

    for (size_t t = 0; t < inst->numTransforms(); t++) {
      auto id = inst->userID(t);

      const mat4 o2wMat4 = mat4(inst->xfm(t));
      const mat3x4 o2w = glm::transpose(mat4x3(o2wMat4));
      const mat3x4 w2o = glm::transpose(mat4x3(glm::affineInverse(o2wMat4)));

      auto assignXfm = [&](InstanceSurfaceGPUData &g) {
        g.objectToWorld = o2w;
        g.worldToObject = w2o;
      };

      if (group->containsTriangleGeometry()) {
        sd[instID] =
            makeInstanceGPUData(group->surfaceTriangleGPUIndices().data(),
                inst->uniformAttributes(),
                id,
                t);
        assignXfm(sd[instID]);
        ++instID;
      }
      if (group->containsCurveGeometry()) {
        sd[instID] = makeInstanceGPUData(group->surfaceCurveGPUIndices().data(),
            inst->uniformAttributes(),
            id,
            t);
        assignXfm(sd[instID]);
        ++instID;
      }
      if (group->containsUserGeometry()) {
        sd[instID] = makeInstanceGPUData(group->surfaceUserGPUIndices().data(),
            inst->uniformAttributes(),
            id,
            t);
        assignXfm(sd[instID]);
        ++instID;
      }
    }
  });

  // Published with the other tracing records at the end of rebuildWorld().
}

void World::buildInstanceVolumeGPUData()
{
  m_instanceVolumeGPUData.resize(m_numVolumeInstances, false);
  std::vector<VolumeEmitterGPUData> emitters;
  m_hasTraversalOwnedVolumeSource = false;

  int instID = 0;
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    auto *vd = m_instanceVolumeGPUData.dataHost();
    if (!group->containsVolumes() || !inst->numTransforms())
      return;
    const auto &volumes = group->volumes();
    if (!m_hasTraversalOwnedVolumeSource)
      m_hasTraversalOwnedVolumeSource = std::any_of(volumes.begin(),
          volumes.end(),
          [](const Volume *v) {
            return dynamic_cast<const TransferFunction1D *>(v) != nullptr;
          });
    for (size_t t = 0; t < inst->numTransforms(); t++) {
      auto id = inst->userID(t);

      const mat4 o2wMat4 = mat4(inst->xfm(t));
      const mat3x4 o2w = glm::transpose(mat4x3(o2wMat4));
      const mat3x4 w2o =
          glm::transpose(mat4x3(glm::affineInverse(glm::dmat4(o2wMat4))));

      InstanceVolumeGPUData g;
      g.objectToWorld = o2w;
      g.worldToObject = w2o;
      g.volumes = group->volumeGPUIndices().data();
      g.id = id;
#ifdef USE_MDL
      bool finiteInverse = true;
      for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col)
          finiteInverse &= std::isfinite(w2o[row][col]);
      // Snapshot in TLAS/GAS order, independent of camera and point radiance.
      for (uint32_t k = 0; k < volumes.size(); ++k) {
        const auto *volume = volumes[k];
        if (!volume->isVolumeEmitter())
          continue;
        const auto bounds = volume->bounds();
        const double v =
            volumeLightMeasure(o2wMat4, bounds.lower, bounds.upper);
        if (v > 0. && finiteInverse)
          emitters.push_back({uint32_t(instID), k, v});
        else
          m_hasTraversalOwnedVolumeSource = true;
      }
#endif
      vd[instID++] = g;
    }
  });

#ifdef VISRTX_TEST_VOLUME_EMITTER_LIMIT
  if (emitters.size() > VISRTX_TEST_VOLUME_EMITTER_LIMIT) {
    emitters.resize(VISRTX_TEST_VOLUME_EMITTER_LIMIT);
    m_hasTraversalOwnedVolumeSource = true;
  }
#endif
  m_volumeEmitters.resize(emitters.size(), false);
  std::copy(emitters.begin(), emitters.end(), m_volumeEmitters.begin());
  // Published with the other tracing records at the end of rebuildWorld().
}

size_t World::countGeometryLights(Group *group) const
{
  size_t n = 0;
  for (auto *surface : group->surfacesTriangle())
    if (surface->geometryLight())
      ++n;
  for (auto *surface : group->surfacesUser())
    if (surface->geometryLight())
      ++n;
  return n;
}

bool World::synthesizeGeometryLights()
{
  // Configure or drop each candidate surface's Geometry Light from current
  // material + geometry state. Runs over triangle and user (custom-primitive,
  // e.g. sphere) surfaces; isSampleableEmitter gates out non-area-samplable
  // ones. Object-space, so done once per group; the fill pass instances it per
  // transform like an authored light. The light carries the material's mean
  // radiance (Pick Power); the sampler evaluates the material at the sampled
  // point when its emission is not constant.
  //
  // ensureAreaData() and collect() report an area that could not be computed
  // on its geometry, so that is where each candidate's result is read.
  auto areaFailed = [](Surface *surface) {
    return surface->isSampleableEmitter()
        && surface->geometry()->preparationFailed();
  };
  auto configure = [&](Surface *surface) {
    if (areaFailed(surface))
      return false;
    if (surface->isSampleableEmitter()) {
      auto *geometry = surface->geometry();
      const float area = geometry->totalArea();
      if (area > 0.0f) {
        surface->ensureGeometryLight()->configure(geometry->index(),
            surface->material()->index(),
            surface->material()->emissionAverage(),
            area);
        return true;
      }
    }
    surface->clearGeometryLight();
    return true;
  };

  std::set<Group *> visited;
  std::vector<Surface *> candidates;
  for (auto *inst : m_instances) {
    auto *group = inst->group();
    if (!visited.insert(group).second)
      continue;
    for (auto *surface : group->surfacesTriangle())
      candidates.push_back(surface);
    for (auto *surface : group->surfacesUser())
      candidates.push_back(surface);
  }
  // Submit every newly requested CDF before collecting scalar areas. Shared
  // geometry's validity flag prevents duplicate submissions across surfaces.
  for (auto *surface : candidates)
    if (surface->isSampleableEmitter())
      surface->geometry()->ensureAreaData();
  // A refused collection (reentered from one) configures nothing: the lights
  // keep their previous configuration, and the build goes on unless a request
  // above already failed.
  if (!deviceState()->preparation.collect())
    return std::none_of(candidates.begin(), candidates.end(), areaFailed);
  // A failure does not stop the rest: the other lights are still configured.
  bool synthesized = true;
  for (auto *surface : candidates) {
    if (!configure(surface))
      synthesized = false;
  }
  return synthesized;
}

bool World::buildInstanceLightGPUData()
{
  if (!synthesizeGeometryLights())
    return false;

  // Calculate total lights (authored + synthesized Geometry Lights)
  size_t totalLights = 0;
  size_t totalHdriLights = 0;
  size_t authoredLights = 0;
  size_t geometryLights = 0;

  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    group->rebuildLights();
    const auto &lights = group->lights();
    const size_t numTransforms = inst->numTransforms();

    authoredLights += lights.size() * numTransforms;
    geometryLights += countGeometryLights(group) * numTransforms;

    // Count HDRI lights separately
    for (auto *light : lights) {
      if (light->isHDRI())
        totalHdriLights += numTransforms;
    }
  });

  totalLights = authoredLights + geometryLights;

  reportMessage(ANARI_SEVERITY_DEBUG,
      "visrtx::World light list: %zu total (%zu authored, %zu geometry; %zu HDRI)",
      totalLights,
      authoredLights,
      geometryLights,
      totalHdriLights);

  // Allocate the instance-data, HDRI, and pick arrays.
  m_instanceLightGPUData.resize(totalLights, false);
  m_instanceHdriLightGPUData.resize(totalHdriLights, false);
  m_lightPickCdf.resize(totalLights, false);
  m_lightPickDelta.resize(totalLights, false);

  m_lightInstanceObjects.clear();
  m_lightInstanceObjects.resize(totalLights, nullptr);

  size_t lightIndex = 0;
  size_t hdriIndex = 0;
  // Mirrors buildInstanceSurfaceGPUData's instID: surface instances are laid
  // out per (instance, transform) as [triangle?][curve?][user?]. Tracking the
  // same cursor here recovers each Geometry Light's surface-instance index
  // without a side table.
  size_t surfaceInstanceCursor = 0;

  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    group->rebuildLights();

    auto *lights = m_instanceLightGPUData.dataHost();
    auto *hdris = m_instanceHdriLightGPUData.dataHost();

    auto appendLight = [&](Light *light,
                           const mat4 &xfm,
                           DeviceObjectIndex surfaceInstanceIndex,
                           DeviceObjectIndex emitterSurface = -1) {
      // Pick Power is NOT computed here: it needs the scene radius, which the
      // TLAS this array feeds has not produced yet. buildLightPickCdf() fills
      // it in once the bounds exist, reading the light back out of
      // m_lightInstanceObjects.
      m_lightInstanceObjects[lightIndex] = light;
      lights[lightIndex++] = {
          light->index(), xfm, surfaceInstanceIndex, emitterSurface};
    };

    for (size_t t = 0; t < inst->numTransforms(); t++) {
      const mat4 xfm = mat4(inst->xfm(t));

      // This transform's surface-instance slot indices, in the same order the
      // surface-instance array was built (triangle, then curve, then user).
      DeviceObjectIndex triangleSI = -1, userSI = -1;
      if (group->containsTriangleGeometry())
        triangleSI = DeviceObjectIndex(surfaceInstanceCursor++);
      if (group->containsCurveGeometry())
        ++surfaceInstanceCursor;
      if (group->containsUserGeometry())
        userSI = DeviceObjectIndex(surfaceInstanceCursor++);

      for (auto *light : group->lights()) {
        appendLight(light, xfm, -1);
        // HDRI lights also go into hdriLights
        if (light->isHDRI())
          hdris[hdriIndex++] = {light->index(), xfm, -1};
      }

      // Synthesized Geometry Lights, instanced exactly like authored lights but
      // carrying their surface-instance index for instance-attribute emission.
      for (auto *surface : group->surfacesTriangle()) {
        if (auto *gl = surface->geometryLight())
          appendLight(gl, xfm, triangleSI, surface->index());
      }
      for (auto *surface : group->surfacesUser()) {
        if (auto *gl = surface->geometryLight())
          appendLight(gl, xfm, userSI, surface->index());
      }
    }
  });

  // Keep records host-side until proxy flags and Light Pick are finalized.
  return true;
}

bool World::buildIlluminatedBounds()
{
  // What a DIRECTIONAL or HDRI light shines on. Both estimate their Pick Power
  // as irradiance times the cross-section of the scene, so the extent they are
  // measured against must be the lit scene -- a light is not part of what it
  // lights. Letting a proxy in means one light's placement changes another
  // light's sampling weight, and its own.
  //
  // m_surfaceBounds cannot answer this: it comes back from optixAccelBuild as
  // ONE AABB over every instance in the surfaces TLAS, proxy included, with no
  // per-instance breakdown to remove. Subtracting the proxies' own AABBs is
  // not an option either -- box subtraction is only well defined when the
  // boxes are disjoint along an axis, so it silently returns garbage for a
  // light inside or overlapping the geometry.
  //
  // So the geometry extent is measured the one way OptiX will report it: by
  // building over the geometry instances alone and keeping only the bounds.
  // The proxy instance is appended LAST (populateOptixInstances), so this is a
  // prefix of the array the real build already uses -- no second buffer, no
  // reordering, and no BLAS refit, since the inputs are instances whose
  // acceleration structures are already built.
  if (m_numGeometrySurfaceInstances == m_optixSurfaceInstances.size()) {
    // No proxy instance: the TLAS already covers geometry only.
    m_illuminatedBounds = m_surfaceBounds;
    m_illuminatedBounds.extend(m_volumeBounds);
    return true;
  }

  reportMessage(ANARI_SEVERITY_DEBUG,
      "visrtx::World measuring illuminated bounds over %zu geometry instances",
      m_numGeometrySurfaceInstances);

  // Discarded immediately; only `bounds` is wanted. Scoped so the scratch BVH
  // is released as soon as it has been measured.
  DeviceBuffer geometryBvh;
  OptixTraversableHandle geometryTraversable{};
  box3 geometryBounds;
  if (!buildOptixBVH(
          createOBI(m_optixSurfaceInstances, m_numGeometrySurfaceInstances),
          geometryBvh,
          geometryTraversable,
          geometryBounds,
          this)) {
    m_bvhBuildFailed = true;
    return false;
  }

  m_illuminatedBounds = geometryBounds;
  m_illuminatedBounds.extend(m_volumeBounds);
  return true;
}

void World::buildLightPickCdf()
{
  const size_t totalLights = m_instanceLightGPUData.size();

  // Bounding-sphere radius over the illuminated scene, sizing the infinite
  // lights' Pick Power. This runs after the BVH builds rather than alongside
  // the light instances because the surfaces TLAS now contains the light-proxy
  // BLAS: the instance array has to be built BEFORE it, while the bounds come
  // OUT of it.
  //
  // Measured over geometry and volumes only (buildIlluminatedBounds), never
  // over the light proxies, so an area light placed far from the geometry
  // cannot inflate the cross-section every infinite light is scaled by.
  //
  // Fall back to unit radius so an empty scene still weights the infinite
  // lights nonzero.
  m_sceneRadius = empty(m_illuminatedBounds) ? 1.0f
                                             : 0.5f
          * glm::length(m_illuminatedBounds.upper - m_illuminatedBounds.lower);
  if (!(m_sceneRadius > 0.0f) || !std::isfinite(m_sceneRadius))
    m_sceneRadius = 1.0f;

  // Filled with each instance's raw Pick Power, then normalized into the
  // cumulative CDF in place once the total is known.
  auto *pickCdf = m_lightPickCdf.dataHost();
  auto *pickDelta = m_lightPickDelta.dataHost();
  const auto *lights = m_instanceLightGPUData.dataHost();
  m_totalLightPower = 0.0f;
  m_hdriPower = 0.0f;

  for (size_t i = 0; i < totalLights; ++i) {
    Light *light = m_lightInstanceObjects[i];
    // Sanitize: a NaN/Inf/negative Pick Power (bad param, degenerate xfm)
    // would corrupt the cumulative CDF and make cub::LowerBound undefined.
    // Clamp to 0 so the light is simply never picked. `!(power > 0)` catches
    // NaN.
    const float raw =
        light ? light->pickPower(lights[i].xfm, m_sceneRadius) : 0.0f;
    const float power = (raw > 0.0f && std::isfinite(raw)) ? raw : 0.0f;
    pickCdf[i] = power;
    m_totalLightPower += power;
    if (light && light->isHDRI())
      m_hdriPower += power;
  }

  // Turn the per-instance Pick Powers into a normalized cumulative CDF in
  // place. Accumulate and normalize in double, dividing by the DOUBLE
  // cumulative total (not the float m_totalLightPower): normalizing by the
  // float total can push the last entry above 1.0 when float lost a dim light's
  // mass, leaving trailing dim lights unselectable while their hit-side pNee
  // stays positive — bias. The double total makes the last entry exactly 1.0
  // and preserves those masses. A zero total (every light dark) leaves the CDF
  // unused: uniform pick.
  // All-dark: pickDelta is zeroed here and pickCdf stays at its zero raw powers
  // (never renormalized), so the uniform-pick fallback reads neither.
  std::fill(pickDelta, pickDelta + totalLights, 0.0f);
  if (m_totalLightPower > 0.0f) {
    double total = 0.0;
    for (size_t i = 0; i < totalLights; ++i)
      total += pickCdf[i];
    const double invTotal = total > 0.0 ? 1.0 / total : 0.0;
    double cumulative = 0.0;
    for (size_t i = 0; i < totalLights; ++i) {
      // delta from the raw power (still in pickCdf[i]) before it is overwritten
      // by the cumulative value; storing the mass directly as float avoids the
      // adjacent-difference of two ≈1.0 doubles the kernel used to do.
      pickDelta[i] = float(pickCdf[i] * invTotal);
      cumulative += pickCdf[i];
      pickCdf[i] = cumulative * invTotal;
    }
  }

  // Published with the other tracing records at the end of rebuildWorld().
}

// An area light is flat, so its world AABB is degenerate along one axis
// whenever the light is axis-aligned. A zero-thickness box can drop grazing
// rays in the traversal, so every proxy AABB is padded relative to the light's
// own extent, with an absolute floor so a tiny light at the origin still gets a
// non-degenerate box.
constexpr float LIGHT_PROXY_AABB_RELATIVE_PAD = 1.0e-4f;
constexpr float LIGHT_PROXY_AABB_MINIMUM_PAD = 1.0e-6f;

bool World::buildLightProxies()
{
  // Traceable stand-ins for the analytic AREA lights (ADR 0009), so a camera or
  // BSDF-continuation ray can hit them. Deliberately derived from the ALREADY
  // BUILT light instances rather than re-walking the instance tree: the proxy
  // must stand for exactly the light instances NEE samples, and reusing their
  // slot indices is what lets the hit side recover the same pick probability.
  //
  // No light-pick entry is added here. A rect/ring light contributes exactly
  // one pick entry, created by appendLight, shared by NEE and the hit deposit.
  m_lightProxyGPUData.resize(0);
  m_lightProxyAabbs.resize(0);
  m_traversableLightProxies = {};

  std::vector<LightProxyGPUData> proxies;
  std::vector<OptixAabb> aabbs;

  // Walk the instances in the SAME order buildInstanceLightGPUData did, so the
  // running index tracks that function's lightIndex cursor exactly. That index
  // is the proxy's link back to the light instance NEE samples, and hence to
  // the pick probability the hit side must reproduce.
  size_t lightInstanceCursor = 0;
  std::for_each(m_instances.begin(), m_instances.end(), [&](auto *inst) {
    auto *group = inst->group();
    for (size_t t = 0; t < inst->numTransforms(); t++) {
      const mat4 xfm = mat4(inst->xfm(t));
      for (auto *light : group->lights()) {
        const size_t slot = lightInstanceCursor++;
        if (!light->hasAreaProxy())
          continue;

        const box3 b = light->areaProxyBounds(xfm);
        if (empty(b))
          continue;

        // The ring and sphere solvers pull the ray back through inverse(xfm).
        // A singular transform has no inverse: its Pick Power is already 0
        // (affineAreaScale), so NEE never samples it, and a proxy that can only
        // ever miss would leave hasAreaProxy claiming otherwise.
        const float det = glm::determinant(mat3(xfm));
        if (!(std::isfinite(det) && det != 0.f))
          continue;

        LightProxyGPUData proxy;
        proxy.lightIndex = light->index();
        proxy.lightInstanceIndex = DeviceObjectIndex(slot);
        proxy.xfm = xfm;
        proxy.worldToObject = glm::inverse(xfm);
        proxies.push_back(proxy);

        // Tell the NEE side this instance is reachable by a BSDF continuation,
        // so it MIS-weights against the hit deposit. Lights that fell through
        // the two skips above keep the default false and stay weight 1.
        m_instanceLightGPUData.dataHost()[slot].hasAreaProxy = true;

        const vec3 lo = b.lower;
        const vec3 hi = b.upper;
        const vec3 span = hi - lo;
        const float extent = glm::max(span.x, glm::max(span.y, span.z));
        const float pad = glm::max(extent * LIGHT_PROXY_AABB_RELATIVE_PAD,
            LIGHT_PROXY_AABB_MINIMUM_PAD);

        OptixAabb aabb;
        aabb.minX = lo.x - pad;
        aabb.minY = lo.y - pad;
        aabb.minZ = lo.z - pad;
        aabb.maxX = hi.x + pad;
        aabb.maxY = hi.y + pad;
        aabb.maxZ = hi.z + pad;
        aabbs.push_back(aabb);
      }

      // Synthesized Geometry Lights occupy light-instance slots too, and are
      // appended AFTER the authored lights for this transform. They already
      // have real geometry in a BLAS and never get a proxy, but the cursor must
      // still step over them or every later proxy points at the wrong light
      // instance.
      for (auto *surface : group->surfacesTriangle()) {
        if (surface->geometryLight())
          ++lightInstanceCursor;
      }
      for (auto *surface : group->surfacesUser()) {
        if (surface->geometryLight())
          ++lightInstanceCursor;
      }
    }
  });

  // Tripwire: this cursor mirrors buildInstanceLightGPUData's traversal with no
  // shared source of truth. If the two ever drift, a proxy would reconstruct
  // its pick probability from the wrong light instance and silently bias MIS. A
  // release build must not ship that bias, so this is a real check rather than
  // an assert: drop every proxy and fall back to NEE-only lighting, which is
  // merely the pre-ADR-0009 behavior instead of a wrong image.
  if (lightInstanceCursor != m_instanceLightGPUData.size()) {
    reportMessage(ANARI_SEVERITY_FATAL_ERROR,
        "visrtx::World light-proxy cursor drift (%zu walked, %zu light "
        "instances) -- area lights will not be directly visible",
        lightInstanceCursor,
        m_instanceLightGPUData.size());
    return true;
  }

  if (proxies.empty())
    return true;

  // Tracing records (including hasAreaProxy) are uploaded once after the TLAS
  // build; only the proxy AABBs are needed by the BLAS below.
  m_lightProxyGPUData.resize(proxies.size(), false);
  std::copy(proxies.begin(), proxies.end(), m_lightProxyGPUData.dataHost());

  m_lightProxyAabbs.resize(aabbs.size(), false);
  std::copy(aabbs.begin(), aabbs.end(), m_lightProxyAabbs.dataHost());
  if (!uploadArrays(m_lightProxyAabbs))
    return false;

  reportMessage(ANARI_SEVERITY_DEBUG,
      "visrtx::World building light-proxy BLAS over %zu proxies",
      proxies.size());

  OptixBuildInput buildInput{};
  buildInput.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
  m_lightProxyAabbsPtr = (CUdeviceptr)m_lightProxyAabbs.dataDevice();
  buildInput.customPrimitiveArray.aabbBuffers = &m_lightProxyAabbsPtr;
  buildInput.customPrimitiveArray.numPrimitives = uint32_t(aabbs.size());
  static uint32_t proxyBuildFlags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
  buildInput.customPrimitiveArray.flags = proxyBuildFlags;
  buildInput.customPrimitiveArray.numSbtRecords = 1;

  box3 proxyBounds;
  if (!buildOptixBVH({buildInput},
          m_bvhLightProxies,
          m_traversableLightProxies,
          proxyBounds,
          this)) {
    m_bvhBuildFailed = true;
    return false;
  }
  return true;
}

} // namespace visrtx

VISRTX_ANARI_TYPEFOR_DEFINITION(visrtx::World *);
