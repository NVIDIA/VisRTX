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

#include "DebugMethod.h"
#include "gpu/evalShading.h"
#include "gpu/intersectRay.h"
#include "gpu/normalMapFrame.h"
#include "gpu/renderer/common.h"
#include "gpu/renderer/raygen_helpers.h"
#include "gpu/shadingState.h"
#include "gpu/shading_api.h"

namespace visrtx {

struct SurfaceRayData : public SurfaceHit
{
  vec3 outColor{0.f};
};

struct VolumeRayData : public VolumeHit
{
  vec3 outColor{0.f};
};

DECLARE_FRAME_DATA(frameData)

struct BaseColorShadingPolicy
{
  // No proxy deposit here, so camera rays must not be able to reach one.
  static VISRTX_DEVICE constexpr uint32_t primaryVisibilityMask()
  {
    return VISRTX_MASK_GEOMETRY;
  }

  // Diagnostic output never commits fog; keep the lookups out of the pipeline.
  static VISRTX_DEVICE constexpr bool appliesFog()
  {
    return false;
  }

  static VISRTX_DEVICE vec3 shadeSurface(
      const MaterialShadingState &shadingState,
      ScreenSample &ss,
      const Ray &ray,
      const SurfaceHit &hit)
  {
    auto baseColor = materialEvaluateTint(shadingState);
    const auto lighting =
        glm::abs(glm::dot(ray.dir, hit.Ns)) * frameData.renderer.ambientColor;
    return baseColor * lighting;
  }
};

VISRTX_DEVICE void handleSurfaceHit()
{
  auto &rd = ray::rayData<SurfaceRayData>();
  ray::populateSurfaceHit(rd);

  const auto method =
      static_cast<DebugMethod>(frameData.renderer.params.debug.method);

  switch (method) {
  case DebugMethod::PRIM_ID:
    rd.outColor = makeRandomColor(computeGeometryPrimId(rd));
    break;
  case DebugMethod::OBJ_ID:
    rd.outColor = makeRandomColor(rd.objID);
    break;
  case DebugMethod::INST_ID:
    rd.outColor = makeRandomColor(rd.instID);
    break;
  case DebugMethod::PRIM_INDEX:
    rd.outColor = makeRandomColor(ray::primID());
    break;
  case DebugMethod::OBJ_INDEX:
    rd.outColor = makeRandomColor(ray::objID());
    break;
  case DebugMethod::INST_INDEX:
    rd.outColor = makeRandomColor(ray::instID());
    break;
  case DebugMethod::MAT_ID: {
    const auto &ss = ray::screenSample();
    const auto &fd = *ss.frameData;
    const auto &sd = ray::surfaceData(fd);
    rd.outColor = makeRandomColor(sd.material);
    break;
  }
  case DebugMethod::RAY_UVW:
    rd.outColor = ray::uvw(rd.geometry->type);
    break;
  case DebugMethod::IS_TRIANGLE:
    rd.outColor = boolColor(rd.geometry->type == GeometryType::TRIANGLE);
    break;
  case DebugMethod::IS_VOLUME:
    rd.outColor = boolColor(false);
    break;
  case DebugMethod::BACKFACE:
    rd.outColor = boolColor(optixIsFrontFaceHit());
    break;
  case DebugMethod::NG:
    rd.outColor = rd.Ng;
    break;
  case DebugMethod::NG_ABS:
    rd.outColor = abs(rd.Ng);
    break;
  case DebugMethod::NS:
    rd.outColor = readAttributeValue(MaterialAttribute::WORLD_NORMAL, rd);
    break;
  case DebugMethod::NS_ABS:
    rd.outColor = abs(readAttributeValue(MaterialAttribute::WORLD_NORMAL, rd));
    break;
  case DebugMethod::TANGENT_U:
  case DebugMethod::TANGENT_V:
  case DebugMethod::TANGENT_HANDEDNESS: {
    rd.outColor = vec3(0.f);
    if (!rd.material
        || rd.material->callableBaseIndex
            != static_cast<uint32_t>(SbtCallableEntryPoints::PBR))
      return;
    const auto samplerIdx =
        rd.material->materialData.physicallyBased.normalSampler;
    if (samplerIdx == ~DeviceObjectIndex{0})
      return;
    const auto &sampler = getSamplerData(frameData, samplerIdx);
    const auto input = resolveNormalMapInput(rd, sampler);
    const auto frame = orthonormalNormalMapFrame(input.frame, rd.Ns);
    const float t2 = dot(frame.t, frame.t);
    const float b2 = dot(frame.b, frame.b);
    if (!isfinite(t2) || !isfinite(b2) || t2 <= 0.f || b2 <= 0.f)
      return;
    if (method == DebugMethod::TANGENT_HANDEDNESS) {
      const float sign = copysignf(1.f, dot(cross(rd.Ns, frame.t), frame.b));
      rd.outColor = vec3(sign, -sign, 0.f);
    } else {
      const vec3 axis = method == DebugMethod::TANGENT_U ? frame.t : frame.b;
      rd.outColor = axis * 0.5f + 0.5f;
    }
    return; // encode the resolved frame without view-angle modulation
  }
  case DebugMethod::HAS_MATERIAL:
    rd.outColor = boolColor(rd.material);
    break;
  case DebugMethod::GEOMETRY_ATTRIBUTE_0:
    rd.outColor = readAttributeValue(MaterialAttribute::ATTRIB_0, rd);
    break;
  case DebugMethod::GEOMETRY_ATTRIBUTE_1:
    rd.outColor = readAttributeValue(MaterialAttribute::ATTRIB_1, rd);
    break;
  case DebugMethod::GEOMETRY_ATTRIBUTE_2:
    rd.outColor = readAttributeValue(MaterialAttribute::ATTRIB_2, rd);
    break;
  case DebugMethod::GEOMETRY_ATTRIBUTE_3:
    rd.outColor = readAttributeValue(MaterialAttribute::ATTRIB_3, rd);
    break;
  case DebugMethod::GEOMETRY_ATTRIBUTE_COLOR:
    rd.outColor = readAttributeValue(MaterialAttribute::COLOR, rd);
    break;
  default:
    rd.outColor = vec3(1.f);
    break;
  }

  const auto c = rd.outColor * glm::abs(glm::dot(ray::direction(), rd.Ns));
  rd.outColor = glm::mix(rd.outColor, c, 0.5f);
}

VISRTX_DEVICE void handleVolumeHit()
{
  auto &rd = ray::rayData<VolumeRayData>();
  ray::populateVolumeHit(rd);

  const auto method =
      static_cast<DebugMethod>(frameData.renderer.params.debug.method);

  switch (method) {
  case DebugMethod::OBJ_ID:
    rd.outColor = makeRandomColor(rd.volume->id);
    break;
  case DebugMethod::INST_ID:
    rd.outColor = makeRandomColor(rd.instance->id);
    break;
  case DebugMethod::PRIM_ID:
  case DebugMethod::PRIM_INDEX:
    rd.outColor = makeRandomColor(ray::primID());
    break;
  case DebugMethod::OBJ_INDEX:
    rd.outColor = makeRandomColor(ray::objID());
    break;
  case DebugMethod::INST_INDEX:
    rd.outColor = makeRandomColor(ray::instID());
    break;
  case DebugMethod::IS_TRIANGLE:
    rd.outColor = boolColor(false);
    break;
  case DebugMethod::IS_VOLUME:
    rd.outColor = boolColor(true);
    break;
  case DebugMethod::BACKFACE:
    rd.outColor = boolColor(optixIsFrontFaceHit());
    break;
  case DebugMethod::TANGENT_U:
  case DebugMethod::TANGENT_V:
  case DebugMethod::TANGENT_HANDEDNESS:
    rd.outColor = vec3(0.f); // volumes have no base normal-map binding
    break;
  default:
    rd.outColor = vec3(1.f);
    break;
  }
}

VISRTX_GLOBAL void __closesthit__()
{
  const auto method =
      static_cast<DebugMethod>(frameData.renderer.params.debug.method);
  if (method == DebugMethod::BASE_COLOR) {
    ray::populateHit();
    return;
  }
  if (ray::isIntersectingSurfaces())
    handleSurfaceHit();
  else
    handleVolumeHit();
}

VISRTX_GLOBAL void __miss__()
{
  // no-op
}

VISRTX_GLOBAL void __raygen__()
{
  auto ss = createScreenSample(frameData);
  if (pixelOutOfFrame(ss.pixel, frameData.fb))
    return;

  const auto method =
      static_cast<DebugMethod>(frameData.renderer.params.debug.method);
  if (method == DebugMethod::BASE_COLOR) {
    renderPixel<BaseColorShadingPolicy>(frameData, ss);
    return;
  }

  auto ray = makePrimaryRay(ss, 0u, true /*pixel centered*/);

  vec3 color{0.f};
  if (vec3 hdri; getBackgroundLight(frameData, ray.dir, hdri)) {
    color = hdri;
  }
  auto depth = ray.t.upper;
  auto normal = ray.dir;
  uint32_t primID = ~0u;
  uint32_t objID = ~0u;
  uint32_t instID = ~0u;

  SurfaceRayData srd{};
  intersectSurface(ss, ray, RayType::PRIMARY, &srd);

  VolumeRayData vrd{};
  intersectVolume(ss, ray, RayType::PRIMARY, &vrd);

  if (srd.foundHit && vrd.foundHit) {
    const bool volumeFirst = vrd.localRay.t.lower < srd.t;
    if (volumeFirst) {
      color = vrd.outColor;
      depth = vrd.localRay.t.lower;
      normal = -ray.dir;
      primID = 0;
      objID = vrd.volume->id;
      instID = vrd.instance->id;
    } else {
      color = srd.outColor;
      depth = srd.t;
      normal = srd.Ng;
      primID = srd.primID;
      objID = srd.objID;
      instID = srd.instID;
    }
  } else if (srd.foundHit) {
    color = srd.outColor;
    depth = srd.t;
    normal = srd.Ng;
    primID = srd.primID;
    objID = srd.objID;
    instID = srd.instID;
  } else if (vrd.foundHit) {
    color = vrd.outColor;
    depth = vrd.localRay.t.lower;
    normal = -ray.dir;
    primID = 0;
    objID = vrd.volume->id;
    instID = vrd.instance->id;
  }

  setPixelIds(frameData.fb, ss.pixel, depth, primID, objID, instID);

  accumPixelSample(frameData, ss.pixel, vec4(color, 1.f), color, normal);
}

} // namespace visrtx
