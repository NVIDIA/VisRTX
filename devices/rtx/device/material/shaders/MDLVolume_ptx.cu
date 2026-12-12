// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <mi/neuraylib/target_code_types.h>
#include <optix_device.h>
#include "gpu/gpu_objects.h"
#include "gpu/gpu_util.h"
#include "gpu/mdlVolumeProperties.h"
#include "gpu/shadingState.h"
#include "gpu/volumeIntegrationDetail.h"
#include "spatial_field/CustomFieldSamplerInline.h"
#include "spatial_field/NvdbRectilinearSamplerInline.h"
#include "spatial_field/NvdbRegularSamplerInline.h"
#include "spatial_field/StructuredRectilinearSamplerInline.h"
#include "spatial_field/StructuredRegularSamplerInline.h"

using namespace visrtx;
using Init = mi::neuraylib::Bsdf_init_function;
using Expression = mi::neuraylib::Material_function<vec3>::Type;
VISRTX_CALLABLE Init mdlVolumeInit;
VISRTX_CALLABLE Expression mdlVolumeAbsorption;
VISRTX_CALLABLE Expression mdlVolumeScattering;
VISRTX_CALLABLE Expression mdlVolumeEmission;

// This state is a medium sample, never a synthetic SurfaceHit. In particular,
// no geometry.normal evaluation or surface attribute/tangent setup runs here.
static VISRTX_DEVICE bool volumeCoefficients(const FrameGPUData *fd,
    const VolumeHit *hit,
    const vec3 *position,
    float scalar,
    vec3 *absorption,
    vec3 *scattering)
{
  MDLShadingState state{};
  const auto &md =
      fd->registry.materials[hit->volume->data.mdl.material].materialData.mdl;
  // The field is sampled in object space; MDL shades in world space.
  state.state.position =
      bit_cast<float3>(xfmPoint(hit->instance->objectToWorld, *position));
  state.state.normal = make_float3(0.f, 0.f, 0.f);
  state.state.geom_normal = make_float3(0.f, 0.f, 0.f);
  state.state.animation_time = fd->mdlAnimationTime;
  state.state.meters_per_scene_unit = 1.f;
  state.state.object_id = bit_cast<int>(hit->volume->id);
  state.state.object_to_world =
      reinterpret_cast<const float4 *>(&hit->instance->objectToWorld);
  state.state.world_to_object =
      reinterpret_cast<const float4 *>(&hit->instance->worldToObject);
  state.state.text_results = reinterpret_cast<float4 *>(state.textureResults);
  state.textureHandler.fd = fd;
  const MDLSceneDataFloat binding{hit->volume->data.mdl.fieldNameId, scalar};
  state.textureHandler.sceneDataFloat = binding.id == ~0u ? nullptr : &binding;
  state.textureHandler.samplers = md.volumeSamplers;
  state.textureHandler.numSamplers = md.numVolumeSamplers;
  state.resData = {nullptr, &state.textureHandler};
  state.argBlock = md.volumeArgBlock;
  mdlVolumeInit(&state.state, &state.resData, state.argBlock);
  *absorption =
      mdlVolumeAbsorption(&state.state, &state.resData, state.argBlock);
  *scattering =
      mdlVolumeScattering(&state.state, &state.resData, state.argBlock);
  const vec3 emission =
      mdlVolumeEmission(&state.state, &state.resData, state.argBlock);
  for (int c = 0; c < 3; ++c)
    if (!isfinite(emission[c]) || emission[c] != 0.f)
      return false;
  return true;
}

struct MdlMedium
{
  static constexpr VolumeEvent event = VolumeEvent::Scatter;
  struct Sample
  {
    vec3 albedo;
    float extinction;
  };
  ScreenSample &ss;
  const VolumeHit &hit;
  VISRTX_DEVICE GridTraversal segments(const Ray &ray) const
  {
    return GridTraversal(ray, ivec3(1), hit.volume->bounds);
  }
  VISRTX_DEVICE vec2 extinctionBounds(size_t) const
  {
    return vec2(0.f, hit.volume->data.mdl.extinctionMajorant);
  }
  VISRTX_DEVICE bool emptyCell(size_t) const
  {
    return hit.volume->data.mdl.extinctionMajorant == 0.f;
  }
  VISRTX_DEVICE bool classify(
      const vec3 &position, float scalar, Sample &out, float *anisotropy = nullptr) const
  {
    if (anisotropy)
      *anisotropy = 0.f;
    vec3 absorption, scattering;
    return isfinite(scalar)
        && volumeCoefficients(
            ss.frameData, &hit, &position, scalar, &absorption, &scattering)
        && makeMdlVolumeProperties(absorption,
            scattering,
            hit.volume->data.mdl.extinctionMajorant,
            out.extinction,
            out.albedo);
  }
  VISRTX_DEVICE float stepOpacity(const Sample &sample, float dt) const
  {
    return -expm1f(-marchOpticalDepth(sample, dt));
  }
  VISRTX_DEVICE float marchOpticalDepth(const Sample &sample, float dt) const
  {
    return sample.extinction * dt;
  }
};

// Extent-only media evaluate MDL at the sample position. No scalar binding
// or field gradient exists, and no registry lookup is needed.
struct ProceduralDomain
{
};
static VISRTX_DEVICE float sampleValue(
    const ProceduralDomain &, const ProceduralDomain &, const vec3 &)
{
  return 0.f;
}
static VISRTX_DEVICE vec3 sampleNormal(
    const ProceduralDomain &, const ProceduralDomain &, const vec3 &)
{
  return vec3(0.f);
}

// Select the existing typed sampler once at entry, not at each field probe.
template <typename Fn>
VISRTX_DEVICE void withFieldSampler(
    const FrameGPUData &fd, const VolumeHit &hit, Fn fn)
{
  const auto index = hit.volume->field;
  if (index == -1) {
    ProceduralDomain domain;
    fn(domain, domain);
    return;
  }
  const auto &field = fd.registry.fields[index];
#define FIELD_CASE(ENTRY, TYPE, INIT)                                          \
  case SbtCallableEntryPoints::ENTRY: {                                        \
    SamplerStateBox<TYPE> box;                                                 \
    INIT(box.state, &field);                                                   \
    fn(box.state, field);                                                      \
    return;                                                                    \
  }
  switch (field.samplerCallableIndex) {
    FIELD_CASE(SpatialFieldSamplerRegular,
        StructuredRegularSamplerState,
        initStructuredRegularSampler);
    FIELD_CASE(SpatialFieldSamplerRectilinear,
        StructuredRectilinearSamplerState,
        initStructuredRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp4,
        NvdbRegularSamplerState<nanovdb::Fp4>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp8,
        NvdbRegularSamplerState<nanovdb::Fp8>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp16,
        NvdbRegularSamplerState<nanovdb::Fp16>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFpN,
        NvdbRegularSamplerState<nanovdb::FpN>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFloat,
        NvdbRegularSamplerState<float>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp4,
        NvdbRectilinearSamplerState<nanovdb::Fp4>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp8,
        NvdbRectilinearSamplerState<nanovdb::Fp8>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp16,
        NvdbRectilinearSamplerState<nanovdb::Fp16>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFpN,
        NvdbRectilinearSamplerState<nanovdb::FpN>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFloat,
        NvdbRectilinearSamplerState<float>,
        initNvdbRectilinearSampler);
  case SbtCallableEntryPoints::SpatialFieldSamplerCustom: {
    VolumeSamplingState state;
    initSamplerState(state, field);
    fn(state, field);
    return;
  }
  default:
    return;
  }
#undef FIELD_CASE
}

VISRTX_CALLABLE float __direct_callable__volumeSampleDistance(ScreenSample *ss,
    const VolumeHit *hit,
    VolumeSegmentSample *segment,
    vec3 *normal)
{
  *segment = {};
  if (normal)
    *normal = vec3(0.f);
  float distance = hit->localRay.t.upper;
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    distance = detail::woodcockSampleDistance(*ss,
        *hit,
        state,
        field,
        segment->albedo,
        segment->didScatter,
        normal,
        medium);
  });
  return distance;
}
VISRTX_CALLABLE void __direct_callable__volumeRatioTrackTransmittance(
    ScreenSample *ss, const VolumeHit *hit, vec3 *attenuation)
{
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    detail::woodcockRatioTrackTransmittance(
        *ss, *hit, state, field, *attenuation, medium);
  });
}
VISRTX_CALLABLE float __direct_callable__volumeRayMarch(ScreenSample *ss,
    const VolumeHit *hit,
    VolumeMarch *march)
{
  float depth = FLT_MAX;
  if (march->normal)
    *march->normal = vec3(0.f);
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    depth = detail::latticeRayMarchVolume(
        *ss, *hit, state, field, *march, medium);
  });
  return depth;
}
