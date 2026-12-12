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
#include "spatial_field/FieldSamplerDispatch.h"

using namespace visrtx;
using Init = mi::neuraylib::Bsdf_init_function;
using Expression = mi::neuraylib::Material_function<vec3>::Type;
VISRTX_CALLABLE Init mdlVolumeInit;
VISRTX_CALLABLE Expression mdlVolumeAbsorption;
VISRTX_CALLABLE Expression mdlVolumeScattering;
VISRTX_CALLABLE Expression mdlVolumeEmission;

#ifdef VISRTX_MDL_VOLUME_DIRECTIONAL_BIAS
using ScalarExpression = mi::neuraylib::Material_function<float>::Type;
VISRTX_CALLABLE ScalarExpression mdlVolumeDirectionalBias;
#endif

// This state is a medium sample, never a synthetic SurfaceHit. In particular,
// no geometry.normal evaluation or surface attribute/tangent setup runs here.
template <typename Fn>
static VISRTX_DEVICE auto withVolumeState(const FrameGPUData *fd,
    const VolumeHit *hit,
    const vec3 &position,
    float scalar,
    Fn evaluate)
{
  MDLShadingState state{};
  const auto &md =
      fd->registry.materials[hit->volume->data.mdl.material].materialData.mdl;
  // The field is sampled in object space; MDL shades in world space.
  state.state.position =
      bit_cast<float3>(xfmPoint(hit->instance->objectToWorld, position));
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
  const MDLVolumeSceneData sceneData{hit->volume->data.mdl.auxiliaryFields,
      hit->volume->data.mdl.numAuxiliaryFields, position};
  state.textureHandler.volumeSceneData = sceneData.count ? &sceneData : nullptr;
  state.textureHandler.samplers = md.volumeSamplers;
  state.textureHandler.numSamplers = md.numVolumeSamplers;
  state.resData = {nullptr, &state.textureHandler};
  state.argBlock = md.volumeArgBlock;
  mdlVolumeInit(&state.state, &state.resData, state.argBlock);
  return evaluate(state);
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
    return GridTraversal(
        ray, ivec3(1), hit.volume->bounds, /*alreadyClipped=*/true);
  }
  VISRTX_DEVICE vec2 extinctionBounds(size_t) const
  {
    return vec2(0.f, hit.volume->data.mdl.extinctionMajorant);
  }
  VISRTX_DEVICE bool emptyCell(size_t) const
  {
    return hit.volume->data.mdl.extinctionMajorant == 0.f;
  }
  VISRTX_DEVICE float stepOpacity(const Sample &sample, float dt) const
  {
    return -expm1f(-marchOpticalDepth(sample, dt));
  }
  VISRTX_DEVICE float marchOpticalDepth(const Sample &sample, float dt) const
  {
    return sample.extinction * dt;
  }
  VISRTX_DEVICE bool classify(const vec3 &position,
      float scalar,
      Sample &out,
      float *bias = nullptr,
      vec3 *emission = nullptr) const
  {
    return isfinite(scalar)
        && withVolumeState(
            ss.frameData, &hit, position, scalar, [&](auto &state) {
              const vec3 absorption = mdlVolumeAbsorption(
                  &state.state, &state.resData, state.argBlock);
              const vec3 scattering = mdlVolumeScattering(
                  &state.state, &state.resData, state.argBlock);
              if (emission) {
                *emission = mdlVolumeEmission(
                    &state.state, &state.resData, state.argBlock);
                if (!validMdlVolumeEmission(*emission))
                  return false;
              }
#ifdef VISRTX_MDL_VOLUME_DIRECTIONAL_BIAS
              if (bias)
                *bias = mdlVolumeDirectionalBias(
                    &state.state, &state.resData, state.argBlock);
#endif
              return makeMdlVolumeProperties(absorption,
                  scattering,
                  hit.volume->data.mdl.extinctionMajorant,
                  out.extinction,
                  out.albedo);
            });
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

// Select the primary sampler once per segment, or use the procedural domain.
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
  if (field.samplerCallableIndex == SbtCallableEntryPoints::SpatialFieldSamplerCustom) {
    VolumeSamplingState state;
    initSamplerState(state, field);
    fn(state, field);
  } else
    dispatchBuiltinFieldSampler(field, fn);
}

VISRTX_CALLABLE vec3 __direct_callable__volumePointEmission(
    ScreenSample *ss, const VolumeHit *hit, const vec3 *p)
{
  const auto &fd = *ss->frameData;
  const auto index = hit->volume->field;
  if (index != -1) {
    const auto &roi = fd.registry.fields[index].roi;
    if (!glm::all(glm::greaterThanEqual(*p, roi.lower))
        || !glm::all(glm::lessThanEqual(*p, roi.upper)))
      return vec3(0.f);
  }
  MdlMedium medium{*ss, *hit};
  vec3 result(0.f);
  withFieldSampler(fd, *hit, [&](auto &state, const auto &field) {
    vec3 j;
    MdlMedium::Sample sample;
    if (medium.classify(*p, sampleValue(state, field, *p), sample, nullptr, &j))
      result = j;
  });
  return result;
}

VISRTX_CALLABLE float __direct_callable__volumeSampleDistance(ScreenSample *ss,
    const VolumeHit *hit,
    vec3 *albedo,
    bool *didScatter,
    vec3 *normal,
    MdlVolumeSegmentSample *segment)
{
  *segment = {};
  *albedo = vec3(0.f);
  *didScatter = false;
  if (normal)
    *normal = vec3(0.f);
  float distance = hit->localRay.t.upper;
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    float length;
#ifdef VISRTX_MDL_VOLUME_DIRECTIONAL_BIAS
    detail::VolumeCollisionPoint collision;
    auto *accepted = &collision;
#else
    detail::VolumeCollisionPoint *accepted = nullptr;
#endif
    // Unlike TF, MDL requires a finite bound field value at every probe.
    distance =
        detail::woodcockSampleDistance</*SkipMissingFieldSamples=*/false>(*ss,
            *hit,
            state,
            field,
            *albedo,
            *didScatter,
            normal,
            medium,
            &length,
            accepted);
#ifdef VISRTX_MDL_VOLUME_DIRECTIONAL_BIAS
    if (*didScatter)
      segment->directionalBias = withVolumeState(ss->frameData,
          hit,
          collision.position,
          collision.scalar,
          [](auto &state) {
            return mdlVolumeDirectionalBias(
                &state.state, &state.resData, state.argBlock);
          });
#endif
    const Ray &ray = hit->localRay;
    // Ray parameters are world distances even though the position for field
    // lookup is local. Survival up to this point already accounts for T.
    if (length > 0.f) {
      const vec3 entry = ray.org + ray.dir * ray.t.lower;
      const vec3 p = entry + ray.dir * (length * pcg_uniform(&ss->rs));
      MdlMedium::Sample sample;
      vec3 j;
      if (medium.classify(p, sampleValue(state, field, p), sample, nullptr, &j))
        segment->emission = double(length) * glm::dvec3(j);
      else {
        *didScatter = false;
        distance = ray.t.upper;
      }
    }
  });
  return distance;
}
VISRTX_CALLABLE void __direct_callable__volumeRatioTrackTransmittance(
    ScreenSample *ss, const VolumeHit *hit, vec3 *attenuation)
{
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    detail::woodcockRatioTrackTransmittance</*SkipMissingFieldSamples=*/false>(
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
  if (hit->volume->data.mdl.extinctionMajorant == 0.f) {
    if (!march->emission)
      return depth;
    // A transparent emitter needs its source integral but cannot scatter.
    // Do not propose a connection point or classify it a second time.
    march->scatter = nullptr;
  }
  MdlMedium medium{*ss, *hit};
  withFieldSampler(*ss->frameData, *hit, [&](auto &state, const auto &field) {
    depth = detail::latticeRayMarchVolume<true>(
        *ss, *hit, state, field, *march, medium);
  });
  return depth;
}
