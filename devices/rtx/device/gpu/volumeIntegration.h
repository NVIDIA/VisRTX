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

#pragma once

// Renderer-side volume integration dispatch. Heavy Woodcock bodies live as
// per-sampler direct-callables in `spatial_field/*Sampler_ptx.cu`; wrappers
// here are `optixDirectCall` shims (one call per ray segment).
//
// RAY_TYPE-templated outer loops stay here — they invoke
// `intersectVolume<RAY_TYPE>` then dispatch per-segment via the same shim.

#include "gpu/gpu_decl.h"
#include "gpu/gpu_objects.h"
#include "gpu/gpu_util.h"
#include "gpu/intersectRay.h"
#include "gpu/sbt.h"
#include "gpu/shadingState.h"
#include "gpu/volumeLightSupport.h"

// optix
#include <optix_device.h>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace visrtx {

// Helpers //
VISRTX_DEVICE const SpatialFieldGPUData &getSpatialFieldData(
    const FrameGPUData &frameData, DeviceObjectIndex idx)
{
  return frameData.registry.fields[idx];
}

VISRTX_DEVICE uint32_t volumeCallableIndex(
    const ScreenSample &ss, const VolumeHit &hit, VolumeShaderEntryPoints entry)
{
  if (hit.volume->type == VolumeType::MDL) {
    const auto &material =
        ss.frameData->registry.materials[hit.volume->data.mdl.material];
    return mdlVolumeCallableIndex(
        ss.frameData->renderer.mdlVolumeCallableBaseIndex,
        material.materialData.mdl.implementationIndex,
        entry);
  }
  const auto &field =
      getSpatialFieldData(*ss.frameData, hit.volume->field);
  // The three field-family transport roles have the same ordering.
  return uint32_t(field.samplerCallableIndex) + uint32_t(entry);
}

// ---------------------------------------------------------------------------
// Per-segment dispatch wrappers. Resolve sampler callable base offset,
// invoke per-variant Woodcock body. One direct-call amortised over the
// 10–100 candidates running inside the callable.
// ---------------------------------------------------------------------------

struct VolumeSegmentSample
{
  glm::dvec3 emission{0.}; // Integrated up to the collision or interval exit.
  vec3 albedo{0.f};
  bool didScatter{false};
};

VISRTX_DEVICE float sampleDistanceVolume(ScreenSample &ss,
    const VolumeHit &hit,
    VolumeSegmentSample &segment,
    float &anisotropy,
    vec3 *normal = nullptr)
{
  const auto callable =
      volumeCallableIndex(ss, hit, VolumeShaderEntryPoints::SampleDistance);
  if (hit.volume->type == VolumeType::MDL) {
    MdlVolumeSegmentSample mdl;
    const float depth = optixDirectCall<float>(
        callable, &ss, &hit, &segment.albedo, &segment.didScatter, normal, &mdl);
    segment.emission = mdl.emission;
    anisotropy = mdl.directionalBias;
    return depth;
  }
  return optixDirectCall<float>(
      callable, &ss, &hit, &segment.albedo, &segment.didScatter, normal);
}

VISRTX_DEVICE void ratioTrackTransmittanceVolume(
    ScreenSample &ss, const VolumeHit &hit, vec3 &attenuation)
{
  optixDirectCall<void>(
      volumeCallableIndex(ss, hit, VolumeShaderEntryPoints::RatioTrackTransmittance),
      &ss,
      &hit,
      &attenuation);
}

VISRTX_DEVICE float rayMarchVolume(
    ScreenSample &ss, const VolumeHit &hit, VolumeMarch &march)
{
  return optixDirectCall<float>(
      volumeCallableIndex(ss, hit, VolumeShaderEntryPoints::RayMarchVolume),
      &ss, &hit, &march);
}

// Transfer-function appearance is both visible color and a denoising AOV.
// A physical medium's albedo is only an AOV, never a source of radiance.
struct VolumeMarchColors
{
  vec3 appearance{0.f};
  vec3 scatteringAlbedo{0.f};
  glm::dvec3 radiance{0.};
};

// ---------------------------------------------------------------------------
// RAY_TYPE-templated outer loops. Surface / shadow / AOV pass each picks
// up its own `intersectVolume<RAY_TYPE>` overload; per-segment dispatch
// goes through the wrappers above.
// ---------------------------------------------------------------------------

template <typename RAY_TYPE, typename Scatter>
VISRTX_DEVICE float rayMarchAllVolumes(ScreenSample &ss,
    Ray ray,
    RAY_TYPE type,
    float tfar,
    float invSamplingRate,
    VolumeMarchColors &colors,
    float &opacity,
    float *transmittance,
    uint32_t &objID,
    uint32_t &instID,
    vec3 *normal,
    Scatter shadeScatter)
{
  VolumeHit hit;
  ray.t.upper = tfar;
  float depth = std::numeric_limits<float>::max();
  float scatterCoverage = 0.f;
  if (normal)
    *normal = vec3(0.f);

  constexpr float OPACITY_THRESHOLD = 0.99f;

  do {
    hit.foundHit = false;
    intersectVolume(ss, ray, type, &hit);
    if (!hit.foundHit)
      break;

    // Save where this volume ends, so
    hit.localRay.t.upper = glm::min(tfar, hit.localRay.t.upper);

    // Ray march through this volume segment
    vec3 thisNormal(0.f);
    const bool physical = volumeEvent(*hit.volume) == VolumeEvent::Scatter;
    VolumeMarch march{opacity, invSamplingRate};
    march.albedo = physical ? &colors.scatteringAlbedo : &colors.appearance;
    if (hit.volume->type == VolumeType::MDL)
      march.emission = &colors.radiance;
    march.normal = normal ? &thisNormal : nullptr;
    march.transmittance = transmittance;
    VolumeScatterSample sample;
    if constexpr (!std::is_same_v<Scatter, std::nullptr_t>) {
      if (physical && shadeScatter.enabled())
        march.scatter = &sample;
    }
    const float thisDepth = rayMarchVolume(ss, hit, march);
    if (physical && !transmittance)
      scatterCoverage += march.opacity - opacity;
    opacity = march.opacity;
    if constexpr (!std::is_same_v<Scatter, std::nullptr_t>) {
      if (march.scatter && glm::any(glm::greaterThan(sample.weight, vec3(0.f))))
        colors.radiance += glm::dvec3(shadeScatter(ss, ray, sample));
    }

    // Track closest intersection depth
    if (thisDepth < depth) {
      depth = thisDepth;
      objID = hit.volume->id;
      instID = hit.instance->id;
      if (normal)
        *normal = thisNormal;
    }

    if (ray.t.lower < hit.localRay.t.upper)
      ray.t.lower = hit.localRay.t.upper;
    else
      break;

  } while (transmittance ? *transmittance > 0.f : opacity < OPACITY_THRESHOLD);

  // Only the legacy Fast/Debug preview gates TF transport on a first hit.
  // Interactive returns the integrated appearance and coverage even on a miss.
  if (!transmittance && !(depth < tfar)) {
    colors.appearance = vec3(0.f);
    opacity = scatterCoverage;
  }
  return depth;
}

struct VolumeDistanceSample
{
  VolumeEvent event{VolumeEvent::None};
  float anisotropy{0.f};
  glm::dvec3 emission{0.}; // Sum over all visited intervals.
  vec3 albedo{0.f}; // Appearance color or scattering albedo at the event.
  float depth;
  vec3 normal{0.f};
  uint32_t objID{~0u};
  uint32_t instID{~0u};
};

// Samples the first accepted Woodcock event across intersected volume segments.
template <typename RAY_TYPE>
VISRTX_DEVICE VolumeDistanceSample sampleDistanceAllVolumes(
    ScreenSample &ss, Ray ray, RAY_TYPE type, bool needNormal,
    const vec3 *coveredReceiver = nullptr)
{
  VolumeDistanceSample sample{};
  sample.depth = ray.t.upper;
  VolumeHit hit;
  while (true) {
    hit.foundHit = false;
    intersectVolume(ss, ray, type, &hit);
    if (!hit.foundHit)
      break;
    hit.localRay.t.upper = glm::min(ray.t.upper, hit.localRay.t.upper);
    VolumeSegmentSample segment;
    const float depth = sampleDistanceVolume(
        ss, hit, segment, sample.anisotropy, needNormal ? &sample.normal : nullptr);
    if (!coveredReceiver || !registeredVolumeEmitter(ss.frameData->world, hit)
        || !outsideVolumeEmitter(hit, *coveredReceiver))
      sample.emission += segment.emission;
    if (segment.didScatter) {
      sample.albedo = segment.albedo;
      sample.depth = depth;
      sample.event = volumeEvent(*hit.volume);
      if (hit.volume->type == VolumeType::PRINCIPLED)
        sample.anisotropy = hit.volume->data.principled.anisotropy;
      sample.objID = hit.volume->id;
      sample.instID = hit.instance->id;
      break;
    }

    if (ray.t.lower < hit.localRay.t.upper)
      ray.t.lower = hit.localRay.t.upper;
    else
      break;
  }

  return sample;
}

} // namespace visrtx
