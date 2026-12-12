/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "gpu/evalShading.h"
#include "gpu/gpu_util.h"
#include "gpu/intersectRay.h"
#include "gpu/lightProxyRadiance.h"
#include "gpu/renderer/common.h"
#include "gpu/renderer/fog.h"
#include "gpu/sampleOrdinal.h"
#include "gpu/shadingState.h"
#include "gpu/volumeIntegration.h"
#include "gpu/volumeRadiance.h"

// Shared helper functions for ray generation across renderers

namespace visrtx {

// Surface SHADOW ray → accumulated opacity (0 = unblocked, 1 = blocked).
// Float payload init 0, accumulateValue(o, α, o) in __anyhit__shadow. The
// path-tracing renderer uses vec3 transmittance instead — see
// shadowTransmittance.h.
VISRTX_DEVICE float surfaceShadowOpacity(ScreenSample &ss, const Ray &r)
{
  float a = 0.0f;
  intersectSurface(
      ss, r, RayType::SHADOW, &a, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
  return a;
}

// A policy can separate wide volume lighting from ordinary surface radiance
// so the former is weighted by the camera path before narrowing.
struct SurfaceRadiance
{
  vec3 surface;
  glm::dvec3 volume;
};

// Templated rendering loop
// ShadingPolicy must implement:
//   static VISRTX_DEVICE vec3 shadeSurface(
//       const MaterialShadingState &shadingState,
//       ScreenSample &ss,
//       const Ray &ray,
//       const SurfaceHit &hit)
// returning a vec3 (or SurfaceRadiance for separate wide volume radiance) of
// reflected + emitted radiance. Coverage/transmission are queried by the loop,
// not returned. The policy also supplies:
//   static VISRTX_DEVICE constexpr uint32_t primaryVisibilityMask()
// naming which light proxies a camera ray may hit (ADR 0009). A policy that
// does not show lights returns VISRTX_MASK_GEOMETRY and its rays never reach a
// proxy; one that does gets the proxy branch below, which never touches the
// Material a proxy does not have, and
//   static VISRTX_DEVICE constexpr bool appliesFog()
// saying whether camera-visible surfaces are depth-cued (VISRTX_RENDERER_FOG).
// Diagnostic policies return false and compile the fog lookups out.
template <typename ShadingPolicy, typename Scatter = std::nullptr_t>
VISRTX_DEVICE void renderPixel(
    FrameGPUData &frameData, ScreenSample ss, Scatter scatter = nullptr)
{
  auto &rendererParams = frameData.renderer;

  for (int i = 0; i < frameData.renderer.numIterations; i++) {
    bool isVeryFirstRay = i == 0 && ss.frameData->fb.frameID == 0;
    const uint32_t sampleIdx = sampleOrdinal(ss.frameData->fb.frameID, i);
    auto ray = makePrimaryRay(ss, sampleIdx, isVeryFirstRay);
    // Visibility clipping may re-origin the traversal ray, but fog measures
    // from the original camera sample (including its sampled lens position).
    const vec3 cameraOrigin = ray.org;
    const vec3 cameraFogColor = ShadingPolicy::appliesFog()
        ? fogColor(frameData, ss.pixel, ray.dir)
        : vec3(0.f);
    auto depthCue = [&](const vec3 &hitpoint, const vec3 &radiance) {
      if constexpr (ShadingPolicy::appliesFog())
        return fogSurface(
            frameData, hitpoint, cameraOrigin, radiance, cameraFogColor);
      else
        return radiance;
    };
    // A Miss reports the camera's Far Limit, not where a cutting plane ends
    // the ray (ADR 0011).
    const float farLimit = ray.t.upper;
    applyCuttingPlane(rendererParams.cutPlane, ray);
    float tmax = ray.t.upper;

    // Output accumulators. outputOpacity is the scalar coverage track driving
    // AOVs + framebuffer alpha; remainingT is the colored straight-through
    // transmittance driving radiance compositing + loop termination.
    vec3 outputColor(0.f);
    vec3 outputAlbedo(0.f);
    vec3 outputNormal(0.f);
    float outputOpacity = 0.f;
    vec3 remainingT(1.f);

    // First hit metadata (for picking)
    float depth = farLimit;
    uint32_t primID = ~0u;
    uint32_t objID = ~0u;
    uint32_t instID = ~0u;

    constexpr float MIN_NORMAL_LENGTH = 1e-6f;
    const vec3 FALLBACK_NORMAL(0.f, 0.f, 0.f);

    // TF appearance, like MDL emission, can be HDR. Camera transport in a
    // volume scene must not depend on the direct-light proposal snapshot.
    const bool trackVolumeT = !std::is_same_v<Scatter, std::nullptr_t>
        && frameData.world.numVolumeInstances != 0;
    while (trackVolumeT ? glm::any(glm::greaterThan(remainingT, vec3(0.f)))
                        : luminance(remainingT) > 1.f - OPACITY_THRESHOLD) {
      const bool recordIds =
          isVeryFirstRay && luminance(remainingT) > 1.f - OPACITY_THRESHOLD;
      ray.t.upper = tmax;

      SurfaceHit surfaceHit;
      surfaceHit.foundHit = false;
      intersectSurface(ss,
          ray,
          RayType::PRIMARY,
          &surfaceHit,
          primaryRayOptiXFlags(rendererParams),
          ShadingPolicy::primaryVisibilityMask());

      float hitDist = surfaceHit.foundHit ? surfaceHit.t : ray.t.upper;

      VolumeMarchColors volumeColors;
      vec3 volumeNormal(0.f);
      float volumeOpacity = 0.f;
      float volumeT = 1.f;
      uint32_t volObjID = ~0u;
      uint32_t volInstID = ~0u;

      float volumeDepth = rayMarchAllVolumes(ss,
          ray,
          RayType::PRIMARY,
          hitDist,
          rendererParams.inverseVolumeSamplingRate,
          volumeColors,
          volumeOpacity,
          trackVolumeT ? &volumeT : nullptr,
          volObjID,
          volInstID,
          &volumeNormal,
          scatter);

      outputColor += narrowVolumeRadiance(
          glm::dvec3(remainingT) * volumeColors.radiance);
      outputColor += remainingT * volumeColors.appearance;

      bool volumeHit = volumeDepth < hitDist;
      if (volumeHit) {
        const float volumeNormalLength = glm::length(volumeNormal);
        const vec3 outputVolumeNormal = volumeNormalLength > MIN_NORMAL_LENGTH
            ? volumeNormal * (1.f / volumeNormalLength)
            : FALLBACK_NORMAL;
        accumulateValue(outputAlbedo,
            volumeColors.appearance + volumeColors.scatteringAlbedo,
            outputOpacity);
        accumulateNormal(outputNormal, outputVolumeNormal, outputOpacity);

        depth = volumeDepth;
        objID = volObjID;
        instID = volInstID;
        primID = volObjID;
      }

      accumulateValue(outputOpacity, volumeOpacity, outputOpacity);
      remainingT *= trackVolumeT ? volumeT : 1.f - volumeOpacity;

      // An analytic area-light proxy: an opaque emitter with no Material, so
      // it must never reach materialInitShading. Deposit its radiance, cover
      // the pixel and stop compositing. The ID channels are left alone -- a
      // light is not a pickable scene object -- but depth is recorded so
      // compositing against it stays sane.
      if (surfaceHit.foundHit && surfaceHit.isLightProxy()) {
        // ray.org is the shaded point lightProxyRadiance wants: this loop walks
        // through surfaces by advancing ray.t.lower and never re-origins the
        // ray, so the origin stays the camera for the whole traversal.
        const vec3 radiance =
            lightProxyRadiance(frameData, surfaceHit, ray.org);
        outputColor += remainingT * depthCue(surfaceHit.hitpoint, radiance);
        accumulateNormal(outputNormal, -ray.dir, outputOpacity);
        accumulateValue(outputOpacity, 1.f, outputOpacity);
        remainingT = vec3(0.f);
        if (!volumeHit)
          depth = surfaceHit.t;
      } else if (surfaceHit.foundHit) {
        MaterialShadingState shadingState;
        materialInitShading(
            &shadingState, frameData, *surfaceHit.material, surfaceHit);

        const float alpha = materialEvaluateOpacity(shadingState);
        const vec3 transmission = materialEvaluateTransmission(shadingState);

        // Reflected + emitted radiance from this surface.
        const auto refl =
            ShadingPolicy::shadeSurface(shadingState, ss, ray, surfaceHit);

        if constexpr (std::is_same_v<std::decay_t<decltype(refl)>, SurfaceRadiance>) {
          outputColor += remainingT
              * (alpha * depthCue(surfaceHit.hitpoint, refl.surface));
          if (glm::any(glm::notEqual(refl.volume, glm::dvec3(0.)))) {
            double visibility = 1.;
            if constexpr (ShadingPolicy::appliesFog())
              visibility = fogAppearance(frameData, surfaceHit.hitpoint, cameraOrigin)
                               .visibility;
            outputColor += narrowVolumeRadiance(
                glm::dvec3(remainingT) * (double(alpha) * visibility) * refl.volume);
          }
        } else
          outputColor +=
              remainingT * (alpha * depthCue(surfaceHit.hitpoint, refl));
        // AOVs stay on the scalar coverage track (not the colored remainingT).
        accumulateValue(outputAlbedo,
            materialEvaluateTint(shadingState) * alpha,
            outputOpacity);
        const vec3 materialNormal = materialEvaluateNormal(shadingState);
        const float materialNormalLength = glm::length(materialNormal);
        const vec3 outputMaterialNormal =
            materialNormalLength > MIN_NORMAL_LENGTH
            ? materialNormal * (1.f / materialNormalLength)
            : FALLBACK_NORMAL;
        accumulateNormal(outputNormal, outputMaterialNormal, outputOpacity);
        accumulateValue(outputOpacity, alpha, outputOpacity);
        remainingT *= (1.f - alpha * (1.f - transmission));

        if (!volumeHit) {
          depth = surfaceHit.t;
          primID = surfaceHit.primID;
          objID = surfaceHit.objID;
          instID = surfaceHit.instID;
        }

        // Advance straight through to the next surface (no bending).
        ray.t.lower = surfaceHit.t + surfaceHit.epsilon;
      }

      if (recordIds) {
        setPixelIds(frameData.fb, ss.pixel, depth, primID, objID, instID);
      }

      if (!surfaceHit.foundHit)
        break;
    }

    // HDRI background fills the remaining transmittance and marks the pixel
    // covered for the AOV/alpha track.
    if (vec3 hdri; getBackgroundLight(frameData, ray.dir, hdri)) {
      outputColor += remainingT * hdri;
      remainingT = vec3(0.f);
      accumulateValue(outputOpacity, 1.f, outputOpacity);
    }

    accumPixelSample(frameData,
        ss.pixel,
        vec4(outputColor, outputOpacity),
        outputAlbedo,
        outputNormal);
  }
}

} // namespace visrtx
