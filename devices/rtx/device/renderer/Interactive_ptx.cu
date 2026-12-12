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

// visrtx
#include "gpu/evalShading.h"
#include "gpu/gpu_math.h"
#include "gpu/gpu_objects.h"
#include "gpu/gpu_util.h"
#include "gpu/intersectRay.h"
#include "gpu/renderer/common.h"
#include "gpu/renderer/raygen_helpers.h"
#include "gpu/renderer/shadowTransmittance.h"
#include "gpu/renderer/volumeEmitterLighting.h"
#include "gpu/sampleLight.h"
#include "gpu/shadingState.h"
#include "gpu/shading_api.h"
#include "gpu/volumePhase.h"

// glm
#include <glm/common.hpp>
#include <glm/ext/vector_float4.hpp>
#include <glm/geometric.hpp>
#include <glm/vector_relational.hpp>

// std
#include <climits>
#include <cmath>
#include <limits>

namespace visrtx {

DECLARE_FRAME_DATA(frameData)

// AO occlusion from surface shadow transmittance (1 = fully blocked).
static VISRTX_DEVICE float surfaceShadowOcclusion(
    ScreenSample &ss, const Ray &r)
{
  return 1.0f - luminance(surfaceShadowTransmittance(ss, r));
}

// Ordinary light shadows retain the preview's opacity/early-out policy.
// Bounded volume-light connections instead multiply transmission along the
// same trace, without ever reconstructing it from coverage.
struct VolumeShadow
{
  float opacity{0.f};
  float T{1.f};
};

static VISRTX_DEVICE float interactiveVolumeShadowT(
    ScreenSample &ss, const Ray &r, bool preserveTransmittance = false)
{
  VolumeShadow shadow;
  traceVolumeShadow(ss, r, shadow, preserveTransmittance);
  return preserveTransmittance ? shadow.T : 1.f - shadow.opacity;
}

struct SingleScatterLighting
{
  static VISRTX_DEVICE bool enabled()
  {
    return hasMediumIncidentLight(frameData)
        || frameData.world.numVolumeEmitters;
  }

  VISRTX_DEVICE glm::dvec3 operator()(ScreenSample &ss,
      const Ray &ray,
      const VolumeScatterSample &point) const
  {
    const vec3 origin = ray.org + ray.dir * point.t;
    const bool incident = hasMediumIncidentLight(frameData);
    const bool haveVolume = frameData.world.numVolumeEmitters > 0;
    const float familyMass = incident && haveVolume ? .5f : 1.f;
    if (haveVolume && (!incident || pcg_uniform(&ss.rs) < familyMass)) {
      return sampleVolumeLighting(
          ss,
          origin,
          origin,
          false,
          INT_MAX,
          [&](const vec3 &wi) {
            return point.weight
                * (evaluatePhase(point.anisotropy, dot(ray.dir, wi))
                    / familyMass);
          },
          [&](const Ray &r) {
#ifdef VISRTX_TRACE_VOLUME_CONNECTIONS
            printf("MDL volume connection %u %u z=%g\n",
                ss.pixel.x,
                ss.pixel.y,
                origin.z);
#endif
            return interactiveVolumeShadowT(ss, r, /*preserveTransmittance=*/true);
          });
    }
    const auto [ls, source] = sampleMediumLight(ss, origin);
    const float pdf = familyMass * ls.pdf;
    if (!(pdf > 0.f && ls.dist > 0.f)
        || !glm::any(glm::greaterThan(ls.radiance, vec3(0.f))))
      return glm::dvec3(0.);
    const vec3 dir = normalize(ls.dir);
    const float phase = evaluatePhase(point.anisotropy, dot(ray.dir, dir));
    // Both traversables see the full connection. Exclude the sampled mesh
    // endpoint by identity, so nearby blockers still cast a shadow.
    const Ray shadow = {origin, dir, {0.f, ls.dist}};
#ifdef VISRTX_TRACE_VOLUME_CONNECTIONS
    // Bounded one-spp --intervals probe in TestMdlVolumeSingleScatter.
    printf(source ? "MDL connection %u %u z=%g\n"
                  : "MDL ambient connection %u %u z=%g\n",
        ss.pixel.x,
        ss.pixel.y,
        origin.z);
#endif
    const vec3 visibility =
        surfaceShadowTransmittance(ss, shadow, source, ls.emitterPrim);
    if (!glm::any(glm::greaterThan(visibility, vec3(0.f))))
      return glm::dvec3(0.);
    const float mediumT =
        interactiveVolumeShadowT(ss, shadow, /*preserveTransmittance=*/true);
    return glm::dvec3(
        point.weight * ls.radiance * visibility * (phase * mediumT / pdf));
  }
};

// The preview samples only one reflection direction. Integrate its owned
// sources up to an opaque boundary or escape. A cutout changes coverage,
// not direction or source ownership. Retain T across domains AND surfaces.
static VISRTX_DEVICE glm::dvec3 reflectedVolumeRadiance(ScreenSample &ss,
    Ray ray,
    SurfaceHit boundary,
    bool skipRegistered,
    float &endpointT)
{
  const auto &fd = *ss.frameData;
  double T = 1.;
  glm::dvec3 radiance(0.);
  bool firstInterval = true;
  while (T > 0. && ray.t.lower < ray.t.upper) {
    Ray interval = ray;
    if (boundary.foundHit)
      interval.t.upper = boundary.t;
    while (T > 0. && interval.t.lower < interval.t.upper) {
      VolumeHit hit{};
      intersectVolume(ss, interval, RayType::PRIMARY, &hit);
      if (!hit.foundHit)
        break;
      hit.localRay.t.upper = fminf(hit.localRay.t.upper, interval.t.upper);
      if (!(hit.localRay.t.upper > interval.t.lower))
        break;
      glm::dvec3 emission(0.);
      vec3 appearance(0.f);
      const bool deposit = hit.volume->type == VolumeType::MDL
          && !(skipRegistered && registeredVolumeEmitter(fd.world, hit));
      VolumeMarch march{0.f, fd.renderer.inverseVolumeSamplingRate};
      float segmentT = 1.f;
      march.transmittance = &segmentT;
      march.emission = deposit ? &emission : nullptr;
      if (volumeEvent(*hit.volume) == VolumeEvent::Appearance)
        march.albedo = &appearance;
      rayMarchVolume(ss, hit, march);
      radiance += T * (emission + glm::dvec3(appearance));
      T *= segmentT;
      interval.t.lower = hit.localRay.t.upper;
    }
    if (firstInterval) {
      endpointT = float(T);
      firstInterval = false;
    }
    if (!boundary.foundHit || !(T > 0.)
        || (!fd.world.hasTraversalOwnedVolumeSource
            && (skipRegistered || !fd.world.numVolumeEmitters)))
      break;
    T *= uncoveredVolumeRayFraction(ss, boundary);
    ray.t.lower = nextafterf(boundary.t, INFINITY);
    if (!(T > 0. && ray.t.lower < ray.t.upper))
      break;
    boundary = {};
    intersectSurface(ss,
        ray,
        RayType::PRIMARY,
        &boundary,
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,
        secondaryWithAllLightsMask());
  }
  return radiance;
}

// Interactive shading policy for templated rendering loop //////////////////

struct InteractiveShadingPolicy
{
  // Camera rays see the proxies of lights whose `visible` is true (ADR 0009);
  // renderPixel deposits them.
  static VISRTX_DEVICE constexpr uint32_t primaryVisibilityMask()
  {
    return primaryWithVisibleLightsMask();
  }

  // Appearance renderer: camera-visible surfaces are depth-cued.
  static VISRTX_DEVICE constexpr bool appliesFog()
  {
    return true;
  }

  static VISRTX_DEVICE SurfaceRadiance shadeSurface(
      const MaterialShadingState &shadingState,
      ScreenSample &ss,
      const Ray &ray,
      const SurfaceHit &hit)
  {
    const auto &rendererParams = frameData.renderer;
    const auto &interactiveParams = rendererParams.params.interactive;
    auto &world = frameData.world;

    // AO modulates only the ambient term below, so the shadow-ray batch is
    // pure waste when ambient can't contribute.
    const bool ambientVisible = rendererParams.ambientIntensity > 0.f
        && luminance(rendererParams.ambientColor) > 0.f;
    const float aoFactor = (ambientVisible && interactiveParams.aoSamples > 0)
        ? computeAO(ss,
              ray,
              hit,
              rendererParams.occlusionDistance,
              interactiveParams.aoSamples,
              &surfaceShadowOcclusion)
        : 1.f;

    vec3 contrib = materialEvaluateEmission(shadingState, -ray.dir);
    glm::dvec3 volumeContrib(0.);

    // AO modulates ONLY the ambient (sky) term. Direct lights carry their own
    // shadow attenuation and emission is never occluded, so scaling the whole
    // contribution by aoFactor (as before) blacked out surfaces enclosed by
    // geometry.
    contrib += aoFactor * rendererParams.ambientColor
        * rendererParams.ambientIntensity * materialEvaluateTint(shadingState);

    const vec3 shadowOrigin = shadingHitpoint(hit) + hit.Ng * hit.epsilon;

    const auto receiver = world.numVolumeEmitters
        ? volumeLightReceiver(shadingState, *hit.material)
        : VolumeLightReceiver::None;
    if (receiver != VolumeLightReceiver::None) {
      volumeContrib += sampleVolumeLighting(
          ss,
          hit.hitpoint,
          hit.hitpoint + hit.Ng * hit.epsilon,
          false,
          INT_MAX,
          [&](const vec3 &wi) {
            return materialEvalBsdf(shadingState, -ray.dir, wi);
          },
          [&](const Ray &r) {
            return interactiveVolumeShadowT(ss, r, /*preserveTransmittance=*/true);
          });
    }

    // The cosine-hemisphere env stratum below runs whenever the world has an
    // HDRI, so its density belongs in every env MIS denominator on this hit.
    const bool haveHdri = world.numHdriLightInstances > 0;

    // One light instance's NEE contribution, scaled by `weight`. `weight` is 1
    // when every light is sampled and 1/(K*pPick) when a stochastic subset is
    // drawn, so the accumulated image converges to the full deterministic sum.
    auto addLightContribution = [&](size_t i, float weight) {
      const auto &light = world.lightInstances[i];
      auto lightSample = sampleLight(ss,
          shadowOrigin,
          light.lightIndex,
          light.xfm,
          light.surfaceInstanceIndex);

      if (lightSample.pdf == 0.0f)
        return;

      const auto &lightData = frameData.registry.lights[light.lightIndex];
      const LightType lightType = lightData.type;

      // Hemisphere folding: the HDRI CDF samples the whole sphere, so about
      // half its samples land below the horizon where the BSDF is zero — the
      // sample and its shadow ray are spent for nothing. Reflect those back
      // across the shading normal and pay for it in the density (two texels
      // now map to every visible direction, which hdriFoldedPdf sums). The
      // estimator denominator also stops being filtered radiance and becomes
      // the true CDF-cell density, which was biased on coarse maps.
      float envFoldedPdf = 0.0f;
      if (lightType == LightType::HDRI) {
        if (!(dot(lightSample.dir, hit.Ns) > 0.0f))
          lightSample.dir = reflectAcrossNormal(lightSample.dir, hit.Ns);
        // Every technique estimates the full environment, so evaluate the sum
        // over all HDRIs here rather than this one instance's radiance.
        getEnvironmentLight(frameData, lightSample.dir, lightSample.radiance);
        envFoldedPdf =
            hdriFoldedPdf(lightData, light.xfm, lightSample.dir, hit.Ns);
        if (!(envFoldedPdf > 0.0f))
          return;
      }

      // A Geometry Light's sampled point is on real emissive geometry; stop the
      // shadow ray short of it or it self-occludes on that surface.
      const float shadowDist = lightType == LightType::GEOMETRY
          ? lightSample.dist * (1.0f - GEOMETRY_LIGHT_SHADOW_EPSILON)
          : lightSample.dist;
      const Ray shadowRay = {
          shadowOrigin,
          lightSample.dir,
          {hit.epsilon, shadowDist},
      };

      // Surface shadows are tinted (vec3); volume shadows stay scalar.
      const vec3 surfaceTransmittance =
          surfaceShadowTransmittance(ss, shadowRay);
      const float volumeTransmittance =
          interactiveVolumeShadowT(ss, shadowRay);
      const vec3 attenuation = surfaceTransmittance * volumeTransmittance;

      if (glm::all(
              glm::lessThanEqual(attenuation, vec3(MIN_CONTRIBUTION_EPSILON))))
        return;

      const vec3 fCos =
          materialEvalBsdf(shadingState, -ray.dir, lightSample.dir);
      // Folded env NEE divides by the folded CDF density, not by the sampler's
      // reported (full-sphere, radiance-based) pdf.
      const float neePdf =
          lightType == LightType::HDRI ? envFoldedPdf : lightSample.pdf;
      vec3 thisLightContrib = fCos * lightSample.radiance / neePdf;

      // Environment MIS (balance heuristic): the HDRI is the only light the
      // indirect bounce's escape can also reach, and the cosine stratum below
      // reaches it too, so combine the three estimators instead of summing them
      // (which double-counted the env). p_L is the unweighted sum of the
      // per-instance folded CDF densities — each instance is sampled as its own
      // technique here, unlike Quality where one Light Pick makes it a
      // pick-weighted mixture. The 1/(K*pPick) reweight keeps E[stochastic] ==
      // the all-lights sum, so this stays MIS-consistent whether we sample all
      // lights or a subset. Non-env lights keep wNee = 1.
      if (lightType == LightType::HDRI) {
        // This instance is one technique among all of them: the numerator is
        // its own density (the one the estimator divided by), the denominator
        // the sum over every technique that could have produced this
        // direction. They coincide for a single HDRI; with several, using the
        // sum in the numerator would over-weight each instance by the number
        // of instances.
        const float pLightAll =
            envFoldedHemiPdf(frameData, lightSample.dir, hit.Ns);
        const float pBsdf =
            materialEvalPdf(shadingState, -ray.dir, lightSample.dir);
        // lightType == HDRI implies the cosine stratum ran on this hit.
        const float pCosine =
            fmaxf(0.0f, dot(lightSample.dir, hit.Ns)) * kInvPi;
        const float pSum = pLightAll + pBsdf + pCosine;
        thisLightContrib *= pSum > 0.0f ? envFoldedPdf / pSum : 0.0f;
      }

      contrib += weight * thisLightContrib * attenuation;
    };

    // `maxSampledLights` caps the shadow-ray budget per hit. When the scene has
    // more light instances than the cap, importance-sample that many via the
    // world's Pick-Power CDF instead of looping all of them; otherwise keep the
    // exact all-lights sum (pixel-identical to an unlimited budget).
    const size_t numLights = world.numLightInstances;
    const int maxSampled = interactiveParams.maxSampledLights;
    const bool sampleAllLights =
        maxSampled <= 0 || numLights <= size_t(maxSampled);

    if (sampleAllLights) {
      for (size_t i = 0; i < numLights; i++)
        addLightContribution(i, 1.0f);
    } else {
      const int numPicks = maxSampled;
      for (int s = 0; s < numPicks; s++) {
        float pPick;
        const size_t idx = pickSurfacePhysicalLight(ss, pPick);
        if (pPick > 0.0f)
          addLightContribution(idx, 1.0f / (float(numPicks) * pPick));
      }
    }

    // Cosine-hemisphere env NEE. A luminance CDF concentrates on the brightest
    // texels (the sun), but on a matte surface under a broad sky most of the
    // irradiance is diffuse — exactly where that CDF is a poor match and the
    // single CDF sample per hit is noisiest. This second stratum samples
    // proportional to the cosine instead and MIS-combines with the CDF, so
    // whichever technique fits the map wins per-direction. Unlike the NEE loop
    // it is not gated on a Light Pick: it always runs when an HDRI exists, so
    // p_C carries no pick factor on either side of the weight.
    if (haveHdri) {
      const vec3 dirC = sampleHemisphere(ss.rs, hit.Ns);
      const float cosC = fmaxf(0.0f, dot(dirC, hit.Ns));
      vec3 envRadiance;
      if (cosC > 0.0f && getEnvironmentLight(frameData, dirC, envRadiance)) {
        const float pCosine = cosC * kInvPi;
        const float pLight = envFoldedHemiPdf(frameData, dirC, hit.Ns);
        const float pBsdf = materialEvalPdf(shadingState, -ray.dir, dirC);
        const float pSum = pCosine + pLight + pBsdf;
        if (pCosine > 0.0f && pSum > 0.0f) {
          const vec3 fCos = materialEvalBsdf(shadingState, -ray.dir, dirC);
          const vec3 contribC = (pCosine / pSum) * fCos * envRadiance / pCosine;
          if (glm::any(
                  glm::greaterThan(contribC, vec3(MIN_CONTRIBUTION_EPSILON)))) {
            const Ray shadowRay = {
                shadowOrigin,
                dirC,
                {hit.epsilon, std::numeric_limits<float>::max()},
            };
            const vec3 attenuation = surfaceShadowTransmittance(ss, shadowRay)
                * interactiveVolumeShadowT(ss, shadowRay);
            contrib += contribC * attenuation;
          }
        }
      }
    }

    // Single indirect bounce — REFLECTION only. Transmission/refraction is
    // owned by the flat compositing loop, so a through-surface continuation is
    // discarded here to avoid double-counting the transmitted background.
    NextRay nextRay = materialNextRay(shadingState, ray, ss.rs);
    if (!continuesThroughSurface(nextRay)
        && glm::any(glm::greaterThan(nextRay.contributionWeight, vec3(0.f)))) {
      Ray bounceRay = {
          hit.hitpoint + hit.Ng * hit.epsilon, normalize(nextRay.direction)};

      SurfaceHit bounceHit;
      bounceHit.foundHit = false;
      // The bounce sees every light proxy, visible or not: a light is opaque to
      // continuation rays, so the reflection must stop at it rather than show
      // what lies behind.
      intersectSurface(ss,
          bounceRay,
          RayType::PRIMARY,
          &bounceHit,
          OPTIX_RAY_FLAG_DISABLE_ANYHIT,
          secondaryWithAllLightsMask());

      // A matched continuation can collect only sources omitted from the
      // snapshot. An unmatched reflection (including a mirror) owns all.
      const bool volumeMatched =
          receiver == VolumeLightReceiver::MatchedContinuation;
      float endpointT = 1.f;
      if (world.numVolumeInstances)
        volumeContrib += glm::dvec3(nextRay.contributionWeight)
            * reflectedVolumeRadiance(
                ss, bounceRay, bounceHit, volumeMatched, endpointT);
      if (bounceHit.foundHit && bounceHit.isLightProxy()) {
        // Deposit nothing. An area light is a registered, NEE-sampled emitter
        // and the loop above already counted its full contribution -- the same
        // rule that keeps a sampleable emissive surface out of the deposit
        // below. Weighting the two against each other would need Interactive's
        // NEE density here; until then the reflection of the light itself is
        // owed to NEE, and stays absent off a mirror exactly as an emissive
        // surface's does.
      } else if (bounceHit.foundHit) {
        MaterialShadingState bounceShadingState;
        materialInitShading(
            &bounceShadingState, frameData, *bounceHit.material, bounceHit);

        auto sampleDir = randomDir(ss.rs, bounceHit.Ns);
        auto cosineT = dot(bounceHit.Ns, sampleDir);
        auto color = materialEvaluateTint(bounceShadingState) * cosineT
            * rendererParams.ambientColor * rendererParams.ambientIntensity;

        // An emitter reached only by the reflection bounce: deposit its
        // emission so it appears in reflections and lights via the forward
        // path. Guarded to UNREGISTERED emitters — a registered (sampleable)
        // one is already covered by the NEE loop above, so depositing here too
        // would double- count it. Matches the ADR 0007 "miss = variance" goal
        // for Interactive.
        if (!bounceHit.material->emissionIsSampleable)
          color += materialEvaluateEmission(bounceShadingState, -bounceRay.dir);
        contrib += endpointT * color * nextRay.contributionWeight;
      } else {
        vec3 hdri;
        // Illumination, not the camera backdrop: an indirect bounce must see
        // hidden HDRIs, exactly as both NEE strata above do. Using the
        // visible-only lookup here would drop the w_bsdf share of a hidden
        // HDRI's energy, since all three techniques share one MIS partition.
        // (The straight-through backdrop in raygen_helpers.h stays visible-
        // only.)
        if (getEnvironmentLight(frameData, bounceRay.dir, hdri)) {
          // Env MIS escape side: weight the BSDF-sampled escape by the same
          // balance heuristic, and against the same two NEE densities, as the
          // loop above — p_L is the folded CDF sum and p_C the cosine stratum,
          // both evaluated at the surface that spawned this bounce. A delta /
          // through-surface lobe reports +inf => wBsdf = 1; here the bounce is
          // reflection-only so nextRay.pdf is finite.
          const float pLight =
              envFoldedHemiPdf(frameData, bounceRay.dir, hit.Ns);
          const float pCosine = haveHdri
              ? fmaxf(0.0f, dot(bounceRay.dir, hit.Ns)) * kInvPi
              : 0.0f;

          const float wBsdf = isinf(nextRay.pdf)
              ? 1.0f
              : nextRay.pdf / (nextRay.pdf + pLight + pCosine);
          contrib += endpointT * wBsdf * hdri * nextRay.contributionWeight;
        }
      }
    }

    return {contrib, volumeContrib};
  }
};

// OptiX programs /////////////////////////////////////////////////////////////

VISRTX_GLOBAL void __closesthit__shadow()
{
  // no-op
}

VISRTX_GLOBAL void __miss__shadow()
{
  // no-op
}

VISRTX_GLOBAL void __anyhit__shadow()
{
  auto &rendererParams = frameData.renderer.params;

  if (ray::isIntersectingSurfaces()) {
    ray::cullCutPlane();
    auto &shadow = ray::rayData<SurfaceShadow>();
    if (shadow.target && shadow.targetPrim == ray::primID()
        && shadow.target->surfaceInstanceIndex
            == DeviceObjectIndex(ray::instID())
        && frameData.world.surfaceInstances[ray::instID()]
                .surfaces[ray::objID()]
            == shadow.target->emitterSurface) {
      optixIgnoreIntersection();
      return;
    }
    SurfaceHit hit;
    ray::populateSurfaceHit(hit);
    auto &transmittance = shadow.transmittance;

    // Fully opaque material: skip the init/opacity callable chain.
    if (hit.material->isFullyOpaque) {
      transmittance = vec3(0.0f);
      optixTerminateRay();
      return;
    }

    MaterialShadingState shadingState;
    materialInitShading(&shadingState, frameData, *hit.material, hit);
    const float alpha = materialEvaluateOpacity(shadingState);
    const vec3 T = materialEvaluateTransmission(shadingState);

    transmittance *= (1.0f - alpha * (1.0f - T));

    if (glm::all(
            glm::lessThanEqual(transmittance, vec3(1.f - OPACITY_THRESHOLD))))
      optixTerminateRay();
    else
      optixIgnoreIntersection();
  } else {
    auto &shadow = ray::rayData<VolumeShadow>();
    auto &ss = ray::screenSample();
    VolumeHit hit;
    ray::populateVolumeHit(hit);
    VolumeMarch march{shadow.opacity,
        rendererParams.interactive.inverseVolumeSamplingRateShadows};
    if (ss.preserveVolumeTransmittance)
      march.transmittance = &shadow.T;
    rayMarchVolume(ss, hit, march);
    shadow.opacity = march.opacity;
    if (march.transmittance ? shadow.T > 0.f
                            : shadow.opacity < OPACITY_THRESHOLD)
      optixIgnoreIntersection();
  }
}

VISRTX_GLOBAL void __anyhit__shading()
{
  ray::cullbackFaces();
  ray::cullCutPlane();
}

VISRTX_GLOBAL void __closesthit__shading()
{
  ray::populateHit();
}

// Analytic area-light proxy closest-hit (ADR 0009). Separate from
// __closesthit__shading because a proxy carries no Surface/Material/Geometry.
VISRTX_GLOBAL void __closesthit__lightProxy()
{
  ray::populateLightProxyHit();
}

VISRTX_GLOBAL void __miss__shading()
{
  if (ray::isIntersectingSurfaces()) {
    auto &hit = ray::rayData<SurfaceHit>();
    hit.foundHit = false;
  } else {
    auto &hit = ray::rayData<VolumeHit>();
    hit.foundHit = false;
  }
}

VISRTX_GLOBAL void __raygen__()
{
  auto ss = createScreenSample(frameData);
  if (pixelOutOfFrame(ss.pixel, frameData.fb))
    return;

  renderPixel<InteractiveShadingPolicy>(frameData, ss, SingleScatterLighting{});
}

} // namespace visrtx
