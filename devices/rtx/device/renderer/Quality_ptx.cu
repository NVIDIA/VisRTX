/*
 * Copyright (c) 2019-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <optix_device.h>
#include "gpu/createScreenSample.h"
#include "gpu/evalShading.h"
#include "gpu/gpu_debug.h"
#include "gpu/gpu_decl.h"
#include "gpu/gpu_math.h"
#include "gpu/gpu_util.h"
#include "gpu/intersectRay.h"
#include "gpu/lightPickPower.h"
#include "gpu/lightProxyRadiance.h"
#include "gpu/populateHit.h"
#include "gpu/renderer/common.h"
#include "gpu/renderer/fog.h"
#include "gpu/renderer/shadowTransmittance.h"
#include "gpu/renderer/volumeEmitterLighting.h"
#include "gpu/volumeRadiance.h"
#include "gpu/sampleLight.h"
#include "gpu/sampleOrdinal.h"
#include "gpu/shadingState.h"
#include "gpu/volumeIntegration.h"
#include "gpu/volumePhase.h"

#include <limits>

namespace visrtx {

constexpr float ATTENUATION_EPSILON = std::numeric_limits<float>::epsilon();
// Pre-shadow skip: a contribution below SHADOW_SKIP_EPSILON can't survive RGB
// quantisation even unattenuated, so skipping the trace entirely costs nothing.
constexpr float SHADOW_SKIP_EPSILON = 1.0e-5f;
constexpr int RUSSIAN_ROULETTE_START_DEPTH = 3;

constexpr int RUSSIAN_ROULETTE_START_DEPTH_VOLUME = 1;

DECLARE_FRAME_DATA(frameData)

struct SampleDetails
{
  vec3 color;
  float opacity;
  vec3 albedo;
  float depth;
  vec3 normal;
};

VISRTX_DEVICE void accumPixelSample(
    const FrameGPUData &frame, const uvec2 &pixel, const SampleDetails &sample)
{
  accumPixelSample(frame,
      pixel,
      vec4(sample.color, sample.opacity),
      sample.albedo,
      sample.normal);
}

// Per-channel surface shadow blocking (vec3): opacity scaled by how much light
// the tinted transmission lets through. Component-wise 0 = transparent,
// 1 = fully blocking.
VISRTX_DEVICE vec3 shadowBlocking(const MaterialShadingState &shadingState)
{
  return materialEvaluateOpacity(shadingState)
      * (1.0f - materialEvaluateTransmission(shadingState));
}

VISRTX_DEVICE bool shouldTerminatePath(ScreenSample &ss,
    int depth,
    vec3 &contribution,
    bool useRussianRoulette,
    int rrStartDepth = RUSSIAN_ROULETTE_START_DEPTH,
    float maxSurvivalProb = 0.95f)
{
  const float maxContribution =
      glm::max(contribution.x, glm::max(contribution.y, contribution.z));
  if (!(maxContribution > 0.f))
    return true;

  if (!useRussianRoulette || depth < rrStartDepth)
    return false;

  // Match the rescaling probability to the discrete uniform draw. Even a
  // very dim path has one chance in 2^24 to reach a bright source.
  const float survivalProb =
      ceilf(glm::min(maxContribution, maxSurvivalProb) * 0x1p24f) * 0x1p-24f;
  if (pcg_uniform(&ss.rs) >= survivalProb)
    return true;

  contribution /= survivalProb;
  return false;
}

// A NEE light sample plus which BSDF-reachable kind it is. The environment (env
// MIS) and Geometry Lights can both also be hit by a BSDF escape/continuation,
// so both get a balance-heuristic weight; all other light types cannot, so they
// take w_nee = 1.
struct SurfaceLightSample
{
  LightSample ls;
  bool isEnv;
  bool isGeometry;
  // An analytic AREA light that now has a traceable proxy (ADR 0009). Like a
  // Geometry Light, it is reachable by BOTH next-event estimation and a BSDF
  // continuation, so its NEE contribution must be MIS-weighted against the
  // hit-side deposit. Without this the two sides each claim the full
  // contribution and the light is counted twice.
  bool isHittableArea;
};

// Power (relative flux) of the ambient term, treated as an infinite hemisphere
// light so it competes in the same Pick Power currency as the light instances
// (irradiance × scene cross-section, matching lightPickPower's infinite
// lights).
VISRTX_DEVICE float ambientPickPower(const FrameGPUData &frameData)
{
  const auto &r = frameData.renderer;
  if (r.ambientIntensity <= 0.0f)
    return 0.0f;
  const float radius = frameData.world.sceneRadius;
  // Irradiance from a constant-radiance ambient hemisphere is pi * L; times the
  // scene cross-section pi * R^2 for the flux the pick weights compare.
  return luminance(r.ambientColor) * r.ambientIntensity * kPi * kPi * radius
      * radius;
}

// Pick a light instance ∝ Pick Power via the world's cumulative CDF. Clamped so
// float rounding at u≈1 cannot index past the last instance.
VISRTX_DEVICE size_t pickLightInstance(const WorldGPUData &world, float u)
{
  const size_t n = world.numLightInstances;
  const size_t idx =
      size_t(detail::inverseSampleCDF(world.lightPickCdf, int(n), u));
  return glm::min(idx, n - 1);
}

// Discrete probability that pickLightInstance selected `idx`, folded with the
// ambient stratum so P(pick) sums to 1 across every pick candidate.
// lightPickDelta holds power_i normalized by the double cumulative total, so
// folding in totalLightPower/totalPower reweights it onto the ambient-inclusive
// partition.
VISRTX_DEVICE float instancePickProbability(
    const WorldGPUData &world, size_t idx, float totalPower)
{
  // Read the precomputed per-slot mass (power_i/total): a dim light's interval,
  // stored directly as float, survives here — differencing adjacent ≈1.0 CDF
  // entries at float would collapse it even though the double CDF made it
  // selectable.
  return world.lightPickDelta[idx] * world.totalLightPower / totalPower;
}

// The folded CDF technique picks one light, so its density is a mixture of
// per-instance densities weighted by each instance's discrete pick probability.
// Interactive samples every light instead and must not use this mixture.
VISRTX_DEVICE float envHemiPdf(
    const FrameGPUData &fd, const vec3 &dir, const vec3 &ns)
{
  if (!(dot(dir, ns) > 0.0f))
    return 0.0f;
  const auto &world = fd.world;
  const float ambientPower = ambientPickPower(fd);
  const float totalPower = world.totalLightPower + ambientPower;
  const size_t numStrata =
      world.numLightInstances + (ambientPower > 0.0f ? 1 : 0);
  float pdf = 0.0f;
  for (size_t i = 0; i < world.numHdriLightInstances; ++i) {
    const auto &instance = world.hdriLightInstances[i];
    const auto &light = fd.registry.lights[instance.lightIndex];
    // Match World::appendLight's sanitization, as geometryLightHitPdf does.
    const float power = lightPickPower(light, instance.xfm, world.sceneRadius);
    const float pickProb = totalPower > 0.0f
        ? ((power > 0.0f && isfinite(power)) ? power / totalPower : 0.0f)
        : (numStrata > 0 ? 1.0f / float(numStrata) : 0.0f);
    pdf += pickProb * hdriFoldedPdf(light, instance.xfm, dir, ns);
  }
  return pdf;
}

// NEE density a Geometry Light would report for a BSDF ray that hit it, for the
// hit-side MIS weight. Recomputed from the hit — the same exact per-triangle
// Jacobian the sampler uses and the same isotropic pick probability the CDF
// used — so wNee and wBsdf evaluate one pdf function and partition to 1.
// Returns 0 when the hit surface is not a Geometry Light (deposit stays weight
// 1). Pick Power uses the same emission the CDF was built from so the two sides
// agree: the material's emissionAverage for a non-constant emitter (a mean for
// native textured emission; for MDL the dynamic-recipe live mean, or the unit
// proxy when no recipe resolves), and the hit's own (constant) emission
// otherwise. `emission` is the surface's evaluated radiance.
// `origin` is the vertex that SCATTERED the current path segment, not the
// current ray origin: a coverage pass-through re-origins the ray at the cutout
// without changing bsdfPdf, and the NEE this density competes against was
// drawn from the scattering vertex, so distance and cosine must be measured
// from there or the two MIS weights stop summing to 1.
VISRTX_DEVICE float geometryLightHitPdf(const FrameGPUData &frameData,
    const SurfaceHit &hit,
    const vec3 &origin,
    bool includeSurfacePick)
{
  // Only a sampleable-emissive area-samplable surface is a Geometry Light. The
  // type guard is load-bearing: GeometryGPUData is a union, so reading `.tri`/
  // `.sphere` on the wrong type (never NEE-sampled) would misread it and
  // wrongly down-weight the deposit.
  if (!hit.material->emissionIsSampleable)
    return 0.0f;
  // objectToWorld is a row-stored mat3x4 (glm column i = OptiX row i of M), so
  // mat3(objectToWorld) is Mᵀ; transpose it back to M — the linear map the NEE
  // sampler uses via xfmVec — or the area Jacobian is wrong under a
  // non-symmetric instance transform (rotation + non-uniform scale).
  const mat3 o2w = transpose(mat3(hit.instance->objectToWorld));
  const vec3 toHit = hit.hitpoint - origin;
  const float dist = length(toHit);
  if (!(dist > 0.0f))
    return 0.0f;
  const float cosTheta = fabsf(dot(hit.Ng, toHit / dist));
  if (cosTheta <= 0.0f)
    return 0.0f;

  // Per-type: the exact solid-angle pdf the NEE sampler would report for this
  // hit, plus the object-space total area feeding the pick probability. Kept
  // identical to the samplers in sampleLight.h so wNee and wBsdf partition
  // to 1.
  float solidAnglePdf = 0.0f;
  float totalArea = 0.0f;

  if (hit.geometry->type == GeometryType::TRIANGLE) {
    const auto &tri = hit.geometry->tri;
    if (tri.totalArea <= 0.0f || tri.numPrimitives == 0)
      return 0.0f;
    const uvec3 idx = detail::triangleIndices(tri, hit.primID);
    const vec3 v0 = tri.vertices[idx.x];
    const vec3 e1o = tri.vertices[idx.y] - v0;
    const vec3 e2o = tri.vertices[idx.z] - v0;
    const float worldTwice = length(cross(o2w * e1o, o2w * e2o));
    if (worldTwice <= 0.0f)
      return 0.0f;
    solidAnglePdf = detail::geometryLightSolidAnglePdf(
        length(cross(e1o, e2o)), worldTwice, tri.totalArea, dist, cosTheta);
    totalArea = tri.totalArea;
  } else {
    // Sphere/cylinder/cone samplers are SINGLE-sided (outward):
    // finishAreaLightSample culls the far hemisphere (cosTheta <= 0). hit.Ng is
    // ray-oriented so fabsf above cannot recover facing — an interior
    // (back-face) hit is never NEE-sampled, so its NEE pdf must be 0. Otherwise
    // the deposit sees pNee > 0 and down-weights via MIS while NEE contributes
    // nothing, losing the interior fraction (dark shell inside).
    if (!hit.isFrontFace)
      return 0.0f;
    // The unit-tangent samplers depend only on the OUTWARD object normal at the
    // point (worldAreaScale = |cross(M t1,M t2)|, invariant to the tangent
    // basis). Recover it generically from the world normal — o2wᵀ·Ng ∝ nObj
    // since Ng = normalize(M⁻ᵀ·nObj) — so no per-surface (lateral vs cap,
    // slant) math is needed and it matches finishAreaLightSample exactly.
    uint32_t numPrimitives = 0;
    if (hit.geometry->type == GeometryType::SPHERE) {
      totalArea = hit.geometry->sphere.totalArea;
      numPrimitives = hit.geometry->sphere.numPrimitives;
    } else if (hit.geometry->type == GeometryType::CYLINDER) {
      totalArea = hit.geometry->cylinder.totalArea;
      numPrimitives = hit.geometry->cylinder.numPrimitives;
    } else if (hit.geometry->type == GeometryType::CONE) {
      totalArea = hit.geometry->cone.totalArea;
      numPrimitives = hit.geometry->cone.numPrimitives;
    } else {
      return 0.0f;
    }
    if (totalArea <= 0.0f || numPrimitives == 0)
      return 0.0f;
    const vec3 nObj = normalize(transpose(o2w) * hit.Ng);
    const mat3 basis = computeOrthonormalBasis(nObj);
    const float worldAreaScale = length(cross(o2w * basis[0], o2w * basis[1]));
    if (worldAreaScale <= 0.0f)
      return 0.0f;
    solidAnglePdf = detail::geometryLightSolidAnglePdf(
        1.0f, worldAreaScale, totalArea, dist, cosTheta);
  }

  // Phase continuations do not MIS-weight emission. They ask only whether
  // medium NEE owns this hit: its conditional shape must have support, but
  // the medium light pick covers *every* instance, independent of surface
  // Pick Power. Don't let an underflowed surface mass duplicate the deposit.
  if (!includeSurfacePick)
    return solidAnglePdf;

  const float totalPower =
      frameData.world.totalLightPower + ambientPickPower(frameData);
  if (totalPower <= 0.0f)
    return 0.0f;

  LightGPUData ld{};
  ld.type = LightType::GEOMETRY;
  ld.geometry.geometryIndex = -1; // unused by lightPickPower
  // Use the exact non-negative magnitude the Geometry Light's CDF pick power
  // was built from — emissionAverage — so the hit-side pNee equals the
  // selection pick probability. Reading the per-hit (possibly signed,
  // per-point-varying) emission would disagree with the CDF and bias the
  // deposit's MIS weight.
  ld.geometry.radiance = hit.material->emissionAverage;
  ld.geometry.area = totalArea;
  // Apply the SAME (raw > 0 && finite) clamp World::appendLight uses when it
  // builds the CDF (World.cpp): a light whose recomputed Pick Power is
  // non-finite or non-positive contributes 0 to the host CDF, so its hit-side
  // pNee must be 0 too — else wEmission goes NaN/0 and disagrees with
  // selection.
  const float rawPick =
      lightPickPower(ld, mat4(o2w), frameData.world.sceneRadius);
  const float pickProb =
      (rawPick > 0.0f && isfinite(rawPick)) ? rawPick / totalPower : 0.0f;

  return solidAnglePdf * pickProb;
}

// Hit-side NEE density for an analytic area-light proxy (ADR 0009).
//
// The MIS crux. This must return EXACTLY the density sampleLights would have
// reported for this direction, or the balance heuristic weights the deposit
// against a density nothing sampled and the image is biased -- subtly, and in a
// way that is very hard to see.
//
// Both factors are therefore taken from the sampler's own sources: the
// solid-angle term is the shared leaf sampleRectLight calls, and the pick
// probability is instancePickProbability over the same lightPickDelta and power
// totals, indexed by the light instance the proxy stands for.
VISRTX_DEVICE float lightProxyHitPdf(const FrameGPUData &frameData,
    const SurfaceHit &hit,
    const vec3 &origin,
    bool includeSurfacePick)
{
  const auto &world = frameData.world;
  const auto &proxy = world.lightProxies[hit.lightProxyIndex];
  const auto &ld = frameData.registry.lights[proxy.lightIndex];

  // The solid-angle term, from the same shared leaf the sampler calls.
  float solidAnglePdf = 0.0f;
  if (ld.type == LightType::RECT) {
    const RectFrame frame = rectFrame(ld.rect, proxy.xfm);
    solidAnglePdf =
        rectRelateToPoint(ld.rect, frame, origin, hit.hitpoint).solidAnglePdf;
  } else if (ld.type == LightType::RING) {
    const vec3 axis = ringWorldAxis(ld.ring, proxy.xfm);
    solidAnglePdf =
        ringRelateToPoint(ld.ring, axis, origin, hit.hitpoint).solidAnglePdf;
  } else if (ld.type == LightType::SPHERE) {
    const vec3 center = xfmPoint(proxy.xfm, ld.sphere.position);
    solidAnglePdf = sphereRelateToPoint(ld.sphere, center, origin, hit.hitpoint)
                        .solidAnglePdf;
  } else
    return 0.0f;

  if (!(solidAnglePdf > 0.0f))
    return 0.0f;
  if (!includeSurfacePick)
    return solidAnglePdf; // full-support medium pick, as for Geometry Lights

  // Same ambient-inclusive partition the pick uses; without the ambient term
  // the pick probabilities would not sum to 1 and the two sides would disagree
  // whenever ambientRadiance is nonzero.
  const float totalPower = world.totalLightPower + ambientPickPower(frameData);
  if (!(totalPower > 0.0f)) {
    // All-dark fallback: the pick goes uniform over the strata, so the hit side
    // must too or a dark scene's MIS weights disagree.
    const size_t numStrata =
        world.numLightInstances + (ambientPickPower(frameData) > 0.0f ? 1 : 0);
    if (numStrata == 0)
      return 0.0f;
    return solidAnglePdf / float(numStrata);
  }

  return solidAnglePdf
      * instancePickProbability(world, proxy.lightInstanceIndex, totalPower);
}

// One Light Pick: which candidate (a light instance or the ambient term) was
// drawn, and its discrete pick probability folded into the returned pdf. Used
// for surface shading only.
struct PickedCandidate
{
  bool valid; // false when there are no candidates at all
  bool isAmbient;
  size_t instance; // index into world.lightInstances (when !isAmbient)
  float pickPdf; // probability of this pick, ∝ Pick Power
};

VISRTX_DEVICE PickedCandidate pickCandidate(ScreenSample &ss,
    const FrameGPUData &frameData,
    bool useQmc = false,
    uint32_t sampleIndex = 0,
    uint32_t pixelSeed = 0)
{
  const auto &world = frameData.world;
  const float ambientPower = ambientPickPower(frameData);
  const bool hasAmbient = ambientPower > 0.0f;

  auto uPick = [&](uint32_t dim) {
    return useQmc ? owenSobol(sampleIndex, dim, pixelSeed)
                  : pcg_uniform(&ss.rs);
  };

  if (world.numLightInstances == 0 && !hasAmbient)
    return {false, false, 0, 0.0f};

  const float totalPower = world.totalLightPower + ambientPower;

  // Fallback when no candidate carries Pick Power (all dark): uniform pick
  // keeps the estimator unbiased and avoids a divide-by-zero.
  if (!(totalPower > 0.0f)) {
    const size_t numStrata = world.numLightInstances + (hasAmbient ? 1 : 0);
    const size_t selected = glm::min(
        size_t(uPick(kSobolDimLightPick0) * float(numStrata)), numStrata - 1);
    const float pickPdf = 1.0f / float(numStrata);
    if (hasAmbient && selected == world.numLightInstances)
      return {true, true, 0, pickPdf};
    return {true, false, selected, pickPdf};
  }

  if (hasAmbient && uPick(kSobolDimLightPick0) * totalPower < ambientPower)
    return {true, true, 0, ambientPower / totalPower};

  const size_t selected = pickLightInstance(world, uPick(kSobolDimLightPick1));
  return {true,
      false,
      selected,
      instancePickProbability(world, selected, totalPower)};
}

VISRTX_DEVICE SurfaceLightSample sampleLights(ScreenSample &ss,
    const FrameGPUData &frameData,
    const vec3 &origin,
    const vec3 &normal,
    bool useQmc,
    uint32_t sampleIndex,
    uint32_t pixelSeed)
{
  const PickedCandidate pick =
      pickCandidate(ss, frameData, useQmc, sampleIndex, pixelSeed);
  if (!pick.valid)
    return {};

  if (pick.isAmbient) {
    // Cosine-weighted hemisphere sample; pdf cos(theta)/pi folded with the pick
    // probability so MIS weights see the full joint pdf. Surface NEE uses
    // FastOwen-scrambled Sobol dims 0–1 at the camera's ordinal, reseeded per
    // bounce/transparency layer and intentionally shared with HDRI cosine
    // sampling. The non-QMC fallback uses PCG.
    const auto &rp = frameData.renderer;
    const vec3 dir = useQmc
        ? sampleHemisphere(owenSobol(sampleIndex, kSobolDimHemiU, pixelSeed),
              owenSobol(sampleIndex, kSobolDimHemiV, pixelSeed),
              normal)
        : sampleHemisphere(ss.rs, normal);
    const float cosNs = fmaxf(0.f, dot(dir, normal));
    return {LightSample{rp.ambientColor * rp.ambientIntensity,
                dir,
                std::numeric_limits<float>::max(),
                pick.pickPdf * cosNs * kInvPi},
        false,
        false};
  }

  const auto &li = frameData.world.lightInstances[pick.instance];
  auto ls = sampleLight(ss,
      origin,
      li.lightIndex,
      li.xfm,
      li.surfaceInstanceIndex,
      useQmc,
      sampleIndex,
      pixelSeed);
  ls.pdf *= pick.pickPdf;
  const LightType type = frameData.registry.lights[li.lightIndex].type;
  // Ask the instance, not the type. An analytic area light only reaches the
  // proxy BLAS if World::buildLightProxies actually emitted one for it, and a
  // degenerate rect, a collapsed ring or an empty AABB is skipped. Weighting
  // NEE against a continuation that can never hit the light would drop that
  // energy outright, since nothing deposits it back.
  return {ls,
      type == LightType::HDRI,
      type == LightType::GEOMETRY,
      li.hasAreaProxy};
}

VISRTX_GLOBAL void __closesthit__shading()
{
  ray::populateHit();
}

VISRTX_GLOBAL void __anyhit__shading()
{
  ray::cullCutPlane();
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

// Analytic area-light proxy closest-hit (ADR 0009). Separate from
// __closesthit__shading because a proxy carries no Surface/Material/Geometry.
VISRTX_GLOBAL void __closesthit__lightProxy()
{
  ray::populateLightProxyHit();
}

VISRTX_GLOBAL void __closesthit__shadow() {}

VISRTX_GLOBAL void __anyhit__shadow()
{
  if (ray::isIntersectingSurfaces()) {
    ray::cullCutPlane();
    auto &shadow = ray::rayData<SurfaceShadow>();
    auto &attenuation = shadow.transmittance;
    // Only the picked primitive at this placement is not a blocker. A
    // triangle has one intersection; sphere/frustum samplers reject their
    // back side. Other primitives, even on the emitter, still occlude.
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

    // Fully opaque material: skip the init / opacity / transmission callable
    // dispatch chain and just block the ray.
    if (hit.material->isFullyOpaque) {
      attenuation = vec3(0.0f);
      optixTerminateRay();
      return;
    }

    MaterialShadingState shadingState;
    materialInitShading(&shadingState, frameData, *hit.material, hit);
    auto blocking = shadowBlocking(shadingState);

    attenuation *= (1.0f - blocking);

    if (glm::all(glm::lessThanEqual(attenuation, vec3(ATTENUATION_EPSILON))))
      optixTerminateRay();
    else
      optixIgnoreIntersection();
  } else {
    VolumeHit hit;
    ray::populateVolumeHit(hit);

    auto &attenuation = ray::rayData<vec3>();
    // Unbiased ratio-tracking transmittance over this volume segment.
    // Scalar σ_t (TF is monochrome) broadcast to vec3 in the callee.
    auto &ss = ray::screenSample();
    ratioTrackTransmittanceVolume(ss, hit, attenuation);

    if (glm::all(glm::lessThanEqual(attenuation,
            vec3(ss.preserveVolumeTransmittance ? 0.f : ATTENUATION_EPSILON))))
      optixTerminateRay();
    else
      optixIgnoreIntersection();
  }
}

VISRTX_GLOBAL void __miss__shadow() {}

VISRTX_GLOBAL void __raygen__()
{
  auto ss = createScreenSample(frameData);
  if (pixelOutOfFrame(ss.pixel, frameData.fb))
    return;

  const auto &rendererParams = frameData.renderer;
  const auto &qualityParams = rendererParams.params.quality;

  for (int i = 0; i < rendererParams.numIterations; ++i) {
    bool isVeryFirstRay = i == 0 && ss.frameData->fb.frameID == 0;
    // The frame counter already counts completed samples. Camera and all
    // surface Sobol draws below share this ordinal, including ordinal zero
    // whose pixel jitter (but not aperture) is overridden by the center ray.
    const uint32_t sampleIdx = sampleOrdinal(ss.frameData->fb.frameID, i);
    auto ray = makePrimaryRay(ss, sampleIdx, isVeryFirstRay);
    const vec3 cameraOrigin = ray.org;
    const vec3 cameraFogColor = fogColor(frameData, ss.pixel, ray.dir);
    // RGB appearance of the first accepted camera surface. Never fold this
    // into transport throughput: sampling, shadow work, RR and AOVs must still
    // run when the shaded RGB is completely replaced by fog.
    double appearanceWeight = 1.0;
    // Surface Sobol dimensions 0–11 use this default-zero-scramble pixel
    // key, reseeded per bounce/transparency layer below. Camera Halton uses
    // its own additive index hash; no joint independence guarantee is implied.
    const uint32_t pixelSeed = owenPixelSeed(ss.pixel.x, ss.pixel.y);

    // A Miss reports the camera's Far Limit, not where a cutting plane ends
    // the ray (ADR 0011).
    const float farLimit = ray.t.upper;
    applyCuttingPlane(rendererParams.cutPlane, ray);

    SampleDetails sample = {vec3(0.0f), 0.0f, vec3(0.0f), farLimit, vec3(0.0f)};

    auto sampleContribution = vec3(1.0f);

    // The environment is sampled by env-CDF NEE, cosine-hemisphere NEE, and a
    // BSDF ray that escapes to it. Balance-heuristic MIS combines all three:
    // `bsdfPdf` is the solid-angle pdf of the bounce that produced the current
    // ray; the miss weights the escape by bsdfPdf/(bsdfPdf + p_L + p_C). The
    // primary ray is a delta event (the directly visible backdrop), so it
    // starts at +inf => w_bsdf = 1. `lastScatterNs` is the shading normal of
    // the surface that spawned the continuation, so p_C can be evaluated at
    // the miss with the same function the NEE side uses.
    float bsdfPdf = INFINITY;
    vec3 lastScatterNs(0.0f);
    bool lastScatterWasSurface = false;
    // The vertex that spawned the current segment. Hit-side NEE densities are
    // measured from HERE, not from ray.org: a coverage pass-through moves
    // ray.org to the cutout while bsdfPdf still belongs to this vertex.
    vec3 lastScatterOrigin = ray.org;

    // Coverage pass-throughs are not light-transport events, so they track a
    // separate, generous budget instead of spending bounceDepth — a deep stack
    // of alpha cutouts must not starve the indirect-bounce budget.
    int bounceDepth = 0;
    int transparencyDepth = 0;
    bool ownsVolumeEmission = false;
    vec3 volumeReceiver(0.f);
    while (bounceDepth < qualityParams.maxRayDepth) {
      const bool isFirstBounce = bounceDepth == 0 && transparencyDepth == 0;
      // A coverage pass-through keeps the camera's direction, so the ray still
      // shows the viewer what lies along that direction and `visible` still
      // applies to it. Gate on bounceDepth alone, exactly as the hidden-HDRI
      // backdrop does at the miss -- spending isFirstBounce here revealed a
      // hidden light through any partially transparent surface.
      const bool isCameraRay = bounceDepth == 0;
      const uint32_t qmcSeed =
          owenBounceSeed(pixelSeed, bounceDepth, transparencyDepth);

      SurfaceHit surfaceHit = {};
      // Camera rays see proxies of lights whose `visible` is true; continuation
      // rays see ALL proxies, since hiding a light from the camera must not
      // remove it from reflections or GI.
      intersectSurface(ss,
          ray,
          RayType::PRIMARY,
          &surfaceHit,
          primaryRayOptiXFlags(rendererParams),
          isCameraRay ? primaryWithVisibleLightsMask()
                      : secondaryWithAllLightsMask());

      float volumeUpperBound = surfaceHit.foundHit ? surfaceHit.t : ray.t.upper;
      auto volumeRay = Ray{ray.org, ray.dir, {ray.t.lower, volumeUpperBound}};

      auto volumeSample = sampleDistanceAllVolumes(ss,
          volumeRay,
          RayType::PRIMARY,
          isFirstBounce,
          ownsVolumeEmission ? &volumeReceiver : nullptr);
      const bool canOwnVolume = frameData.world.numVolumeEmitters
          && bounceDepth + 1 < qualityParams.maxRayDepth;
      const int layers = qualityParams.maxTransparencyDepth - transparencyDepth;
      auto mediumT = [&](const Ray &r) {
        return volumeShadowTransmittance(ss, r, /*preserveTransmittance=*/true).x;
      };

      sample.color += narrowVolumeRadiance(
          glm::dvec3(sampleContribution) * volumeSample.emission * appearanceWeight);

      if (volumeSample.event != VolumeEvent::None) {
        accumulateValue(sample.opacity, 1.0f, sample.opacity);

        // A real event owns first-hit metadata even if it contributes no RGB.
        if (isFirstBounce) {
          setPixelIds(frameData.fb,
              ss.pixel,
              volumeSample.depth,
              volumeSample.objID,
              volumeSample.objID,
              volumeSample.instID);
          sample.depth = volumeSample.depth;
          sample.albedo = volumeSample.albedo;
          const vec3 volumeNormal = glm::length(volumeSample.normal) > 0.01f
              ? volumeSample.normal
              : -ray.dir;
          sample.normal = volumeNormal;
        }

        // Acceptance already accounts for opacity. TF color is the source at
        // this event, not a scattering albedo or a direct-light candidate.
        if (volumeSample.event == VolumeEvent::Appearance) {
          sample.color += applyFogVisibility(
              sampleContribution * volumeSample.albedo, appearanceWeight);
          break;
        }

        const vec3 scatterPos = ray.org + ray.dir * volumeSample.depth;

        {
          const auto [lightSample, source] = sampleMediumLight(ss, scatterPos);
          // Gate on a positive pdf, NOT a fixed epsilon: a dim light's pick
          // probability can make the joint pdf legitimately tiny, and dividing
          // by it stays unbiased. An epsilon floor would drop those samples and
          // render the dim light black — the very bright+dim case the power
          // pick targets.
          if (lightSample.pdf > 0.0f && lightSample.dist > 0.0f) {
            const vec3 toLight = normalize(lightSample.dir);
            const float phase =
                evaluatePhase(volumeSample.anisotropy, dot(ray.dir, toLight));
            const vec3 directLight = volumeSample.albedo * lightSample.radiance
                * phase / lightSample.pdf;
            const vec3 contribUpper = sampleContribution * directLight;
            const float maxContrib = glm::max(
                contribUpper.x, glm::max(contribUpper.y, contribUpper.z));
            // The uniform part of the medium pick makes a dim light more
            // frequent with a smaller weight. Keep that energy in a linear
            // framebuffer.
            if (maxContrib > 0.f) {
              // A collision is not a surface. Both traversables see the
              // physical segment; only the sampled geometry endpoint is
              // excluded, by identity in the surface any-hit program.
              const Ray shadowRay{scatterPos, toLight, {0.f, lightSample.dist}};
              const auto attenuation = surfaceShadowTransmittance(
                  ss, shadowRay, source, lightSample.emitterPrim)
                  * volumeShadowTransmittance(
                      ss, shadowRay, /*preserveTransmittance=*/true);
              sample.color += applyFogVisibility(
                  contribUpper * attenuation, appearanceWeight);
            }
          }
        }

        if (canOwnVolume) {
          const glm::dvec3 direct = sampleVolumeLighting(
              ss,
              scatterPos,
              scatterPos,
              true,
              layers,
              [&](const vec3 &wi) {
                return volumeSample.albedo
                    * evaluatePhase(
                        volumeSample.anisotropy, dot(ray.dir, wi));
              },
              mediumT);
          sample.color += narrowVolumeRadiance(
              glm::dvec3(sampleContribution) * direct * appearanceWeight);
        }
        sampleContribution *= volumeSample.albedo;
        if (shouldTerminatePath(ss,
                bounceDepth,
                sampleContribution,
                true,
                RUSSIAN_ROULETTE_START_DEPTH_VOLUME,
                /*maxSurvivalProb=*/0.5f))
          break;

        // Sample the same reciprocal HG lobe as NEE: phase/pdf = 1.
        const float u = pcg_uniform(&ss.rs);
        const vec3 scatterDir = samplePhase(
            volumeSample.anisotropy, ray.dir, vec2(u, pcg_uniform(&ss.rs)))
                                    .direction;
        // No originating surface to exclude. Even if the collision rounds
        // to a boundary, this is a new flight, not a retry of the previous
        // intersection: the volume walk clips empty intervals and this real
        // event spends a bounce. Offsetting would discard real optical depth
        // (or a surface) between the collision and the shifted origin.
        ray = Ray{scatterPos, scatterDir};
        lastScatterOrigin = ray.org;
        ownsVolumeEmission = canOwnVolume;
        volumeReceiver = scatterPos;
        // The volume NEE above already sampled the environment at this scatter
        // point, so the continuation ray must not re-deposit it on a miss
        // (bsdfPdf = 0 => w_bsdf = 0). Env MIS for volumes is left as-is.
        bsdfPdf = 0.0f;
        lastScatterWasSurface = false;
        ++bounceDepth;
        continue;
      }

      // An area light reached by a ray -- directly by the camera, or by a BSDF
      // continuation off a reflective surface. Handled before any material
      // work: a proxy has no Material to initialize shading from.
      if (surfaceHit.foundHit && surfaceHit.isLightProxy()) {
        if (isFirstBounce) {
          // Depth so compositing stays sane, but deliberately NOT the ID
          // channels: a light is not a scene object and must not be pickable as
          // one. setPixelIds is skipped entirely.
          sample.depth = surfaceHit.t;
          sample.normal = -ray.dir;
          sample.albedo = vec3(0.0f);
        }

        // MIS against NEE, mirroring the emissive-surface deposit above. A
        // camera ray is a delta event (bsdfPdf == +inf) and NEE cannot reach
        // it, so weight 1. A finite-pdf continuation CAN also be reached by
        // NEE, so weight the two against each other or the light is counted
        // twice.
        float wEmission = 1.0f;
        if (!isinf(bsdfPdf)) {
          const float pNee = lightProxyHitPdf(
              frameData, surfaceHit, lastScatterOrigin, lastScatterWasSurface);
          if (pNee > 0.0f)
            wEmission = bsdfPdf / (bsdfPdf + pNee);
        }

        // Measured from lastScatterOrigin, the SAME vertex the MIS pdf above
        // uses, not from ray.org: a coverage pass-through re-origins the ray at
        // the cutout without it being a scattering event, which would otherwise
        // have the weight and the radiance it scales disagree about which point
        // is being shaded.
        const vec3 radiance =
            lightProxyRadiance(frameData, surfaceHit, lastScatterOrigin);
        // Coverage pass-through is still camera visibility. Once a
        // surface scatters, the proxy is indirect radiance owned by
        // the first visible surface (if any), not another fog event.
        const vec3 visibleRadiance = isCameraRay ? fogSurface(frameData,
                                                       surfaceHit.hitpoint,
                                                       cameraOrigin,
                                                       radiance,
                                                       cameraFogColor)
                                                 : radiance;
        sample.color += applyFogVisibility(
            wEmission * sampleContribution * visibleRadiance, appearanceWeight);
        // A visible light COVERS the pixel. Without this the alpha channel
        // reports the pixel as empty while carrying the light's radiance, and
        // the background gets composited in behind it -- a visibly wrong,
        // washed-out light against any non-black background. Matches the
        // emissive-surface and environment-miss deposits.
        accumulateValue(sample.opacity, 1.0f, sample.opacity);
        // A light is opaque for deposit purposes: terminate rather than
        // continuing through it, matching the emissive-hit control flow.
        break;
      }

      if (surfaceHit.foundHit) {
        MaterialShadingState shadingState;
        materialInitShading(
            &shadingState, frameData, *surfaceHit.material, surfaceHit);

        const vec3 materialEmission =
            materialEvaluateEmission(shadingState, -ray.dir);
        const vec3 materialTint = materialEvaluateTint(shadingState);
        const float opacity = materialEvaluateOpacity(shadingState);

        double surfaceAppearanceWeight = appearanceWeight;
        if (isCameraRay) {
          const auto appearance =
              fogAppearance(frameData, surfaceHit.hitpoint, cameraOrigin);
          surfaceAppearanceWeight = appearance.visibility;
          // Like local emission/NEE, the additive term uses analytic opacity.
          // A coverage rejection below leaves the camera appearance weight
          // unchanged, so the next directly visible layer uses its own depth.
          sample.color += sampleContribution * opacity
              * fogInscatter(appearance, cameraFogColor);
        }

        if (isFirstBounce) {
          setPixelIds(frameData.fb,
              ss.pixel,
              surfaceHit.t,
              surfaceHit.primID,
              surfaceHit.objID,
              surfaceHit.instID);
          sample.depth = surfaceHit.t;
          sample.normal = materialEvaluateNormal(shadingState);
          sample.albedo = materialTint;
        }

        // Emission, direct lighting are scaled by opacity analytically rather
        // than gated stochastically below. A Geometry Light reached by a
        // finite- pdf bounce is also sampled by NEE, so MIS-weight the deposit
        // against that; a delta/primary bounce (bsdfPdf == +inf) keeps weight 1
        // since NEE cannot reach it, as do non-sampled emissive surfaces (pNee
        // == 0).
        float wEmission = 1.0f;
        if (!isinf(bsdfPdf)) {
          const float pNee = geometryLightHitPdf(
              frameData, surfaceHit, lastScatterOrigin, lastScatterWasSurface);
          if (pNee > 0.0f)
            wEmission = bsdfPdf / (bsdfPdf + pNee);
        }
        sample.color += applyFogVisibility(
            wEmission * sampleContribution * opacity * materialEmission,
            surfaceAppearanceWeight);
        // Sample around the shading normal so the cosine-weighted hemisphere's
        // pdf matches the BRDF's NdotL (which uses Ns). Sampling around Ng
        // would bias the Lambertian estimator by cos_Ns/cos_Ng on smooth or
        // bump-mapped surfaces.
        const vec3 shadowOrigin =
            shadingHitpoint(surfaceHit) + surfaceHit.Ng * surfaceHit.epsilon;
        const auto receiver = frameData.world.numVolumeEmitters
            ? volumeLightReceiver(shadingState, *surfaceHit.material)
            : VolumeLightReceiver::None;
        const bool coverContinuation = canOwnVolume
            && receiver == VolumeLightReceiver::MatchedContinuation;
        // Matte's NEE is direct lighting even at terminal depth. No matte
        // continuation can supply a containing box or claim traversal emission.
        if (coverContinuation || receiver == VolumeLightReceiver::EvalOnly) {
          const glm::dvec3 direct = sampleVolumeLighting(
              ss,
              surfaceHit.hitpoint,
              surfaceHit.hitpoint + surfaceHit.Ng * surfaceHit.epsilon,
              coverContinuation,
              layers,
              [&](const vec3 &wi) {
                return materialEvalBsdf(shadingState, -ray.dir, wi);
              },
              mediumT);
          sample.color += narrowVolumeRadiance(glm::dvec3(sampleContribution)
              * double(opacity) * direct * surfaceAppearanceWeight);
        }
        const SurfaceLightSample lightPick = sampleLights(ss,
            frameData,
            shadowOrigin,
            surfaceHit.Ns,
            true,
            sampleIdx,
            qmcSeed);
        LightSample lightSample = lightPick.ls;
        if (lightPick.isEnv) {
          if (!(dot(lightSample.dir, surfaceHit.Ns) > 0.0f))
            lightSample.dir =
                reflectAcrossNormal(lightSample.dir, surfaceHit.Ns);
          getEnvironmentLight(frameData, lightSample.dir, lightSample.radiance);
        }
        // Positive-pdf gate (not an epsilon): a dim light's tiny pick
        // probability keeps NEE unbiased; an epsilon floor would drop it and
        // render it black in bright+dim scenes.
        if (lightSample.pdf > 0.0f && lightSample.dist > 0.0f) {
          // Gate on the shading normal so the terminator follows the smooth
          // surface; gating on Ng would carve the per-triangle facet shape
          // into the lit/unlit boundary at grazing light angles.
          const float lightDotNs = dot(lightSample.dir, surfaceHit.Ns);
          if (lightDotNs > 0.0f) {
            // The material returns f*cos; this integrator owns the light, its
            // pdf and the MIS weight.
            const vec3 fCos =
                materialEvalBsdf(shadingState, -ray.dir, lightSample.dir);
            const float envPdfHemi = lightPick.isEnv
                ? envHemiPdf(frameData, lightSample.dir, surfaceHit.Ns)
                : 0.0f;
            const float lightPdf =
                lightPick.isEnv ? envPdfHemi : lightSample.pdf;
            if (lightPdf > 0.0f) {
              const vec3 directLight = fCos * lightSample.radiance / lightPdf;
              // Env MIS: cosine-hemisphere NEE always runs when an HDRI exists.
              // CDF NEE still runs only on an HDRI pick. p_C = cosθ/π.
              // p_L = envHemiPdf (folded CDF).
              float wNee = 1.0f;
              if (lightPick.isEnv) {
                const float pBsdf =
                    materialEvalPdf(shadingState, -ray.dir, lightSample.dir);
                const float pLight = envPdfHemi;
                const float pCosine = lightDotNs * kInvPi;
                const float pSum = pLight + pBsdf + pCosine;
                wNee = pSum > 0.0f ? pLight / pSum : 0.0f;
              } else if (lightPick.isGeometry || lightPick.isHittableArea) {
                // lightSample.pdf is the exact NEE density (solid-angle × pick
                // probability); the BSDF continuation can also hit this light,
                // so weight against it. Mirrors geometryLightHitPdf /
                // lightProxyHitPdf on the deposit -- the SAME density, which is
                // what makes the two weights sum to 1.
                const float pBsdf =
                    materialEvalPdf(shadingState, -ray.dir, lightSample.dir);
                wNee = lightSample.pdf / (lightSample.pdf + pBsdf);
              }
              const vec3 contribUpper =
                  wNee * sampleContribution * opacity * directLight;
              const float maxContrib = glm::max(
                  contribUpper.x, glm::max(contribUpper.y, contribUpper.z));
              if (maxContrib >= SHADOW_SKIP_EPSILON) {
                // A Geometry Light's sampled point lies on real, opaque
                // geometry, so stop the shadow ray just short of it or it
                // self-occludes on the emissive surface itself (~15% energy
                // loss). Analytic lights have no geometry there and keep the
                // exact distance.
                const float shadowDist = lightPick.isGeometry
                    ? lightSample.dist * (1.0f - GEOMETRY_LIGHT_SHADOW_EPSILON)
                    : lightSample.dist;
                const Ray shadowRay = {
                    shadowOrigin,
                    lightSample.dir,
                    {surfaceHit.epsilon, shadowDist},
                };
                ss.shadowContribWeight = glm::min(1.0f, maxContrib * 2.0f);
                const auto attenuation =
                    surfaceShadowTransmittance(ss, shadowRay)
                    * volumeShadowTransmittance(ss, shadowRay);
                ss.shadowContribWeight = 1.0f;
                sample.color += applyFogVisibility(
                    contribUpper * attenuation, surfaceAppearanceWeight);
              }
            }
          }
        }

        // Cosine-hemisphere env NEE: always, when the world has an HDRI — not
        // only when Light Pick selected it. Matte has no continuation, so
        // gating this on isEnv left most mixed-light pixels with zero env
        // samples. p_C has no pick factor (the strategy always runs). p_L still
        // carries each instance's pick probability because CDF NEE is
        // pick-gated.
        if (frameData.world.numHdriLightInstances > 0) {
          const vec3 dirC =
              sampleHemisphere(owenSobol(sampleIdx, kSobolDimHemiU, qmcSeed),
                  owenSobol(sampleIdx, kSobolDimHemiV, qmcSeed),
                  surfaceHit.Ns);
          const float cosC = fmaxf(0.0f, dot(dirC, surfaceHit.Ns));
          vec3 envRadiance;
          if (cosC > 0.0f
              && getEnvironmentLight(frameData, dirC, envRadiance)) {
            const vec3 fCos = materialEvalBsdf(shadingState, -ray.dir, dirC);
            const float pCosine = cosC * kInvPi;
            const float pLight = envHemiPdf(frameData, dirC, surfaceHit.Ns);
            const float pBsdf = materialEvalPdf(shadingState, -ray.dir, dirC);
            const float pSum = pCosine + pLight + pBsdf;
            if (pCosine > 0.0f && pSum > 0.0f) {
              const float wC = pCosine / pSum;
              const vec3 contribUpper = wC * sampleContribution * opacity * fCos
                  * envRadiance / pCosine;
              const float maxContrib = glm::max(
                  contribUpper.x, glm::max(contribUpper.y, contribUpper.z));
              if (maxContrib >= SHADOW_SKIP_EPSILON) {
                const Ray shadowRay = {
                    shadowOrigin,
                    dirC,
                    {surfaceHit.epsilon, std::numeric_limits<float>::max()},
                };
                ss.shadowContribWeight = glm::min(1.0f, maxContrib * 2.0f);
                const auto attenuation =
                    surfaceShadowTransmittance(ss, shadowRay)
                    * volumeShadowTransmittance(ss, shadowRay);
                ss.shadowContribWeight = 1.0f;
                sample.color += applyFogVisibility(
                    contribUpper * attenuation, surfaceAppearanceWeight);
              }
            }
          }
        }

        // Resolve geometric alpha stochastically for the continuation. Not a
        // scattering event: bsdfPdf and lastScatterOrigin stay with the vertex
        // that produced this direction.
        if (pcg_uniform(&ss.rs) > opacity) {
          if (++transparencyDepth > qualityParams.maxTransparencyDepth)
            break;
          ray = Ray{surfaceHit.hitpoint - surfaceHit.Ng * surfaceHit.epsilon,
              ray.dir};
          continue;
        }

        // All radiance returned by reflection/refraction belongs to this
        // accepted surface. Subsequent transport must not apply another fog
        // operation, even if it crosses more coverage layers.
        appearanceWeight = surfaceAppearanceWeight;
        NextRayQmc nextQmc{};
        nextQmc.n = 4;
        for (int d = 0; d < 4; ++d)
          nextQmc.u[d] =
              owenSobol(sampleIdx, kSobolDimNextRay0 + uint32_t(d), qmcSeed);
        auto nextRay = materialNextRay(shadingState, ray, ss.rs, &nextQmc);
        ownsVolumeEmission = coverContinuation && nextRay.pdf > 0.f
            && isfinite(nextRay.pdf) && !continuesThroughSurface(nextRay);
        volumeReceiver = surfaceHit.hitpoint;
        sampleContribution *= nextRay.contributionWeight;

        // Carry the bounce's solid-angle pdf for the env-MIS weight at a miss.
        // Reflection/diffuse lobes report a finite pdf (MIS-combined with NEE);
        // a transmission lobe reports +inf (NEE can't reach the env behind the
        // surface, so the escape owns it => w_bsdf = 1).
        bsdfPdf = nextRay.pdf;

        if (!continuesThroughSurface(nextRay))
          accumulateValue(sample.opacity, 1.0f, sample.opacity);

        if (shouldTerminatePath(ss, bounceDepth, sampleContribution, true))
          break;

        lastScatterNs = surfaceHit.Ns;
        lastScatterWasSurface = true;

        const float side = continuesThroughSurface(nextRay) ? -1.0f : 1.0f;
        ray =
            Ray{surfaceHit.hitpoint + surfaceHit.Ng * surfaceHit.epsilon * side,
                normalize(vec3(nextRay.direction))};
        lastScatterOrigin = ray.org;
      }

      if (!surfaceHit.foundHit) {
        // Only never-scattered rays see the visible-only backdrop. Coverage
        // pass-throughs do not increment bounceDepth; reflection/transmission
        // do, and must retain illumination from hidden HDRIs.
        if (vec3 hdri;
            getEnvironmentLight(frameData, ray.dir, hdri, bounceDepth == 0)) {
          const float pLight = lastScatterWasSurface
              ? envHemiPdf(frameData, ray.dir, lastScatterNs)
              : 0.0f;
          const float pCosine = (lastScatterWasSurface && !isinf(bsdfPdf))
              ? fmaxf(0.0f, dot(ray.dir, lastScatterNs)) * kInvPi
              : 0.0f;
          const float wBsdf = isinf(bsdfPdf) ? 1.0f
              : bsdfPdf > 0.0f ? bsdfPdf / (bsdfPdf + pLight + pCosine)
                               : 0.0f;
          sample.color += applyFogVisibility(
              wBsdf * sampleContribution * hdri, appearanceWeight);
          accumulateValue(sample.opacity, 1.f, sample.opacity);
        }

        if (isFirstBounce)
          setPixelIds(frameData.fb, ss.pixel, farLimit, ~0u, ~0u, ~0u);

        break;
      }

      // Volume scatters and coverage pass-throughs continue above; only a
      // surface bounce reaches here.
      ++bounceDepth;
    }

    accumPixelSample(frameData, ss.pixel, sample);
  }
}

} // namespace visrtx
