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

// Shared helpers + Woodcock-body templates for the per-sampler callables.
// Templates are parameterised on the sampler state type only; they call the
// shared sampleValue / sampleNormal overloads, resolved by ADL on the concrete
// state type, so codegen stays monomorphic per variant.

#include "gpu/gpu_decl.h"
#include "gpu/gpu_math.h"
#include "gpu/gpu_objects.h"
#include "gpu/gpu_util.h"
#include "gpu/gridTraversal.h"
#include "gpu/nvdbTraversal.h"
#include "gpu/sbt.h"
#include "gpu/shadingState.h"

// PCG RNG, see gpu/pcg.h

#include <limits>
#include <type_traits>

namespace visrtx {

VISRTX_DEVICE const SpatialFieldGPUData &getSpatialFieldData(
    const FrameGPUData &frameData, DeviceObjectIndex idx)
{
  return frameData.registry.fields[idx];
}

// Suppresses default ctor for `State` — some sampler states embed members
// with deleted default ctors (nanovdb::ReadAccessor, SampleFromVoxels —
// they hold references). Variant init writes into the raw storage via
// assignment (trivially-copyable members) or placement-new (inner union).
template <typename State>
union SamplerStateBox
{
  // Empty dtor skips State's destruction — fine while sampler states hold
  // only POD / non-owning refs. static_assert breaks the build if anyone
  // adds a non-trivial destructor.
  static_assert(std::is_trivially_destructible_v<State>,
      "SamplerStateBox skips destruction; State must be trivially "
      "destructible.");

  State state;
  VISRTX_DEVICE SamplerStateBox() {}
  VISRTX_DEVICE ~SamplerStateBox() {}
};

namespace detail {

VISRTX_DEVICE vec4 classifySample(const VolumeGPUData &v, float s)
{
  vec4 retval(0.f);
  switch (v.type) {
  case VolumeType::TF1D: {
    if (v.data.tf1d.tfTex) {
      float coord = position(s, v.data.tf1d.valueRange);
      retval = make_vec4(tex1D<::float4>(v.data.tf1d.tfTex, coord));
    } else
      retval = vec4(v.data.tf1d.uniformColor, v.data.tf1d.uniformOpacity);
    break;
  }
  default:
    break;
  }
  return retval;
}

VISRTX_DEVICE float opacityToExtinction(
    float opacity, float oneOverUnitDistance)
{
  // Keep saturated extinction finite. Bounds and samples use the same
  // conversion so the cell majorant remains conservative.
  constexpr float OPACITY_CEILING = 1.f - 0x1p-24f;
  const float clampedOpacity = glm::clamp(opacity, 0.f, OPACITY_CEILING);
  if (!(clampedOpacity > 0.f) || !(oneOverUnitDistance > 0.f))
    return 0.f;
  return -log1pf(-clampedOpacity) * oneOverUnitDistance;
}

// Shadow ratio-track RR. Returns true on kill. Survive with
// p = maxAttn / threshold, rescale by 1/p — unbiased.
//
// `ss.shadowContribWeight ∈ (0, 1]` (raygen-set, = maxContrib / RR_BASE)
// raises the threshold for dim rays so RR engages sooner. Per-ray variance
// climbs; per-ray expected work drops faster.
//
// Amplification 1/pSurvive = rrThreshold/maxAttn. RR_MAX_THRESHOLD caps the
// numerator; maxAttn floats with transmittance and can land near
// TRANSMITTANCE_EPSILON → worst-case amplification ~6.7e7 with these
// constants. Unbiased in expectation; downstream firefly filter handles
// the tail.
VISRTX_DEVICE bool applyShadowRussianRoulette(
    vec3 &attenuation, ScreenSample &ss)
{
  constexpr float RR_BASE = 0.5f;
  // Numerator cap. Does NOT bound amplification — see header comment.
  constexpr float RR_MAX_THRESHOLD = 8.0f;
  constexpr float MIN_CONTRIB_WEIGHT = 1.0e-3f;
  constexpr float TRANSMITTANCE_EPSILON =
      std::numeric_limits<float>::epsilon();

  const float w = glm::max(ss.shadowContribWeight, MIN_CONTRIB_WEIGHT);
  const float rrThreshold = glm::min(RR_BASE / w, RR_MAX_THRESHOLD);

  const float maxAttn =
      glm::max(attenuation.x, glm::max(attenuation.y, attenuation.z));
  // An arbitrarily bright volume source may survive even a very small T.
  // Its connection carries the ratio product itself, without a dim cutoff.
  if (ss.preserveVolumeTransmittance)
    return !(maxAttn > 0.f);
  if (maxAttn <= TRANSMITTANCE_EPSILON) {
    attenuation = vec3(0.0f);
    return true;
  }
  if (maxAttn >= rrThreshold)
    return false;

  const float pSurvive = maxAttn / rrThreshold;
  if (pcg_uniform(&ss.rs) >= pSurvive) {
    attenuation = vec3(0.0f);
    return true;
  }
  attenuation *= (1.0f / pSurvive);
  return false;
}

template <typename State, typename Field>
VISRTX_DEVICE vec3 computeWorldNormal(const State &samplerState,
    const Field &field,
    const vec3 &localPos,
    const mat3x4 &worldToObject)
{
  const vec3 localGradient = sampleNormal(samplerState, field, localPos);
  constexpr float MIN_GRADIENT_LENGTH_SQ = 1e-12f;
  if (glm::dot(localGradient, localGradient) <= MIN_GRADIENT_LENGTH_SQ)
    return vec3(0.f);
  const mat3 normalXfm = glm::transpose(mat3(worldToObject));
  const vec3 worldNormal = normalXfm * (-localGradient);
  const float worldNormalLength = glm::length(worldNormal);
  constexpr float MIN_WORLD_NORMAL_LENGTH = 1e-6f;
  if (worldNormalLength <= MIN_WORLD_NORMAL_LENGTH)
    return vec3(0.f);
  return worldNormal * (1.f / worldNormalLength);
}

// ---------------------------------------------------------------------------
// Woodcock-loop body templates. Each sampler family's per-variant callable
// passes an already-inited state; the body calls the shared sampleValue /
// sampleNormal overloads for that state type, so each variant's hot path is
// monomorphic.

// Material classification and bounds are independent of field representation.
struct Tf1DMedium
{
  static constexpr VolumeEvent event = VolumeEvent::Appearance;
  struct Sample
  {
    vec3 albedo;
    float extinction;
    float opacity;
  };
  const VolumeGPUData &volume;
  const SpatialFieldGPUData &field;
  VISRTX_DEVICE GridTraversal segments(const Ray &ray) const
  {
    return GridTraversal(ray, field.grid.dims, field.grid.objectBounds);
  }
  VISRTX_DEVICE vec2 extinctionBounds(size_t cell) const
  {
    const float2 bounds = __ldg(&volume.data.tf1d.opacityBounds[cell]);
    return vec2(
        opacityToExtinction(bounds.x, volume.data.tf1d.oneOverUnitDistance),
        opacityToExtinction(bounds.y, volume.data.tf1d.oneOverUnitDistance));
  }
  VISRTX_DEVICE bool emptyCell(size_t cell) const
  {
    return __ldg(&volume.data.tf1d.opacityBounds[cell]).y <= 0.f;
  }
  VISRTX_DEVICE bool classify(const vec3 &, float scalar, Sample &out) const
  {
    const vec4 co = classifySample(volume, scalar);
    out = {vec3(co),
        opacityToExtinction(co.w, volume.data.tf1d.oneOverUnitDistance),
        co.w};
    return true;
  }
  VISRTX_DEVICE float stepOpacity(const Sample &sample, float dt) const
  {
    const float exponent = dt * volume.data.tf1d.oneOverUnitDistance;
    return 1.f - glm::pow(1.f - sample.opacity, exponent);
  }
  VISRTX_DEVICE float marchOpticalDepth(const Sample &s, float dt) const
  {
    // Marching preserves infinite optical depth at unit opacity.
    const float exponent = dt * volume.data.tf1d.oneOverUnitDistance;
    return exponent > 0.f ? -log1pf(-s.opacity) * exponent : 0.f;
  }
};

struct PrincipledMedium
{
  static constexpr VolumeEvent event = VolumeEvent::Scatter;
  struct Sample
  {
    vec3 albedo;
    float extinction;
  };
  const VolumeGPUData &volume;
  const SpatialFieldGPUData &field;

  VISRTX_DEVICE GridTraversal segments(const Ray &ray) const
  {
    const ivec3 dims = volume.data.principled.globalDensityMax >= 0.f
        ? ivec3(1)
        : field.grid.dims;
    return GridTraversal(ray, dims, field.grid.objectBounds);
  }
  VISRTX_DEVICE vec2 extinctionBounds(size_t cell) const
  {
    const auto &p = volume.data.principled;
    const float hi = p.globalDensityMax >= 0.f
        ? p.globalDensityMax
        : fmaxf(0.f, field.grid.valueRanges[cell].upper);
    // A finite voxel range need not include vacuum from a nonfinite probe.
    return vec2(0.f, hi * p.density);
  }
  VISRTX_DEVICE bool emptyCell(size_t cell) const
  {
    return extinctionBounds(cell).y == 0.f;
  }
  VISRTX_DEVICE bool classify(const vec3 &,
      float density,
      Sample &out,
      float *anisotropy = nullptr) const
  {
    // Nonpositive and nonfinite native samples are vacuum, not a failed
    // coefficient evaluation (which terminates the segment).
    if (!isfinite(density) || density <= 0.f)
      density = 0.f;
    const auto &p = volume.data.principled;
    out = {p.scattering, density * p.density};
    if (anisotropy)
      *anisotropy = p.anisotropy;
    return true;
  }
  VISRTX_DEVICE float stepOpacity(const Sample &s, float dt) const
  {
    return -expm1f(-marchOpticalDepth(s, dt));
  }
  VISRTX_DEVICE float marchOpticalDepth(const Sample &s, float dt) const
  {
    return s.extinction * dt;
  }
};

// Select at sampler-callable instantiation, not inside the tracking loop.
template <typename State>
inline constexpr bool regularNvdbSampler = false;
template <typename T>
inline constexpr bool regularNvdbSampler<NvdbRegularSamplerState<T>> = true;

template <typename Base, bool Fast = false>
struct NvdbMedium : Base
{
  bool allowLocal{true};
  VISRTX_DEVICE auto segments(const Ray &ray) const
  {
    const auto &g = this->field.grid;
    if constexpr (Fast)
      return GridTraversal(ray, g.dims, g.objectBounds, true);
    else
      return NvdbTraversal(
          ray, g, allowLocal && g.nvdbUnionCell && nvdbRayFitsApron(ray, g));
  }

  VISRTX_DEVICE void rebase(Ray &ray)
  {
    if constexpr (Fast)
      ray.org += ray.dir * ray.t.lower;
    else {
      // Do not let a lossy float rebase evade the original ray's guard.
      allowLocal = this->field.grid.nvdbUnionCell
          && nvdbRayFitsApron(ray, this->field.grid);
      ray.org = vec3(NvdbTraversal::entryPoint(ray));
    }
  }
};

// An MDL medium may sample the same field but own a different traversal.
template <typename Medium>
inline constexpr bool usesNvdbTraversal = false;
template <typename Base, bool Fast>
inline constexpr bool usesNvdbTraversal<NvdbMedium<Base, Fast>> = true;

struct VolumeCollisionPoint
{
  vec3 position; // local field coordinates, before absolute depth rounding
  float scalar;
};

VISRTX_DEVICE float sampleOpticalFlight(PCGState &rng)
{
  // U <= 1 - 2^-24. Fast-math logf can undershoot the mathematical
  // minimum near one; at the supported maximum rate that flushes the
  // scaled step to zero before it even reaches the accumulator.
  return fmaxf(0x1p-24f, -logf(fmaxf(1e-10f, pcg_uniform(&rng))));
}

// A positive flight can be smaller than half an ulp at the current cell
// offset. Promote the walk on the first such step, keeping that very draw.
// FP64 directed addition guarantees progress even on exceptionally long
// walks, without charging ordinary rays FP64 arithmetic per candidate.
struct ResidualFlight
{
  enum Step
  {
    Candidate,
    Exit,
    Invalid
  };
  float t{0.f};
  double wideT{0.};
  bool wide{false};

  VISRTX_DEVICE Step advance(float cutoff, float invRate, PCGState &rng)
  {
    const float flight = sampleOpticalFlight(rng) * invRate;
    if (!wide) {
      const float next = t + flight;
      if (next > t) {
        t = next;
        return t < cutoff ? Candidate : Exit;
      }
      wide = true;
      wideT = t;
    }
    if (!(flight > 0.f))
      return Invalid;
    wideT = __dadd_ru(wideT, double(flight));
    t = float(wideT); // The field samples FP32 positions.
    return wideT < cutoff ? Candidate : Exit;
  }
};

// Distance sampling via decomposition tracking (Kutz/Thiery/Novák/Iwasaki
// 2017): inside each macrocell, split σ_t = σ_c + σ_r where σ_c = per-cell min
// extinction (constant lower bound) and σ_r ∈ [0, σ_maj - σ_c]. Race a
// closed-form Exp(σ_c) free-flight against a Woodcock walk on the residual.
// Whichever fires first is the next event; both branches use the local σ_t at
// the event point for albedo/extinction. Degenerates to pure delta tracking
// when σ_c = 0 (sharp TF) and to closed-form analytic flight when σ_r = 0.
template <bool SkipMissingFieldSamples = true,
    typename State,
    typename Field,
    typename Medium>
VISRTX_DEVICE float woodcockSampleDistance(ScreenSample &ss,
    const VolumeHit &hit,
    State &samplerState,
    const Field &field,
    vec3 &albedo,
    bool &didScatter,
    vec3 *normal,
    Medium &medium,
    float *flightLength = nullptr,
    VolumeCollisionPoint *accepted = nullptr)
{
  albedo = vec3(0.f);
  didScatter = false;
  if (normal)
    *normal = vec3(0.f);

  float scatterT = hit.localRay.t.upper;
  // A miss scores the whole interval. For a collision, keep the cell-local
  // flight before adding it to a potentially much larger absolute depth.
  if (flightLength)
    *flightLength = fmaxf(0.f, scatterT - hit.localRay.t.lower);
  auto stopSegment = [&]() {
    if (flightLength)
      *flightLength = 0.f;
    return scatterT;
  };
  vec3 scatterPos(0.f);
  const Ray objRay = hit.localRay;
  if (!(objRay.t.lower < objRay.t.upper))
    return scatterT;

  auto trav = medium.segments(objRay);
  while (trav.valid()) {
    const vec2 bounds = medium.extinctionBounds(trav.cellIndex);
    const float σ_min = bounds.x;
    const float σ_maj = bounds.y;
    const float σ_residual = fmaxf(0.f, σ_maj - σ_min);

    if (σ_maj <= 0.f) {
      trav.next();
      continue;
    }

    // Closed-form control free-flight starting at trav.tEntry.
    const float cellLength = trav.tExit - trav.tEntry;
    const vec3 entry = objRay.org + objRay.dir * trav.tEntry;
    const float t_control = σ_min > 0.f
        ? sampleOpticalFlight(ss.rs) / σ_min
        : std::numeric_limits<float>::infinity();
    const float residualCutoff = fminf(t_control, cellLength);

    if (σ_residual > 0.f && residualCutoff > 0.f) {
      // Hoist the reciprocal out of the inner candidate loop — divisions
      // by σ_residual are otherwise on the critical path for every
      // candidate's t-advance and acceptance test.
      const float invSigmaResidual = 1.0f / σ_residual;
      ResidualFlight walk;
      while (true) {
        const auto step = walk.advance(residualCutoff, invSigmaResidual, ss.rs);
        if (step == ResidualFlight::Invalid)
          return stopSegment();
        if (step == ResidualFlight::Exit)
          break;

        const float t = walk.t;
        const vec3 p = entry + objRay.dir * t;
        const float s = sampleValue(samplerState, field, p);
        if (SkipMissingFieldSamples && glm::isnan(s))
          continue;

        typename Medium::Sample co;
        if (!medium.classify(p, s, co))
          return stopSegment();
        const float σ_t_p = co.extinction;
        // σ_t_p ≥ σ_min by construction; residual at p is σ_t_p - σ_min.
        const float σ_r_p = fmaxf(0.f, σ_t_p - σ_min);
        if (σ_r_p * invSigmaResidual > pcg_uniform(&ss.rs)) {
          albedo = co.albedo;
          didScatter = true;
          if (accepted)
            *accepted = {p, s};
          scatterPos = p;
          scatterT = trav.tEntry + t;
          if (flightLength)
            *flightLength = (trav.tEntry - objRay.t.lower) + t;
          break;
        }
      }
    }

    // If the residual walk didn't fire, accept the control flight if it
    // landed inside the cell. Every control event is real (σ_min is a lower
    // bound on σ_t).
    if (!didScatter && t_control < cellLength) {
      const vec3 p = entry + objRay.dir * t_control;
      const float s = sampleValue(samplerState, field, p);
      if (!SkipMissingFieldSamples || !glm::isnan(s)) {
        typename Medium::Sample co;
        if (!medium.classify(p, s, co))
          return stopSegment();
        albedo = co.albedo;
        didScatter = true;
        if (accepted)
          *accepted = {p, s};
        scatterPos = p;
        scatterT = trav.tEntry + t_control;
        if (flightLength)
          *flightLength = (trav.tEntry - objRay.t.lower) + t_control;
      }
    }

    if (didScatter)
      break;
    trav.next();
  }

  if (normal && didScatter) {
    *normal = computeWorldNormal(
        samplerState, field, scatterPos, hit.instance->worldToObject);
  }

  return scatterT;
}

// Residual ratio tracking (Novák et al. 2014) over one volume segment.
// Splits σ_t = σ_c + σ_r per cell where σ_c is the per-cell min extinction
// (constant lower bound). The control factor exp(-σ_c · L) is evaluated in
// closed form per cell; the residual factor is ratio-tracked at majorant
// σ_r_maj = σ_maj - σ_c, accumulating attenuation *= (1 - σ_r / σ_r_maj) per
// candidate. Tighter than plain ratio tracking when σ_c > 0; degenerates to
// plain ratio tracking when σ_c = 0.
template <bool SkipMissingFieldSamples = true,
    typename State,
    typename Field,
    typename Medium>
VISRTX_DEVICE void woodcockRatioTrackTransmittance(ScreenSample &ss,
    const VolumeHit &hit,
    State &samplerState,
    const Field &field,
    vec3 &attenuation,
    Medium &medium)
{
  const Ray objRay = hit.localRay;
  if (!(objRay.t.lower < objRay.t.upper))
    return;

  auto trav = medium.segments(objRay);
  while (trav.valid()) {
    const vec2 bounds = medium.extinctionBounds(trav.cellIndex);
    const float σ_min = bounds.x;
    const float σ_maj = bounds.y;
    const float σ_residual = fmaxf(0.f, σ_maj - σ_min);

    if (σ_maj <= 0.f) {
      trav.next();
      continue;
    }

    // Closed-form control factor exp(-σ_min · cell-length) folded into
    // attenuation. No ratio walk needed for this component.
    const float cellLength = fmaxf(0.f, trav.tExit - trav.tEntry);
    if (σ_min > 0.f) {
      attenuation *= __expf(-σ_min * cellLength);
      if (applyShadowRussianRoulette(attenuation, ss))
        return;
    }

    // Ratio-track the residual. Note σ_residual can be zero (uniform cell),
    // in which case the control factor is the complete answer.
    if (σ_residual > 0.f) {
      // Hoist the reciprocal — same rationale as sampleDistance.
      const float invSigmaResidual = 1.0f / σ_residual;
      const vec3 entry = objRay.org + objRay.dir * trav.tEntry;
      ResidualFlight walk;
      while (true) {
        const auto step = walk.advance(cellLength, invSigmaResidual, ss.rs);
        if (step == ResidualFlight::Invalid)
          return;
        if (step == ResidualFlight::Exit)
          break;

        const vec3 p = entry + objRay.dir * walk.t;
        const float s = sampleValue(samplerState, field, p);
        if (SkipMissingFieldSamples && glm::isnan(s))
          continue;

        typename Medium::Sample co;
        if (!medium.classify(p, s, co))
          return;
        const float σ_t_p = co.extinction;
        const float σ_r_p = fmaxf(0.f, σ_t_p - σ_min);
        const float ratio = glm::clamp(σ_r_p * invSigmaResidual, 0.f, 1.f);
        attenuation *= (1.0f - ratio);

        if (applyShadowRussianRoulette(attenuation, ss))
          return;
      }
    }
    trav.next();
  }
}

// One interval-local position proposal. The uniform candidate also covers
// skipped cells and sub-bin structure that the jittered lattice never saw.
struct ScatterPositionGuide
{
  float uniformT, uniformTau{0.f}, uniformGuideSigma{0.f};
  float guideTau{0.f}, mass{0.f};
  struct Bin
  {
    float lo, hi, sigma, alpha, tauBefore;
  } selected{};

  VISRTX_DEVICE void observe(
      PCGState &rng, float lo, float hi, float sigma, bool guideOpen)
  {
    if (!(hi > lo && sigma > 0.f && isfinite(sigma)))
      return;
    const float h = hi - lo;
    uniformTau += sigma * fminf(h, fmaxf(0.f, uniformT - lo));
    if (!guideOpen)
      return;

    const float opticalDepth = sigma * h;
    const float alpha = -expm1f(-opticalDepth);
    const float w = expf(-guideTau) * alpha;
    if (w > 0.f) {
      mass += w;
      if (uniformT >= lo && uniformT < hi)
        uniformGuideSigma = sigma;
      if (pcg_uniform(&rng) * mass < w)
        selected = {lo, hi, sigma, alpha, guideTau};
    }
    guideTau += opticalDepth;
  }

  struct Point
  {
    float t;
    double transmissionOverPdf;
  };

  VISRTX_DEVICE Point sample(PCGState &rng, float length) const
  {
    constexpr float uniformFraction = 1.f / 8.f;
    float t = uniformT, tau = uniformTau, sigma = uniformGuideSigma;
    if (mass > 0.f && pcg_uniform(&rng) >= uniformFraction) {
      const auto &b = selected;
      // Inverse CDF of the truncated exponential in the reservoir bin.
      const float delta = -log1pf(-pcg_uniform(&rng) * b.alpha) / b.sigma;
      t = fminf(b.lo + delta, nextafterf(b.hi, b.lo));
      tau = b.tauBefore + b.sigma * (t - b.lo);
      sigma = b.sigma;
    }
    // Evaluate BOTH component densities at this point. Outside the guide
    // sigma is zero, not the (possibly nonzero) actual local extinction.
    const double T = exp(-double(tau));
    const double uniformPdf = 1. / length;
    const double pdf = mass > 0.f
        ? uniformFraction * uniformPdf + (1.f - uniformFraction) * sigma * T / mass
        : uniformPdf;
    return {t, T / pdf};
  }
};

// Front-to-back lattice integration (the non-distance-sampling renderers'
// shadow / AOV path). Sample positions across the whole interval lie on a
// fixed dt-spaced lattice; each macrocell continues marching where the
// previous one left off — empty cells are skipped without disturbing the
// lattice phase. Despite living next to the Woodcock-family bodies above,
// this is deterministic emission-absorption ray marching: the macrocell
// `maxOpacity` is used only as an empty-cell flag, never as a majorant for
// null-collision sampling.
template <bool VaryingEmission = false,
    typename State,
    typename Field,
    typename Medium>
VISRTX_DEVICE float latticeRayMarchVolume(ScreenSample &ss,
    const VolumeHit &hit,
    State &samplerState,
    const Field &field,
    VolumeMarch &march,
    Medium &medium)
{
  const auto &volume = *hit.volume;

  // The local ray direction accounts for instance scaling transformation,
  // meaning it's not a unit vector. We use that to compensate step size.
  const float localDirLen = glm::length(hit.localRay.dir);
  const float localStep = volume.stepSize * march.invSamplingRate;
  if (localStep <= 0.f || localDirLen <= 0.f)
    return std::numeric_limits<float>::max();
  float dt = localStep / localDirLen;
  if (!(dt > 0.f) || !isfinite(dt))
    return std::numeric_limits<float>::max();

  Ray objRay = hit.localRay;
  if (!(objRay.t.lower < objRay.t.upper))
    return std::numeric_limits<float>::max();

  const float length = objRay.t.upper - objRay.t.lower;
  if (!isfinite(length))
    return std::numeric_limits<float>::max();
  // Tile the clipped interval even when it is shorter than one step.
  // Work in interval-relative distance so small steps still advance.
  dt = length / fmaxf(1.f, ceilf(length / dt));
  if (!(dt > 0.f))
    return std::numeric_limits<float>::max();
  const float base = objRay.t.lower;
  if constexpr (usesNvdbTraversal<Medium>)
    medium.rebase(objRay);
  else
    objRay.org += base * objRay.dir;
  objRay.t = {0.f, length};

  float depth = std::numeric_limits<float>::max();

  constexpr float MIN_OPACITY_THRESHOLD = 1e-2f;
  constexpr float MAX_OPACITY_THRESHOLD = VaryingEmission ? 1.f : .999f;

  // Single stratified jitter at the segment start.
  const float jitter =
      pcg_uniform(&ss.rs) * fminf(dt, objRay.t.upper - objRay.t.lower);
  float nextSampleT = objRay.t.lower + jitter;
  VolumeScatterSample *scatter =
      Medium::event == VolumeEvent::Scatter ? march.scatter : nullptr;
  float &opacity = march.opacity;
  const float entryOpacity = opacity;
  const bool emitting = VaryingEmission && march.emission;
  ScatterPositionGuide guide{scatter ? length * pcg_uniform(&ss.rs) : 0.f};
  const float entryT =
      march.transmittance ? *march.transmittance : 1.f - opacity;
  float tau = 0.f;
  auto opaque = [&]() {
    return march.transmittance ? *march.transmittance == 0.f
                               : opacity >= MAX_OPACITY_THRESHOLD;
  };
  auto finished = [&]() {
    return opaque() && (!scatter || nextSampleT - jitter >= guide.uniformT);
  };

  auto trav = medium.segments(objRay);
  while (trav.valid()) {
    if (finished())
      break;

    if (!emitting && medium.emptyCell(trav.cellIndex)) {
      trav.next();
      continue;
    }

    // Skip forward on the global sample lattice to the first sample inside
    // this cell.
    if (nextSampleT < trav.tEntry) {
      const float advance = ceilf((trav.tEntry - nextSampleT) / dt);
      nextSampleT += advance * dt;
    }

    while (nextSampleT < trav.tExit) {
      if (finished())
        break;
      const vec3 p = objRay.org + objRay.dir * nextSampleT;

      const float s = sampleValue(samplerState, field, p);
      // Even a missing density sample can emit within the MDL field domain.
      if (VaryingEmission || !glm::isnan(s)) {
        typename Medium::Sample co;
        vec3 j;
        if constexpr (VaryingEmission) {
          if (!medium.classify(p, s, co, nullptr, emitting ? &j : nullptr))
            goto finishMarch;
        } else if (!medium.classify(p, s, co))
          goto finishMarch;
        const float stepTau =
            march.transmittance ? medium.marchOpticalDepth(co, dt) : 0.f;
        const float stepAlpha = march.transmittance
            ? -expm1f(-stepTau)
            : medium.stepOpacity(co, dt);
        const float T =
            march.transmittance ? *march.transmittance : 1.f - opacity;
        if constexpr (Medium::event == VolumeEvent::Scatter) {
          if constexpr (VaryingEmission) {
            if (emitting) {
              // Below one float epsilon the vacuum limit remains accurate.
              const float integral =
                  co.extinction * dt < std::numeric_limits<float>::epsilon()
                  ? dt
                  : stepAlpha / co.extinction;
              *march.emission += (double(T) * integral) * glm::dvec3(j);
            }
          }
          if (scatter && stepAlpha > 0.f) {
            // Adjacent bins share the same floating-point endpoint. Gaps
            // skipped by the DDA carry no mass. Freeze the guide at the
            // ordinary cutoff, independent of the uniform candidate, but
            // still march the latter's prefix if it lies in the opaque tail.
            guide.observe(ss.rs,
                fmaxf(0.f, nextSampleT - jitter),
                fminf(length, (nextSampleT + dt) - jitter),
                co.extinction,
                !opaque());
          }
        }
        if (march.transmittance) {
          // Integrate optical depth independently of rounded step/total
          // coverage. In particular, tiny steps must not each round T to 1.
          tau += stepTau;
          *march.transmittance = entryT * expf(-tau);
        }
        if (stepAlpha > 0.0f) {
          if (march.albedo)
            *march.albedo += T * (stepAlpha * co.albedo);
          opacity += (1.f - opacity) * stepAlpha;

          if (opacity > MIN_OPACITY_THRESHOLD
              && depth == std::numeric_limits<float>::max())
            depth = nextSampleT;
        }
      }

      const float next = nextSampleT + dt;
      if (!(next > nextSampleT))
        goto finishMarch;
      nextSampleT = next;
    }
    trav.next();
  }

  if constexpr (Medium::event == VolumeEvent::Scatter) {
    if (scatter) {
      const auto point = guide.sample(ss.rs, length);
      const vec3 p = objRay.org + objRay.dir * point.t;
      typename Medium::Sample co;
      if (medium.classify(
              p, sampleValue(samplerState, field, p), co, &scatter->anisotropy)
          && isfinite(co.extinction)) {
        scatter->t = base + point.t;
        // T/p * extinction alone may overflow for a uniform hit on a
        // missed spike. Narrow only after applying the actual channel albedo.
        scatter->weight = vec3(glm::dvec3(co.albedo)
            * (entryT * point.transmissionOverPdf * co.extinction));
      }
    }
  }

finishMarch:
  if (march.transmittance) {
    // Resolve coverage from the integrated interval: tiny step increments
    // can stall near one, while 1 - exp(-tau) loses faint intervals entirely.
    opacity = entryOpacity + (1.f - entryOpacity) * -expm1f(-tau);
  } else if (opacity >= MAX_OPACITY_THRESHOLD) {
    // The legacy preview stopped marching: don't leak this early-out's
    // artificial residual through a supposedly opaque segment.
    opacity = 1.f;
  }

  if (march.normal) {
    *march.normal = vec3(0.f);
    if (depth < std::numeric_limits<float>::max()) {
      const vec3 p = objRay.org + objRay.dir * depth;
      *march.normal = computeWorldNormal(
          samplerState, field, p, hit.instance->worldToObject);
    }
  }

  return depth < std::numeric_limits<float>::max() ? depth + base : depth;
}

// Select the classification once per ray segment, outside the tracking loop.
template <typename Base, typename State, typename F>
VISRTX_DEVICE auto withFieldTraversal(const Ray &ray,
    const VolumeGPUData &v,
    const SpatialFieldGPUData &field,
    F evaluate)
{
  if constexpr (regularNvdbSampler<State>) {
    if (nvdbFastVolumeRay(ray, field.grid)) {
      NvdbMedium<Base, true> fast{v, field};
      return evaluate(fast);
    }
    NvdbMedium<Base> precise{v, field};
    return evaluate(precise);
  } else {
    Base medium{v, field};
    return evaluate(medium);
  }
}

template <typename State, typename F>
VISRTX_DEVICE auto withMedium(const Ray &ray,
    const VolumeGPUData &v,
    const SpatialFieldGPUData &field,
    F evaluate)
{
  if (v.type == VolumeType::PRINCIPLED)
    return withFieldTraversal<PrincipledMedium, State>(ray, v, field, evaluate);
  return withFieldTraversal<Tf1DMedium, State>(ray, v, field, evaluate);
}

template <typename State>
VISRTX_DEVICE float woodcockSampleDistance(ScreenSample &ss,
    const VolumeHit &hit,
    State &state,
    const SpatialFieldGPUData &field,
    vec3 &albedo,
    bool &didScatter,
    vec3 *normal)
{
  return withMedium<State>(hit.localRay, *hit.volume, field, [&](auto &medium) {
    return woodcockSampleDistance(
        ss, hit, state, field, albedo, didScatter, normal, medium);
  });
}
template <typename State>
VISRTX_DEVICE void woodcockRatioTrackTransmittance(ScreenSample &ss,
    const VolumeHit &hit,
    State &state,
    const SpatialFieldGPUData &field,
    vec3 &attenuation)
{
  withMedium<State>(hit.localRay, *hit.volume, field, [&](auto &medium) {
    woodcockRatioTrackTransmittance(ss, hit, state, field, attenuation, medium);
  });
}
template <typename State>
VISRTX_DEVICE float latticeRayMarchVolume(ScreenSample &ss,
    const VolumeHit &hit,
    State &state,
    const SpatialFieldGPUData &field,
    VolumeMarch &march)
{
  return withMedium<State>(hit.localRay, *hit.volume, field, [&](auto &medium) {
    return latticeRayMarchVolume(ss, hit, state, field, march, medium);
  });
}
} // namespace detail
} // namespace visrtx
