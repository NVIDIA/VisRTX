// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <cuda_runtime.h>
#include <cstdio>
#include <limits>
#include <vector>
#include "gpu/volumeIntegrationDetail.h"

namespace visrtx {
struct ConstantField
{
  bool gap = false;
  float lastProbeZ{0.f};
};
VISRTX_DEVICE float sampleValue(
    ConstantField &state, const SpatialFieldGPUData &, const vec3 &p)
{
  state.lastProbeZ = p.z;
  if (state.gap) {
    state.gap = false;
    return NAN;
  }
  return 1.f;
}
VISRTX_DEVICE vec3 sampleNormal(
    const ConstantField &, const SpatialFieldGPUData &, const vec3 &p)
{
  return vec3(1.f, 0.f, p.z);
}
struct ConstantMedium
{
  struct Sample
  {
    vec3 albedo;
    float extinction;
  };
  float majorant;
  unsigned probes{0};
  float density{.5f};
  unsigned invalidProbe{0};
  VISRTX_DEVICE GridTraversal segments(const Ray &ray) const
  {
    return GridTraversal(ray, ivec3(1), box3{vec3(-1, -1, 0), vec3(1, 1, 1)});
  }
  VISRTX_DEVICE vec2 extinctionBounds(size_t) const
  {
    return vec2(0.f, majorant);
  }
  VISRTX_DEVICE bool emptyCell(size_t) const
  {
    return majorant == 0.f;
  }
  VISRTX_DEVICE bool classify(const vec3 &, float value, Sample &out)
  {
    ++probes;
    out = {vec3(.25f, .5f, 1), density * value};
    return isfinite(value) && probes != invalidProbe;
  }
  VISRTX_DEVICE float stepOpacity(const Sample &s, float dt) const
  {
    return -expm1f(-s.extinction * dt);
  }
};
// Both PCG streams produce U = 1 - 2^-24 at the second candidate.
// Its optical flight is positive, but less than half an FP32 ulp at the
// first candidate. The distance walk interleaves acceptance draws; the
// ratio walk does not. Neither may discard that second candidate.
struct ShortFlightResult
{
  float distance, positionZ, transmission;
  unsigned distanceProbes, ratioProbes;
  bool collision;
};
// Clip one FP32 spacing past the first probe. The second flight fits;
// nudging the rounded position with nextafterf would spuriously exit.
// Use the device's first logf for the fixture geometry so the one-ulp gap
// does not depend on which fast-math approximation a GPU uses.
VISRTX_DEVICE float shortFlightCutoff(PCGState rng, float rate)
{
  return nextafterf(
      -logf(pcg_uniform(&rng)) / rate, std::numeric_limits<float>::infinity());
}

__global__ void shortFlights(ShortFlightResult *out)
{
  const float rate = threadIdx.x == 0 ? 8.f : 0x1p102f;
  VolumeHit hit{};
  hit.localRay = Ray{vec3(0), vec3(0, 0, 2), {0.f, 1.f}};
  ScreenSample ss{};
  ss.preserveVolumeTransmittance = true;
  ConstantField state;
  SpatialFieldGPUData field{};
  ConstantMedium medium{rate, 0, .25f * rate};
  ShortFlightResult result{};
  vec3 albedo;
  pcg_init(&ss.rs, 15973541965790003182ull, 54);
  hit.localRay.t.upper = shortFlightCutoff(ss.rs, rate);
  result.distance = detail::woodcockSampleDistance(
      ss, hit, state, field, albedo, result.collision, nullptr, medium);
  result.positionZ = state.lastProbeZ;
  result.distanceProbes = medium.probes;
  medium.probes = 0;
  pcg_init(&ss.rs, 3816243318514263517ull, 54);
  hit.localRay.t.upper = shortFlightCutoff(ss.rs, rate);
  vec3 transmission(1.f);
  detail::woodcockRatioTrackTransmittance(
      ss, hit, state, field, transmission, medium);
  result.transmission = transmission.x;
  result.ratioProbes = medium.probes;
  out[threadIdx.x] = result;
}

bool checkShortFlights()
{
  ShortFlightResult *device = nullptr, results[2];
  if (cudaMalloc(&device, sizeof(results)) != cudaSuccess)
    return false;
  shortFlights<<<1, 2>>>(device);
  const auto error =
      cudaMemcpy(results, device, sizeof(results), cudaMemcpyDeviceToHost);
  cudaFree(device);
  if (error != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(error));
    return false;
  }
  // FP64 reference from the actual PCG draws. At density/rate = 1/4,
  // acceptance draws .760162 and .217912 reject then accept respectively.
  const double distance =
      -std::log(.031098783016204834) - std::log(1. - 0x1p-24);
  // Ratio optical depths: 3.4046895, 3.40468957, then > 4 (past exit).
  const float transmission = .75f * .75f;
  bool ok = true;
  for (int i = 0; i < 2; ++i) {
    const auto &r = results[i];
    const double rate = i == 0 ? 8. : 0x1p102;
    printf(
        "rate=%g: collision=%d optical distance=%g probes=%u; T=%g probes=%u\n",
        rate,
        int(r.collision),
        r.distance * rate,
        r.distanceProbes,
        r.transmission,
        r.ratioProbes);
    ok &= r.collision && r.distanceProbes == 2
        && std::abs(r.distance * rate - distance) < 1.e-6
        && std::abs(r.positionZ * rate - 2. * distance) < 2.e-6
        && r.ratioProbes == 2 && r.transmission == transmission;
  }
  return ok;
}

struct Result
{
  float collision, transmission, alpha;
  vec3 color;
  unsigned vacuumProbes;
  bool translationMismatch, continuedAfterInvalid, lostEmitterShadow;
  bool misplacedNormal;
  float shortIntervalTransmission;
};

VISRTX_DEVICE float marchShortInterval()
{
  ScreenSample ss{};
  pcg_init(&ss.rs, 42, 54);
  VolumeGPUData volume{};
  volume.stepSize = 1.f;
  VolumeHit hit{};
  hit.volume = &volume;
  hit.localRay = {vec3(0.f), vec3(0.f, 0.f, 1.f), {0.f, .25f}};
  ConstantField state;
  SpatialFieldGPUData field{};
  ConstantMedium medium{1.f, 0, 1.f};
  VolumeMarch march{0.f, 1.f};
  float transmission = 1.f;
  march.transmittance = &transmission;
  detail::latticeRayMarchVolume(ss, hit, state, field, march, medium);
  return transmission;
}

VISRTX_DEVICE bool checkDistantNormal()
{
  constexpr float start = 0x1p24f;
  ScreenSample ss{};
  pcg_init(&ss.rs, 42, 54);
  auto rng = ss.rs;
  VolumeGPUData volume{};
  volume.stepSize = .5f;
  InstanceVolumeGPUData instance{};
  instance.worldToObject = mat3x4(1.f);
  VolumeHit hit{};
  hit.volume = &volume;
  hit.instance = &instance;
  hit.localRay = {vec3(0, 0, -start), vec3(0, 0, 1), {start, start + 2.f}};
  ConstantField state;
  SpatialFieldGPUData field{};
  ConstantMedium medium{1.f};
  vec3 normal;
  VolumeMarch march{0.f, 1.f, nullptr, &normal};
  const float depth =
      detail::latticeRayMarchVolume(ss, hit, state, field, march, medium);
  // Every point in the first bin rounds to start in absolute ray depth.
  const float z = volume.stepSize * pcg_uniform(&rng);
  const vec3 expected = normalize(vec3(-1.f, 0.f, -z));
  return depth == start && z > 0.f && length(normal - expected) < 1.e-5f;
}

__global__ void evaluate(Result *out, unsigned count)
{
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  ScreenSample ss{};
  pcg_init(&ss.rs, i + 12345, 54);
  ss.shadowContribWeight = 1.f;
  VolumeGPUData volume{};
  volume.stepSize = 1.f / 1024;
  VolumeHit hit{};
  hit.volume = &volume;
  hit.localRay = Ray{vec3(0), vec3(0, 0, 1), {0.f, 1.f}};
  SpatialFieldGPUData field{}; // deliberately has no TF grid/opacity bounds
  ConstantField state;
  ConstantMedium medium{1.f};
  vec3 albedo;
  bool collision;
  const float sampled = detail::woodcockSampleDistance(
      ss, hit, state, field, albedo, collision, nullptr, medium);
  vec3 attenuation(1.f);
  detail::woodcockRatioTrackTransmittance(
      ss, hit, state, field, attenuation, medium);
  vec3 color(0.f);
  VolumeMarch march{0.f, 1.f, &color};
  detail::latticeRayMarchVolume(ss, hit, state, field, march, medium);
  ConstantMedium vacuum{0.f};
  vec3 vacuumT(1.f);
  VolumeMarch vacuumMarch{0.f, 1.f};
  detail::woodcockSampleDistance(
      ss, hit, state, field, albedo, collision, nullptr, vacuum);
  detail::woodcockRatioTrackTransmittance(
      ss, hit, state, field, vacuumT, vacuum);
  detail::latticeRayMarchVolume(ss, hit, state, field, vacuumMarch, vacuum);
  bool events[2];
  float shadows[2];
  for (int far = 0; far < 2; ++far) {
    const float start = far * 65536.f;
    hit.localRay.org.z = -start;
    hit.localRay.t = {start, start + 1.f};
    ConstantMedium dense{1000.f, 0, 1000.f};
    pcg_init(&ss.rs, i + 12345, 54);
    detail::woodcockSampleDistance(
        ss, hit, state, field, albedo, events[far], nullptr, dense);
    vec3 shadow(1.f);
    detail::woodcockRatioTrackTransmittance(
        ss, hit, state, field, shadow, dense);
    shadows[far] = shadow.x;
  }
  hit.localRay.org.z = 0.f;
  hit.localRay.t = {0.f, 1.f};
  // Each walk begins with a missing field value before its two valid probes.
  state.gap = true;
  ConstantMedium guarded{128.f, 0, 0.f, 2};
  detail::woodcockSampleDistance(
      ss, hit, state, field, albedo, collision, nullptr, guarded);
  bool continued = guarded.probes != 2;
  guarded.probes = 0;
  state.gap = true;
  vec3 guardedT(1.f);
  detail::woodcockRatioTrackTransmittance(
      ss, hit, state, field, guardedT, guarded);
  continued |= guarded.probes != 2;
  guarded.probes = 0;
  state.gap = true;
  guarded.density = .5f;
  VolumeMarch guardedMarch{0.f, 1.f};
  detail::latticeRayMarchVolume(ss, hit, state, field, guardedMarch, guarded);
  continued |= guarded.probes != 2 || !(guardedMarch.opacity > 0.f);
  ss.preserveVolumeTransmittance = true;
  vec3 tiny(1.e-8f);
  bool lost = detail::applyShadowRussianRoulette(tiny, ss) || tiny.x != 1.e-8f;
  // A shadow with T=e^-8 still transmits an arbitrarily bright volume
  // source. The preview's legacy opacity threshold must not black it out.
  ConstantMedium absorber{8.f, 0, 8.f};
  ConstantField finiteField{};
  volume.stepSize = .125f;
  VolumeMarch emitterMarch{0.f, 1.f};
  float emitterT = 1.f;
  emitterMarch.transmittance = &emitterT;
  detail::latticeRayMarchVolume(
      ss, hit, finiteField, field, emitterMarch, absorber);
  lost |= !(fabsf(emitterT - expf(-8.f)) <= 1.e-7f);
  // One physical step: coverage legitimately rounds to one, but an HDR
  // source behind it is not black (exp(20) * exp(-20) == 1).
  volume.data.principled.globalDensityMax = 1.f;
  volume.data.principled.density = 20.f;
  volume.stepSize = 2.f;
  field.grid.objectBounds = {vec3(-1, -1, 0), vec3(1, 1, 1)};
  detail::PrincipledMedium slab{volume, field};
  VolumeMarch thick{0.f, 1.f};
  float thickT = 1.f;
  thick.transmittance = &thickT;
  detail::latticeRayMarchVolume(ss, hit, finiteField, field, thick, slab);
  lost |= thick.opacity != 1.f || !(fabsf(expf(20.f) * thickT - 1.f) <= 1.e-5f);
  out[i] = {sampled < 1.f ? 1.f : 0.f,
      attenuation.x,
      march.opacity,
      color,
      vacuum.probes + unsigned(vacuumT.x != 1.f || vacuumMarch.opacity != 0.f),
      events[0] != events[1] || shadows[0] != shadows[1], continued, lost,
      i == 0 && !checkDistantNormal(),
      i == 0 ? marchShortInterval() : 0.f};
}
} // namespace visrtx
int main()
{
  using namespace visrtx;
  if (!checkShortFlights())
    return 1;
  constexpr unsigned N = 100000;
  Result *device = nullptr;
  if (cudaMalloc(&device, N * sizeof(Result)) != cudaSuccess)
    return 1;
  evaluate<<<(N + 255) / 256, 256>>>(device, N);
  std::vector<Result> results(N);
  const auto error = cudaMemcpy(
      results.data(), device, N * sizeof(Result), cudaMemcpyDeviceToHost);
  cudaFree(device);
  if (error != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(error));
    return 1;
  }
  const float shortIntervalT = results.front().shortIntervalTransmission;
  if (!(std::abs(shortIntervalT - .7788008f) <= 1.e-6f)) {
    fprintf(stderr,
        "sub-step interval: T=%g, expected exp(-0.25)\n", shortIntervalT);
    return 1;
  }
  double events = 0, transmission = 0, alpha = 0;
  double color[3]{};
  for (const auto &r : results) {
    if (r.misplacedNormal) {
      fprintf(stderr, "normal sampled at rounded absolute depth\n");
      return 1;
    }
    if (r.lostEmitterShadow) {
      fprintf(stderr, "positive emitter visibility was discarded\n");
      return 1;
    }
    if (r.continuedAfterInvalid) {
      fprintf(
          stderr, "invalid evaluation did not stop segment at second probe\n");
      return 1;
    }
    if (r.translationMismatch) {
      fprintf(
          stderr, "translated dense slab changed collision or shadow result\n");
      return 1;
    }
    events += r.collision;
    transmission += r.transmission;
    alpha += r.alpha;
    for (int c = 0; c < 3; ++c)
      color[c] += r.color[c];
    // The upstream FP32 lattice can round its last jittered point onto the
    // endpoint. Bound that one-step error and check the ensemble integral.
    if (!std::isfinite(r.alpha) || !std::isfinite(r.transmission)
        || !std::isfinite(r.color.x) || !std::isfinite(r.color.y)
        || !std::isfinite(r.color.z) || fabs(r.alpha - .39346934f) > .0005f
        || r.vacuumProbes != 0) {
      fprintf(stderr,
          "alpha=%g color=(%g,%g,%g) vacuum=%u\n",
          r.alpha,
          r.color.x,
          r.color.y,
          r.color.z,
          r.vacuumProbes);
      return 1;
    }
  }
  printf(
      "shared loops: event=%g transmission=%g\n", events / N, transmission / N);
  return fabs(events / N - .39346934) > .01
          || fabs(transmission / N - .60653066) > .01
          || fabs(alpha / N - .39346934) > .0001
          || fabs(color[0] / N - .098367335) > .0001
          || fabs(color[1] / N - .19673467) > .0001
          || fabs(color[2] / N - .39346934) > .0001
      ? 1
      : 0;
}
