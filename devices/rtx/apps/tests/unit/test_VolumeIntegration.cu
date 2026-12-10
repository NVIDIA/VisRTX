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
  static constexpr VolumeEvent event = VolumeEvent::Appearance;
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
    return -expm1f(-marchOpticalDepth(s, dt));
  }
  VISRTX_DEVICE float marchOpticalDepth(const Sample &s, float dt) const
  {
    return s.extinction * dt;
  }
};
// A non-divisible aligned NanoVDB domain. Even with a well-conditioned ray,
// adding 127 float DDA steps rounds the final crossing short of the true end.
// An apron can cover an internal boundary error, but not an unvisited tail.
__global__ void nvdbCoverage(float *last)
{
  SpatialFieldGPUData field{};
  field.grid.dims = {1, 1, 127};
  field.grid.objectBounds = {vec3(-1, -1, 0), vec3(1, 1, 1009)};
  VolumeGPUData volume{};
  volume.data.principled.globalDensityMax = -1.f;
  field.grid.nvdbUnionCell = 127;
  detail::NvdbMedium<detail::PrincipledMedium> medium{volume, field};
  const Ray ray{vec3(0, 0, -1024), vec3(0, 0, 1), {1024.f, 2033.f}};
  auto walk = medium.segments(ray);
  float t = ray.t.lower;
  int cells = 0;
  while (walk.valid() && walk.tEntry == t) {
    t = walk.tExit;
    ++cells;
    walk.next();
  }
  *last = cells == 127 ? t : -1.f;
}

// Independent normalized-face oracle. x and z cross together and y is
// parallel; reversing the ray must reverse the cell IDs, not the intervals.
__global__ void nvdbFaces(int *errors)
{
  const int n = 4097, cells = 513;
  const int sign = threadIdx.x % 2 ? -1 : 1;
  const float setback = threadIdx.x / 2 ? 2048.f : 2.f;
  SpatialFieldGPUData field{};
  field.grid.dims = {cells, 1, cells};
  field.grid.objectBounds = {vec3(0), vec3(n, 8, n)};
  VolumeGPUData volume{};
  volume.data.principled.globalDensityMax = -1.f;
  field.grid.nvdbUnionCell = cells * cells;
  detail::NvdbMedium<detail::PrincipledMedium> medium{volume, field};
  const float start = sign > 0 ? -setback : n + setback;
  const Ray ray{vec3(start, 4, start),
      vec3(sign, 0, sign),
      {setback + .25f, setback + n - .5f}};
  int count = 0, bad = 0;
  for (auto walk = medium.segments(ray); walk.valid(); walk.next(), ++count) {
    const int id = sign > 0 ? count : cells - count - 1;
    const float enter =
        fmaxf(ray.t.lower, float(setback + double(n) * count / cells));
    const float exit =
        fminf(ray.t.upper, float(setback + double(n) * (count + 1) / cells));
    bad += walk.cellIndex != size_t(id * (cells + 1)) || walk.tEntry != enter
        || walk.tExit != exit || !(exit > enter);
  }
  bad += count != cells;
  const Ray extreme{
      vec3(0, 4, -0x1p24f), vec3(0, 0, 1), {0x1p24f, 0x1p24f + 4096.f}};
  auto whole = medium.segments(extreme);
  bad += !whole.valid() || whole.cellIndex != field.grid.nvdbUnionCell
      || whole.tEntry != extreme.t.lower || whole.tExit != extreme.t.upper;
  whole.next();
  bad += whole.valid();

  // These first two crossings differ by ~5e-7 (x first, then z),
  // but both report 2056 in float. The second face owns the next span.
  field.grid.dims = {2, 1, 2};
  field.grid.nvdbUnionCell = 4;
  field.grid.objectBounds.upper = {16, 8, 16};
  const float dz = 0x1.fffffep-1f;
  const Ray almostTied{
      vec3(-2048, 4, -2048 * dz), vec3(1, 0, dz), {2048, 2064}};
  auto close = medium.segments(almostTied);
  if (close.valid())
    close.next();
  bad += !close.valid() || close.cellIndex != 3 || close.crossedAxis != 2;
  errors[threadIdx.x] = bad;
}

// Run the production native-medium dispatch, not just its error predicate.
// The two short walks cross x and z together with y parallel. The long,
// nondivisible walk needs precise faces; unsafe rays/maps need one full span.
enum VolumePathCase
{
  FastForward,
  FastReverse,
  LongGrid,
  DistantRay,
  ExtremeRay,
  UnsafeMap,
  SubnormalDirection,
  RoundedEntry,
  Stationary,
  NumPathCases
};

__global__ void nvdbVolumePaths(int *errors)
{
  const int test = threadIdx.x;
  if (test == RoundedEntry) {
    // The clipped origin is one float below x=1. Projection rounds it
    // into cell 2, whose reverse face is *behind* the origin. Consume the
    // crossing without reporting or integrating negative ray distance.
    const Ray ray{vec3(0x1.fffffep-1f, 0, 0), vec3(-1, 0, 0), {0.f, .5f}};
    GridTraversal walk(ray, {3, 1, 1}, {vec3(-1), vec3(2)}, true);
    errors[test] = !walk.valid() || walk.cellIndex != 1 || walk.tEntry != 0.f
        || walk.tExit != .5f;
    if (walk.valid())
      walk.next();
    errors[test] += walk.valid();
    return;
  }
  if (test == Stationary) {
    // No moving axis, hence no interior face; the clipped segment still
    // belongs to the cell at the origin, just as with the precise walker.
    const Ray ray{vec3(1.5f, .5f, 2.5f), vec3(0.f), {2.f, 4.f}};
    GridTraversal walk(ray, {3, 3, 3}, {vec3(0), vec3(3)}, true);
    errors[test] = !walk.valid() || walk.cellIndex != 19 || walk.tEntry != 2.f
        || walk.tExit != 4.f;
    if (walk.valid())
      walk.next();
    errors[test] += walk.valid();
    return;
  }
  const bool reverse = test == FastReverse;
  const bool whole =
      test == ExtremeRay || test == UnsafeMap || test == SubnormalDirection;
  const int cells = test == LongGrid ? 513 : reverse ? 37 : 4;
  const float width = test == LongGrid ? 4097.f : reverse ? 289.f : 32.f;
  const float back = test == ExtremeRay ? 0x1p24f
      : test == DistantRay              ? 32768.f
                                        : 4.f;
  SpatialFieldGPUData field{};
  auto &g = field.grid;
  g.dims = {cells, 1, cells};
  g.objectBounds = {vec3(0), vec3(width, 8, width)};
  g.nvdbUnionCell = test == UnsafeMap ? 0 : cells * cells;
  g.nvdbFastRayLimit = nvdbFastRayLimit(g);
  VolumeGPUData volume{};
  volume.type = VolumeType::TF1D;
  volume.data.tf1d.oneOverUnitDistance = 1.f;
  const float start = reverse ? width + back : -back;
  const float d = reverse ? -1.f : 1.f;
  const float dy = test == SubnormalDirection ? __uint_as_float(1u) : 0.f;
  const Ray ray{
      vec3(start, 4, start), vec3(d, dy, d), {back + .25f, back + width - .5f}};
  errors[test] = detail::withMedium<NvdbRegularSamplerState<float>>(
      ray, volume, field, [&](auto &medium) {
        auto walk = medium.segments(ray);
        const bool fast = std::is_same_v<decltype(walk), GridTraversal>;
        int bad = fast != (test == FastForward || reverse);
        // The special TF march must preserve full authored opacity, not use
        // the finite majorant used for tracking the very same sample.
        using Medium = std::decay_t<decltype(medium)>;
        if constexpr (Medium::event == VolumeEvent::Appearance) {
          typename Medium::Sample opaque{vec3(1), 16.f, 1.f};
          bad += !isinf(medium.marchOpticalDepth(opaque, 1.f));
        }
        int count = 0;
        float end = ray.t.lower;
        for (; walk.valid(); walk.next(), ++count) {
          const int i = reverse ? cells - 1 - count : count;
          const auto cell = whole ? g.nvdbUnionCell : size_t(i * (cells + 1));
          const float face = whole
              ? ray.t.upper
              : fminf(ray.t.upper,
                    float(back + double(width) * (count + 1) / cells));
          // Only the nondivisible fast walk may displace an internal face.
          const float apron = reverse ? .25f * width / (8 * cells) : 0.f;
          bad += walk.cellIndex != cell || walk.tEntry != end
              || fabsf(walk.tExit - face) > apron
              || !(walk.tEntry < walk.tExit);
          end = walk.tExit;
        }
        return bad + (count != (whole ? 1 : cells)) + (end != ray.t.upper);
      });
}

bool checkNvdbCoverage()
{
  int *paths = nullptr, bad[NumPathCases]{};
  if (cudaMalloc(&paths, sizeof(bad)) != cudaSuccess)
    return false;
  nvdbVolumePaths<<<1, NumPathCases>>>(paths);
  const auto status =
      cudaMemcpy(bad, paths, sizeof(bad), cudaMemcpyDeviceToHost);
  cudaFree(paths);
  if (status != cudaSuccess)
    return false;
  for (int i = 0; i < NumPathCases; ++i) {
    if (bad[i]) {
      fprintf(
          stderr, "NanoVDB volume path case %d: %d mismatches\n", i, bad[i]);
      return false;
    }
  }
  printf("NanoVDB volume paths: %d cases passed\n", int(NumPathCases));
  int *errors = nullptr, host[4]{};
  if (cudaMalloc(&errors, sizeof(host)) != cudaSuccess)
    return false;
  nvdbFaces<<<1, 4>>>(errors);
  const auto copied =
      cudaMemcpy(host, errors, sizeof(host), cudaMemcpyDeviceToHost);
  cudaFree(errors);
  printf("clipped face mismatches (+/- near, +/- distant): %d %d %d %d\n",
      host[0],
      host[1],
      host[2],
      host[3]);
  if (copied != cudaSuccess || host[0] || host[1] || host[2] || host[3])
    return false;
  float end = 0.f, *device = nullptr;
  if (cudaMalloc(&device, sizeof(end)) != cudaSuccess)
    return false;
  nvdbCoverage<<<1, 1>>>(device);
  const auto rc = cudaMemcpy(&end, device, sizeof(end), cudaMemcpyDeviceToHost);
  cudaFree(device);
  printf("clipped NanoVDB DDA end: %.9g expected 2033\n", end);
  return rc == cudaSuccess && end == 2033.f;
}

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

// The camera-side estimator alone (no phase, light PDF or shadow noise).
// A clipped, scaled ray makes one unit of world distance span two local units.
enum LightingScene
{
  Layers,
  Unresolved,
  OpaqueTail,
  Vacuum,
  ScaledSpike,
  ThinLayers // optically thin, nearly equal bin masses
};

struct LayeredScatter : ConstantMedium
{
  static constexpr VolumeEvent event = VolumeEvent::Scatter;
  LightingScene scene;
  VISRTX_DEVICE GridTraversal segments(const Ray &ray) const
  {
    return GridTraversal(ray, ivec3(1, 1, 16), {vec3(-1), vec3(1, 1, 3)});
  }
  VISRTX_DEVICE bool emptyCell(size_t i) const
  {
    // In local z the layers occupy [.5,.75) and [1.5,1.625), i.e.
    // DDA cells 6 and 10. Skip the gap without resetting the jitter.
    return (scene == Layers || scene == ThinLayers) && i != 6 && i != 10;
  }
  VISRTX_DEVICE bool classify(
      const vec3 &p, float, Sample &out, float *g = nullptr)
  {
    const float x = .5f * p.z;
    float sigma = 0.f;
    if (scene == Layers || scene == ThinLayers) {
      if (x >= .25f && x < .375f)
        sigma = 8.f;
      else if (x >= .75f && x < .8125f)
        sigma = 16.f;
      if (scene == ThinLayers)
        sigma *= 1.e-8f;
    } else if (scene == Unresolved || scene == ScaledSpike) {
      if (x >= .5f && x < .515625f)
        sigma = scene == Unresolved ? 4.f : 0x1p102f;
    } else if (scene == OpaqueTail)
      sigma = x < .25f ? 32.f : 2.f;
    out = {vec3(scene == ScaledSpike ? 0x1p-20f
                   : x < .5f         ? .25f
                                     : .75f),
        sigma};
    if (g)
      *g = x;
    return true;
  }
};

struct LightingResult
{
  float x, w, bias, jitter;
};
__global__ void lighting(LightingResult *out, LightingScene scene)
{
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  ScreenSample ss{};
  pcg_init(&ss.rs, detail::pcg_mix64(i), 54);
  auto copy = ss.rs;
  const float jitter = pcg_uniform(&copy);
  VolumeGPUData volume{};
  volume.stepSize = scene == Unresolved || scene == ScaledSpike ? 2.f : .125f;
  VolumeHit hit{};
  hit.volume = &volume;
  hit.localRay = scene == ScaledSpike
      ? Ray{vec3(0), vec3(0, 0, 0x1p-31f), {0.f, 0x1p32f}}
      : Ray{vec3(0, 0, -4), vec3(0, 0, 2), {2.f, 3.f}};
  SpatialFieldGPUData field{};
  ConstantField state{};
  LayeredScatter medium{{1.f}, scene};
  VolumeScatterSample sample;
  VolumeMarch march{0.f, 1.f};
  float entryT = .6f;
  if (scene != OpaqueTail)
    march.transmittance = &entryT;
  march.scatter = &sample;
  detail::latticeRayMarchVolume(ss, hit, state, field, march, medium);
  out[i] = {scene == ScaledSpike ? sample.t * 0x1p-32f : sample.t - 2.f,
      sample.weight.x,
      sample.anisotropy,
      jitter};
}

bool checkLighting()
{
  constexpr int N = 131072;
  LightingResult *device = nullptr;
  std::vector<LightingResult> rows(N);
  if (cudaMalloc(&device, N * sizeof(rows[0])) != cudaSuccess)
    return false;
  bool ok = true;
  for (auto scene :
      {Layers, Unresolved, OpaqueTail, Vacuum, ScaledSpike, ThinLayers}) {
    const double scale = scene == ThinLayers ? 1.e-8 : 1.;
    lighting<<<N / 256, 256>>>(device, scene);
    const auto err = cudaMemcpy(
        rows.data(), device, N * sizeof(rows[0]), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
      fprintf(stderr, "%s\n", cudaGetErrorString(err));
      ok = false;
      break;
    }
    int nonzero = 0, bad = 0;
    double sum = 0.;
    for (auto r : rows) {
      // Use the local coordinate returned by the real coefficient evaluation;
      // translating back to absolute ray t can round near a layer boundary.
      const double x = r.bias;
      double sigma = 0., tau = 0., guideSigma = 0., guideMass = 0.;
      const auto clip = [](double t, double width) {
        return fmin(fmax(t, 0.), width);
      };
      if (scene == Layers || scene == ThinLayers) {
        sigma = scale
            * (x >= .25 && x < .375         ? 8.
                    : x >= .75 && x < .8125 ? 16.
                                            : 0.);
        tau = scale * (8. * clip(x - .25, .125) + 16. * clip(x - .75, .0625));
        guideMass = -expm1(-2. * scale);
        guideSigma = sigma;
      } else if (scene == Unresolved || scene == ScaledSpike) {
        // One jittered bin usually misses the entire narrow structure. The
        // true sigma at the lighting point is not the bin's guide sigma.
        // In the scaled spike, sigma*length overflows float, but
        // the final per-channel estimate, including its albedo, does not.
        const double opticalDepth = scene == ScaledSpike ? 0x1p134 : 4.;
        guideSigma = r.jitter >= .5 && r.jitter < .515625 ? opticalDepth : 0.;
        guideMass = -expm1(-guideSigma);
        tau = x * guideSigma;
        sigma = x >= .5 && x < .515625 ? opticalDepth : 0.;
      } else if (scene == OpaqueTail) {
        // Coverage early-out after tau=8: no proposal mass in the tail, but
        // a uniform tail hit must still integrate its prefix beyond cutoff.
        sigma = x < .25 ? 32. : 2.;
        tau = 32. * fmin(x, .25) + 2. * fmax(0., x - .25);
        guideSigma = x < .25 ? 32. : 0.;
        guideMass = -expm1(-8.);
      }
      const double T = exp(-tau);
      const double pdf =
          guideMass > 0. ? .125 + .875 * guideSigma * T / guideMass : 1.;
      const double albedo = scene == ScaledSpike ? 0x1p-20 : x < .5 ? .25 : .75;
      const double w =
          (scene == OpaqueTail ? 1. : .6) * T * sigma * albedo / pdf;
      bad += !(fabs(r.x - x) < 2.e-6 && x >= 0. && x <= 1.
          && fabs(r.w - w) <= 2.e-6 * scale + 2.e-5 * w);
      sum += r.w;
      nonzero += r.w > 0.f;
    }
    const double mean = sum / N;
    printf("lighting scene=%d mean=%g hits=%d/%d mixture-weight errors=%d\n",
        int(scene),
        mean,
        nonzero,
        N,
        bad);
    ok &= bad == 0;
    if (scene == Layers || scene == ThinLayers) {
      const double target = .6 * (-expm1(-scale)) * (.25 + .75 * exp(-scale));
      ok &= fabs(mean - target) < .01 * target && nonzero > .85 * N;
    } else if (scene == Unresolved) {
      const double a = 1. / 64.;
      const double target =
          .6 * .75 * ((1. - a) * 4. * a + a * (exp(-2.) - exp(-4. * (.5 + a))));
      ok &= fabs(mean - target) < .002;
    } else if (scene == Vacuum)
      ok &= nonzero == 0;
  }
  cudaFree(device);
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
  if (!checkNvdbCoverage() || !checkShortFlights() || !checkLighting())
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
