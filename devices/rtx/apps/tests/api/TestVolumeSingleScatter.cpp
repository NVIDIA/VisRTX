// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "VolumeIntervalTestScene.h"

namespace {
using namespace visrtx::volumetest;
constexpr float FOUR_PI = 12.5663706f;
constexpr Box3 SLAB{Vec3{-2, -2, 2}, Vec3{2, 2, 3}};

void setup(Scene &s)
{
  s.fieldBounds(SLAB, nullptr);
  // Unit extinction, unit thickness. Make a pencil beam for the point-light
  // reference. Even one step must stop at the actual camera/light endpoint.
  anari::setParameter(s.d, s.volume, "density", 2.f);
  anari::commitParameters(s.d, s.volume);
  anari::setParameter(s.d, s.camera, "height", .0001f);
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 32);
  anari::setParameter(s.d, s.renderer, "volumeSamplingRate", .03125f);
  anari::setParameter(s.d, s.renderer, "volumeSamplingRateShadows", .03125f);
  anari::commitParameters(s.d, s.renderer);
}

double meanChannel(const Image &image, int c)
{
  double sum = 0.;
  for (auto p : image.color)
    sum += p[c];
  return sum / image.color.size();
}

int near(const char *label, double observed, double expected, double tolerance)
{
  const bool ok = std::abs(observed - expected) <= tolerance;
  printf("%s: %g (reference %g) %s\n",
      label,
      observed,
      expected,
      ok ? "ok" : "FAILED");
  return !ok;
}

// Backlighting and unit extinction give single scattering exp(-1) times
// irradiance/(4*pi). Separate channels isolate the trailing green light:
// no amount of sampling a bright red light can supply its contribution.
int dimLightPick(anari::Device d, const char *mode)
{
  Scene s(d, mode, {32, 32}, "principled");
  setup(s);
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::setParameter(d, s.renderer, "pixelSamples", 512);
  anari::commitParameters(d, s.renderer);
  auto red = anari::newObject<anari::Light>(d, "directional");
  auto green = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner redOwner(d, red), greenOwner(d, green);
  for (auto l : {red, green})
    anari::setParameter(d, l, "direction", Vec3{0, 0, -1});
  anari::setParameter(d, red, "color", Vec3{1, 0, 0});
  anari::setParameter(d, green, "color", Vec3{0, 1, 0});
  const anari::Light lights[] = {red, green};
  anari::setParameterArray1D(d, s.world, "light", lights, 2);
  anari::commitParameters(d, s.world);
  int failures = 0;
  for (float ratio : {1e-8f, 1e-20f, 0.f}) {
    // The powers use luminance; compensate so green has relative power
    // ~ratio. At 1e-8 the old 24-bit draw never reaches green. At 1e-20
    // even the double CDF has a plateau. Zero exercises the all-dark case.
    anari::setParameter(
        d, red, "irradiance", ratio ? FOUR_PI * (.7152f / .2126f) : 0.f);
    anari::setParameter(d, green, "irradiance", FOUR_PI * ratio);
    anari::commitParameters(d, red);
    anari::commitParameters(d, green);
    const auto image = s.render();
    const double g = meanChannel(image, 1);
    printf("%s relative pick power %g, green %g\n", mode, ratio, g);
    failures += near("trailing physical light",
        ratio ? g / ratio : g,
        ratio ? std::exp(-1.) : 0.,
        ratio ? .018 : 0.);
    if (!ratio)
      failures +=
          near("all-dark physical lights", meanChannel(image, 0), 0., 0.);
  }
  return failures;
}

} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner deviceOwner(d, d);
  int failures = dimLightPick(d, "quality");
  return failures ? 1 : 0;
}
