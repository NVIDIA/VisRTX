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

void light(Scene &s, anari::Light l)
{
  anari::commitParameters(s.d, l);
  anari::setParameterArray1D(s.d, s.world, "light", &l, 1);
  anari::commitParameters(s.d, s.world);
}

double meanChannel(const Image &image, int c)
{
  double sum = 0.;
  for (auto p : image.color)
    sum += p[c];
  return sum / image.color.size();
}

double meanRed(Scene &s)
{
  return meanChannel(s.render(), 0);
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

int compareSky(const Image &sample, const Image &whiteSky, Vec3 scale)
{
  int failures = 0;
  for (int c = 0; c < 3; ++c) {
    double sum = 0., ref = 0., squares = 0.;
    const auto n = sample.color.size();
    for (size_t i = 0; i < n; ++i) {
      const double expected = scale[c] * whiteSky.color[i][c];
      const double delta = sample.color[i][c] - expected;
      sum += delta;
      squares += delta * delta;
      ref += expected;
    }
    const double se =
        std::sqrt(std::max(0., squares - sum * sum / n) / (n * (n - 1)));
    const bool ok = std::abs(sum / n) < .012;
    printf("sky[%d] = %g (reference %g, paired SE %g) %s\n",
        c,
        (sum + ref) / n,
        ref / n,
        se,
        ok ? "ok" : "FAILED");
    failures += !ok;
  }
  return failures;
}

// Camera and light meet in the unit-thickness slab. The same hidden white
// HDRI is a full-sphere reference even with non-isotropic phase and shadows.
int ambientSlab(anari::Device d, const char *mode)
{
  Scene s(d, mode, {32, 32}, "principled");
  setup(s);
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::setParameter(d, s.renderer, "pixelSamples", 1024);
  anari::commitParameters(d, s.renderer);
  anari::setParameter(d, s.volume, "anisotropy", .5f);
  anari::commitParameters(d, s.volume);
  auto env = anari::newObject<anari::Light>(d, "hdri");
  const ObjectOwner envOwner(d, env);
  const Vec3 white{1, 1, 1};
  anari::setParameterArray2D(d, env, "radiance", &white, 1, 1);
  anari::setParameter(d, env, "visible", false);

  auto ambient = [&](float intensity, Vec3 color) {
    anari::setParameter(d, s.renderer, "ambientColor", color);
    anari::setParameter(d, s.renderer, "ambientRadiance", intensity);
    anari::commitParameters(d, s.renderer);
  };
  auto geom = anari::newObject<anari::Geometry>(d, "quad");
  auto mat = anari::newObject<anari::Material>(d, "matte");
  auto surf = anari::newObject<anari::Surface>(d);
  const ObjectOwner geomOwner(d, geom), matOwner(d, mat), surfOwner(d, surf);
  // Off camera. Azimuthal symmetry makes each half-space equally bright;
  // the finite plane misses only a narrow band of grazing directions.
  const Vec3 wall[] = {
      {.1f, -100, -100}, {.1f, -100, 100}, {.1f, 100, 100}, {.1f, 100, -100}};
  anari::setParameterArray1D(d, geom, "vertex.position", wall, 4);
  anari::commitParameters(d, geom);
  anari::setParameter(d, mat, "color", Vec3{});
  anari::commitParameters(d, mat);
  anari::setParameter(d, surf, "geometry", geom);
  anari::setParameter(d, surf, "material", mat);
  anari::commitParameters(d, surf);

  int failures = 0;
  // Independent midpoint quadrature of exp(-x) * HG(.5,w.z) * exp(-exit)
  // over x in [0,1] and directions on the sphere, where exit is the first
  // positive distance from (0,0,2+x) to a slab face. 128^3/256^3 midpoints
  // give .28178/.28183 (vs 1-exp(-1) without shadow transmittance).
  constexpr double open = .28185;
  const Vec3 tint{.25f, .5f, 1.f};
  for (bool blocked : {false, true}) {
    if (blocked)
      anari::setParameterArray1D(d, s.world, "surface", &surf, 1);
    light(s, env);
    ambient(0.f, white);
    const auto hdri = s.render();
    double reference = 0.;
    for (const auto &pixel : hdri.color)
      reference += double(pixel[0]) / hdri.color.size();
    failures += near(
        "attenuated sky integral", reference, blocked ? .5 * open : open, .008);
    anari::unsetParameter(d, s.world, "light");
    anari::commitParameters(d, s.world);
    printf("%s %s sky, hidden HDRI %g\n",
        mode,
        blocked ? "half" : "full",
        reference);
    ambient(1.f, white);
    failures += compareSky(s.render(), hdri, white);
    ambient(2.f, tint);
    const auto image = s.render();
    failures += compareSky(image, hdri, {.5f, 1.f, 2.f});
    double alpha = 0.;
    for (const auto &pixel : image.color)
      alpha += double(pixel[3]) / image.color.size();
    failures += near("ambient coverage", alpha, -std::expm1(-1.), .008);
    if (blocked) {
      light(s, env);
      failures += compareSky(s.render(), hdri, {1.5f, 2.f, 3.f});
      anari::unsetParameter(d, s.world, "light");
      anari::commitParameters(d, s.world);
    }
  }
  ambient(2.f, {});
  failures += near("black ambient", meanRed(s), 0., 0.);
  ambient(2.f, white);
  anari::setParameter(d, s.volume, "scattering", Vec3{});
  anari::commitParameters(d, s.volume);
  failures += near("pure absorption", meanRed(s), 0., 0.);
  anari::setParameter(d, s.renderer, "background", Vec4{1, 1, 1, 1});
  anari::commitParameters(d, s.renderer);
  failures += near("transmitted backdrop", meanRed(s), std::exp(-1.), .008);
  anari::unsetParameter(d, s.world, "instance");
  anari::commitParameters(d, s.world);
  failures += near("ambient is not a backdrop", meanRed(s), 1., 0.);
  unsigned count = ~0u;
  failures +=
      !anari::getProperty(d, s.world, "numLightInstances", count, ANARI_WAIT)
      || count != 0;
  return failures;
}

} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner deviceOwner(d, d);
  int failures = dimLightPick(d, "quality");
  failures += ambientSlab(d, "quality");
  return failures ? 1 : 0;
}
