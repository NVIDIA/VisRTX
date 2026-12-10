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

int finiteLight(anari::Device d)
{
  Scene s(d, "interactive", {64, 64}, "principled");
  setup(s);
  int failures = near("no albedo glow", meanRed(s), 0, 0);
  auto l = anari::newObject<anari::Light>(d, "point");
  const ObjectOwner owner(d, l);
  anari::setParameter(d, l, "intensity", FOUR_PI);
  anari::setParameter(d, l, "position", Vec3{.5f, 0, 2.5f});
  light(s, l);
  // Camera distance in medium is x; shadow distance is r, not the slab exit.
  double point = 0.;
  constexpr int N = 16384;
  for (int i = 0; i < N; ++i) {
    const double x = (i + .5) / N, r = std::hypot(.5, x - .5);
    point += std::exp(-x - r) / (r * r * N);
  }
  const Box3 roi{SLAB[0], Vec3{.625f, 2, 3}};
  s.fieldBounds(SLAB, &roi);
  failures += near("point inside medium", meanRed(s), point, .02);
  s.fieldBounds(SLAB, nullptr);
  failures += near("extra medium beyond point", meanRed(s), point, .02);

  auto geom = anari::newObject<anari::Geometry>(d, "quad");
  auto mat = anari::newObject<anari::Material>(d, "matte");
  auto surf = anari::newObject<anari::Surface>(d);
  const ObjectOwner geomOwner(d, geom), matOwner(d, mat), surfOwner(d, surf);
  auto plane = [&](float x) {
    const Vec3 vertices[] = {{x, -1, 1}, {x, -1, 4}, {x, 1, 4}, {x, 1, 1}};
    anari::setParameterArray1D(d, geom, "vertex.position", vertices, 4);
    anari::commitParameters(d, geom);
  };
  plane(.25f);
  anari::commitParameters(d, mat);
  anari::setParameter(d, surf, "geometry", geom);
  anari::setParameter(d, surf, "material", mat);
  anari::commitParameters(d, surf);
  anari::setParameterArray1D(d, s.world, "surface", &surf, 1);
  anari::commitParameters(d, s.world);
  failures += near("opaque off-camera blocker", meanRed(s), 0., 0.);
  plane(.75f);
  failures += near("blocker beyond light", meanRed(s), point, .02);

  // Non-overlapping media: the first quarter of the shadow segment is in
  // the principled slab, the last half in TF1D, with a vacuum gap. A light
  // inside a TF bin needs the clipped path length, not a full lattice step.
  const Box3 narrow{SLAB[0], Vec3{.125f, 2, 3}};
  s.fieldBounds(SLAB, &narrow);
  VolumeInstance tf(d);
  tf.fieldBounds({Vec3{.25f, -2, 2}, Vec3{4.25f, 2, 3}}, nullptr);
  anari::setParameter(d, tf.volume, "opacity", -std::expm1(-1.f));
  anari::commitParameters(d, tf.volume);
  const anari::Instance instances[] = {s.instance, tf.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances, 2);
  anari::commitParameters(d, s.world);
  double mixed = 0.;
  for (int i = 0; i < N; ++i) {
    const double x = (i + .5) / N, r = std::hypot(.5, x - .5);
    mixed += std::exp(-x - .75 * r) / (r * r * N);
  }
  failures += near("finite TF shadow from medium", meanRed(s), mixed, .02);
  return failures;
}

int meshLightEndpoint(anari::Device d)
{
  Scene s(d, "interactive", {32, 32}, "principled");
  setup(s);
  auto geom = anari::newObject<anari::Geometry>(d, "triangle");
  auto mat = anari::newObject<anari::Material>(d, "physicallyBased");
  auto surf = anari::newObject<anari::Surface>(d);
  const ObjectOwner geomOwner(d, geom), matOwner(d, mat), surfOwner(d, surf);
  // Two opaque triangles on the same surface. Only the first emits; the
  // second covers its projection and moves from just behind to just in front.
  constexpr Vec4 bright{1e6f, 0, 0, 1}, black{0, 0, 0, 1};
  const Vec4 colors[] = {bright, bright, bright, black, black, black};
  anari::setParameterArray1D(d, geom, "vertex.color", colors, 6);
  auto moveBlocker = [&](float x) {
    const Vec3 vertices[] = {{100, -1, 2.25f},
        {100, 0, 2.75f},
        {100, 1, 2.25f},
        {x, -1.1f, 2.2f},
        {x, 0, 2.8f},
        {x, 1.1f, 2.2f}};
    anari::setParameterArray1D(d, geom, "vertex.position", vertices, 6);
    anari::commitParameters(d, geom);
  };
  moveBlocker(100.05f);
  anari::setParameter(d, mat, "emissive", "color");
  anari::commitParameters(d, mat);
  anari::setParameter(d, surf, "geometry", geom);
  anari::setParameter(d, surf, "material", mat);
  anari::commitParameters(d, surf);
  anari::setParameterArray1D(d, s.world, "surface", &surf, 1);
  anari::commitParameters(d, s.world);
  // Small triangle: solid angle ~area/distance^2. The shadow crosses two
  // units of medium; camera transmission integrates to 1-exp(-1).
  const double open =
      bright[0] * (.5 / 10000) * std::exp(-2.) * -std::expm1(-1.) / FOUR_PI;
  int failures = near("unblocked mesh light", meanRed(s), open, .015);
  moveBlocker(99.95f); // Inside the old 0.1-unit shadow-ray cutoff.
  return failures + near("near-endpoint mesh blocker", meanRed(s), 0., 0.);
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

int disjoint(anari::Device d)
{
  Scene s(d, "interactive", {16, 16}, "principled");
  setup(s);
  VolumeInstance second(d, "principled");
  second.fieldBounds({Vec3{-2, -2, 4}, Vec3{2, 2, 5}}, nullptr);
  anari::setParameter(d, second.volume, "density", 2.f);
  anari::commitParameters(d, second.volume);
  const anari::Instance instances[] = {s.instance, second.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances, 2);
  auto l = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner owner(d, l);
  anari::setParameter(d, l, "direction", Vec3{0, 0, -1});
  anari::setParameter(d, l, "irradiance", FOUR_PI);
  light(s, l);
  // Every light path traverses exactly two units of medium, even if camera
  // far clips the second slab. The position PDF uses only the visible length.
  // Backlighting gives a constant integrand, not a constant importance
  // weight. For thickness <= 1, the relative SD of 1/(L*p) is <= .254
  // (integrate its square against p). Allow five SE over 256 * 32 draws.
  auto slabMean = [](const char *name, double value, double target) {
    return near(name, value, target, target * .015);
  };
  int failures = slabMean("both slabs", meanRed(s), 2 * std::exp(-2.));
  // A power-weighted pick of either of two unequal lights integrates their
  // sum. Albedo multiplies scattering, not camera or shadow extinction.
  auto bright = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner brightOwner(d, bright);
  anari::setParameter(d, bright, "direction", Vec3{0, 0, -1});
  anari::setParameter(d, bright, "irradiance", 3 * FOUR_PI);
  anari::commitParameters(d, bright);
  const anari::Light pair[] = {l, bright};
  anari::setParameterArray1D(d, s.world, "light", pair, 2);
  anari::commitParameters(d, s.world);
  anari::setParameter(d, s.volume, "scattering", Vec3{0, .5f, 1});
  anari::commitParameters(d, s.volume);
  const auto tinted = s.render();
  for (int c = 0; c < 3; ++c)
    failures += slabMean("tinted slab and two lights",
        meanChannel(tinted, c),
        4 * (1 + .5 * c) * std::exp(-2.));
  light(s, l);
  anari::unsetParameter(d, s.volume, "scattering");
  anari::commitParameters(d, s.volume);
  anari::setParameter(d, s.camera, "far", 4.5f);
  anari::commitParameters(d, s.camera);
  failures += slabMean("partial second slab", meanRed(s), 1.5 * std::exp(-2.));
  anari::setParameter(d, s.camera, "far", 2.005f);
  anari::commitParameters(d, s.camera);
  const auto thin = s.render();
  failures += near("thin slab radiance below picking threshold",
      thin.color[0][0],
      .005 * std::exp(-2.),
      .00001);
  failures += near("thin slab still attenuates",
      thin.color[0][3],
      -std::expm1(-.005),
      .00001);
  return failures;
}

int brightBacklight(anari::Device d, const char *mode)
{
  Scene s(d, mode, {32, 32}, "principled");
  setup(s);
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(d, s.renderer);

  // The camera sees only the scattering slab. Every connection to the
  // backlight also crosses a unit-thick TF absorber with T = 2^-30.
  anari::setParameter(d, s.camera, "far", 3.5f);
  anari::commitParameters(d, s.camera);
  VolumeInstance absorber(d);
  absorber.fieldBounds({Vec3{-2, -2, 4}, Vec3{2, 2, 5}}, nullptr);
  anari::setParameter(d, absorber.volume, "opacity", .5f);
  anari::setParameter(d, absorber.volume, "unitDistance", 1.f / 30.f);
  anari::commitParameters(d, absorber.volume);
  const anari::Instance instances[] = {s.instance, absorber.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances, 2);
  auto l = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner owner(d, l);
  anari::setParameter(d, l, "direction", Vec3{0, 0, -1});
  anari::setParameter(d, l, "irradiance", 0x1p30f * FOUR_PI);
  light(s, l);

  // The light exactly compensates for the absorber and isotropic phase.
  // Camera and shadow distances within the scattering slab sum to one.
  return near(
      "HDR backlight through dense absorber", meanRed(s), std::exp(-1.), .02);
}

int varyingDensity(anari::Device d)
{
  Scene s(d, "interactive", {64, 64}, "principled");
  setup(s);
  // sigma_t(x) = 1 + 4x along the unit slab. Only the camera-facing light
  // contributes. A coarse march has one independent jitter U for the camera
  // bin and V for the shadow bin. PDF compensation integrates the connection
  // over dx, regardless of proposal. Evaluate its coefficient at x, not U.
  std::array<float, 33 * 33 * 9> density;
  for (int i = 0; i < 9; ++i)
    std::fill_n(density.data() + i * 33 * 33, 33 * 33, .5f + .25f * i);
  anari::setParameterArray3D(d, s.field, "data", density.data(), 33, 33, 9);
  anari::commitParameters(d, s.field);
  auto l = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner owner(d, l);
  anari::setParameter(d, l, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, l, "irradiance", FOUR_PI);
  light(s, l);
  // At X=x the two transmissions are exp(-x*(1+4U)), exp(-x*(1+4xV)).
  // Integrating U,V gives E[exp(-kU)]=(1-exp(-k))/k. Integrating their
  // product times (1+4x) over x gives .403352, vs .609924 using sigma_t(U).
  int failures = near("one-step ramp", meanRed(s), .403352, .008);
  anari::setParameter(d, s.renderer, "volumeSamplingRate", 4.f);
  anari::setParameter(d, s.renderer, "volumeSamplingRateShadows", 4.f);
  anari::commitParameters(d, s.renderer);
  // Fine march approaches the continuous integral (1-exp(-2*tau))/2, tau=3.
  return failures + near("resolved ramp", meanRed(s), .498761, .008);
}

// Paired image means and their uncertainty across distinct pixel streams.
// Both estimators see the same pencil beam; correlations between their
// random draws do not require independent-sample error propagation.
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

// The unit and scaled instances of the same hidden sky must illuminate the
// slab identically. Committing the scene restarts the frame's sample sequence.
int scaledSky(Scene &s, anari::Light env, double identity)
{
  auto d = s.d;
  auto group = anari::newObject<anari::Group>(d);
  auto inst = anari::newObject<anari::Instance>(d, "transform");
  const ObjectOwner groupOwner(d, group), instOwner(d, inst);
  anari::setParameterArray1D(d, group, "light", &env, 1);
  anari::commitParameters(d, group);
  anari::setParameter(d, inst, "group", group);
  constexpr float k = 1e13f;
  const Mat4 m{k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0, 0, 0, 0, 1};
  anariSetParameter(d, inst, "transform", ANARI_FLOAT32_MAT4, m.data());
  anari::commitParameters(d, inst);
  const anari::Instance instances[] = {s.instance, inst};
  anari::setParameterArray1D(d, s.world, "instance", instances, 2);
  anari::commitParameters(d, s.world);
  const int failures =
      near("uniformly scaled HDRI", meanRed(s), identity, 1e-5);
  anari::setParameterArray1D(d, s.world, "instance", &s.instance, 1);
  anari::commitParameters(d, s.world);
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
    if (!blocked)
      failures += scaledSky(s, env, reference);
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

int environment(anari::Device d)
{
  Scene s(d, "interactive", {64, 64}, "principled");
  setup(s);
  auto env = anari::newObject<anari::Light>(d, "hdri");
  const ObjectOwner owner(d, env);
  anari::setParameter(d, env, "visible", false);
  const Vec3 white[] = {{1, 1, 1}, {1, 1, 1}};
  anari::setParameterArray2D(d, env, "radiance", white, 2, 1);
  light(s, env);
  const double reference = meanRed(s);
  printf("hidden white environment: %g\n", reference);
  const Vec3 filtered[] = {{0, 0, 0}, {2, 2, 2}};
  anari::setParameterArray2D(d, env, "radiance", filtered, 2, 1);
  anari::commitParameters(d, env);
  // Across the pencil beam, opposite azimuths exchange the two texels. The
  // filtered shoulders inside the zero-mass texel must still be sampled.
  const int failures = near("filtered HDRI", meanRed(s), reference, .012);
  return failures + (reference <= .1);
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner deviceOwner(d, d);
  int failures = finiteLight(d);
  failures += meshLightEndpoint(d);
  failures += disjoint(d);
  failures += varyingDensity(d);
  failures += environment(d);
  for (const char *mode : {"default", "quality"}) {
    failures += brightBacklight(d, mode);
    failures += ambientSlab(d, mode);
    failures += dimLightPick(d, mode);
  }
  return failures ? 1 : 0;
}
