// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "VolumeIntervalTestScene.h"

namespace {
using namespace visrtx::volumetest;
constexpr Vec3 RED{1, 0, 0}, GREEN{0, 1, 0};
constexpr Vec4 BLUE{0, 0, 1, 1};

// Linear framebuffer with one sample in each of 4096 deterministic pixel
// RNG streams. The orthographic image is wholly inside the slab footprint.
struct QualityScene : Scene
{
  explicit QualityScene(anari::Device d) : Scene(d, "quality", {64, 64})
  {
    anari::setParameter(d, renderer, "ambientRadiance", 0.f);
    anari::setParameter(d, renderer, "fogMode", "none");
    anari::setParameter(d, renderer, "pixelSamples", 1);
    anari::commitParameters(d, renderer);
    anari::setParameter(d, camera, "far", 12.f);
    anari::commitParameters(d, camera);
  }
};

void slab(VolumeInstance &s,
    float start,
    Vec3 rgb,
    float opacity,
    float unitDistance = 1.f)
{
  s.fieldBounds({Vec3{-2, -2, start}, Vec3{2, 2, start + 1}}, nullptr);
  anari::setParameter(s.d, s.volume, "color", rgb);
  anari::setParameter(s.d, s.volume, "opacity", opacity);
  anari::setParameter(s.d, s.volume, "unitDistance", unitDistance);
  anari::commitParameters(s.d, s.volume);
}

Vec4 mean(const Image &image)
{
  Vec4 value{};
  for (const auto &pixel : image.color)
    for (int c = 0; c < 4; ++c)
      value[c] += pixel[c] / image.color.size();
  return value;
}

int check(
    const char *label, const Image &image, Vec4 expected, float tol = .04f)
{
  const auto actual = mean(image);
  bool ok = true;
  for (int c = 0; c < 4; ++c)
    ok &= std::abs(actual[c] - expected[c]) < tol;
  printf("%s: (%g, %g, %g, %g) %s\n",
      label,
      actual[0],
      actual[1],
      actual[2],
      actual[3],
      ok ? "ok" : "FAILED");
  return !ok;
}

int checkLights(Scene &s, unsigned expected)
{
  unsigned count = ~0u;
  const bool ok =
      anari::getProperty(s.d, s.world, "numLightInstances", count, ANARI_WAIT)
      && count == expected;
  if (!ok)
    fprintf(stderr, "expected %u light candidates, got %u\n", expected, count);
  return !ok;
}

int testLayers(anari::Device d)
{
  QualityScene s(d);
  anari::setParameter(d, s.renderer, "background", BLUE);
  anari::commitParameters(d, s.renderer);
  slab(s, 2, RED, .5f);
  int failures = check("red over blue", s.render(), {.5f, 0, .5f, 1});
  failures += checkLights(s, 0);
  auto light = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner lightOwner(d, light);
  anari::setParameter(d, light, "irradiance", 20.f);
  anari::setParameter(d, light, "direction", Vec3{0, 0, 1});
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, s.world, "light", &light, 1);
  anari::commitParameters(d, s.world);
  failures += check("lit red over blue", s.render(), {.5f, 0, .5f, 1});
  failures += checkLights(s, 1);
  anari::unsetParameter(d, s.world, "light");
  VolumeInstance back(d);
  slab(back, 4, GREEN, .5f);
  const std::array<anari::Instance, 2> instances{s.instance, back.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances.data(), 2);
  anari::commitParameters(d, s.world);
  failures += check("red then green", s.render(), {.5f, .25f, .25f, 1});
  slab(s, 2, GREEN, .5f);
  slab(back, 4, RED, .5f);
  failures += check("green then red", s.render(), {.25f, .5f, .25f, 1});

  anari::setParameterArray1D(d, s.world, "instance", &s.instance, 1);
  anari::commitParameters(d, s.world);
  anari::setParameter(d, s.renderer, "background", Vec4{});
  anari::commitParameters(d, s.renderer);
  slab(s, 2, RED, .5f);
  const auto coverage = s.render();
  failures += check("transparent backdrop", coverage, {.5f, 0, 0, .5f});
  for (size_t i = 0; i < coverage.color.size(); ++i) {
    if (coverage.object[i] == 71)
      failures += !(coverage.color[i] == Vec4{1, 0, 0, 1}
          && coverage.instance[i] == 93 && coverage.depth[i] >= 2
          && coverage.depth[i] <= 3 && coverage.albedo[i] == RED);
    else
      failures += !(coverage.object[i] == ~0u && coverage.instance[i] == ~0u
          && coverage.depth[i] == 12 && coverage.color[i] == Vec4{});
  }
  slab(s, 2, RED, 0);
  const auto vacuum = s.render();
  failures += check("vacuum", vacuum, {});
  for (size_t i = 0; i < vacuum.color.size(); ++i)
    failures += vacuum.depth[i] != 12 || vacuum.object[i] != ~0u
        || vacuum.instance[i] != ~0u;
  slab(s, 2, {}, 1, .01f);
  const auto black = s.render();
  failures += check("opaque black", black, {0, 0, 0, 1});
  for (size_t i = 0; i < black.color.size(); ++i)
    failures += !(black.depth[i] >= 2 && black.depth[i] <= 3
        && black.object[i] == 71 && black.instance[i] == 93
        && black.albedo[i] == Vec3{} && black.normal[i][2] < -.99f);

  return failures;
}

int testPreviewTransport(anari::Device d)
{
  Scene s(d, "interactive");
  VolumeInstance back(d);
  anari::setParameter(d, s.camera, "far", 12.f);
  anari::commitParameters(d, s.camera);
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
  anari::setParameter(d, s.renderer, "volumeSamplingRate", 1.f);
  anari::commitParameters(d, s.renderer);
  const std::array<anari::Instance, 2> instances{s.instance, back.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances.data(), 2);
  anari::commitParameters(d, s.world);

  // Both unit-length slabs together cover less than the picking threshold.
  slab(s, 2, RED, .004f);
  slab(back, 4, GREEN, .004f);
  const auto faint = s.render();
  int failures =
      check("two faint slabs", faint, {.004f, .003984f, 0, .007984f}, 2e-5f);
  for (size_t i = 0; i < faint.color.size(); ++i)
    failures += faint.depth[i] != 12.f || faint.object[i] != ~0u
        || faint.instance[i] != ~0u || faint.albedo[i] != Vec3{};

  slab(s, 2, RED, 0.f);
  slab(back, 4, GREEN, 0.f);
  failures += check("transparent slabs", s.render(), {}, 1e-7f);

  // Tiny per-step alpha must not round away a visible TF source.
  slab(s, 2, {1e8f, 0, 0}, 1e-8f);
  const auto tiny = s.render();
  failures +=
      check("tiny steps still deposit TF color", tiny, {1, 0, 0, 1e-8f}, 2e-5f);
  failures += std::abs(mean(tiny)[3] - 1e-8f) > 1e-12f;

  // 28 half-transmissions round coverage to one in float, but a bright
  // green slab behind the bright red foreground still contributes one.
  slab(s, 2, {4, 0, 0}, .5f, 1.f / 28);
  slab(back, 4, {0, 0x1p28f, 0}, 1.f);
  failures +=
      check("positive residual to HDR TF", s.render(), {4, 1, 0, 1}, 2e-4f);
  slab(s, 2, {4, 0, 0}, 1.f);
  failures += check("opaque TF blocks HDR TF", s.render(), {4, 0, 0, 1}, 2e-5f);
  return failures;
}

int testTinyUnitOpacity(anari::Device d, const char *mode)
{
  Scene s(d, mode, {64, 64});
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
  anari::commitParameters(d, s.renderer);

  // Every ray crosses one world unit. With alpha == unitDistance << 1,
  // optical depth is 1 to float precision, not zero. Over transparent black,
  // both the red radiance and coverage are 1 - exp(-1).
  constexpr float unitDistance = 1e-8f;
  const float coverage = 1.f - std::exp(-1.f);
  printf("%s, unitDistance=1e-8:\n", mode);
  slab(s, 2, RED, unitDistance, unitDistance);
  // For 4096 Quality paths the standard error is about 0.0075.
  int failures =
      check("tiny unit opacity", s.render(), {coverage, 0, 0, coverage});
  slab(s, 2, RED, 0.f, unitDistance);
  failures += check("zero unit opacity", s.render(), {}, 1e-6f);
  slab(s, 2, RED, 1.f, unitDistance);
  failures += check("saturated unit opacity", s.render(), {1, 0, 0, 1}, 1e-6f);
  return failures;
}

int testAmbientIsolation(anari::Device d, const char *mode)
{
  Scene s(d, mode, {32, 32});
  slab(s, 2, RED, .5f);
  anari::setParameter(d, s.renderer, "pixelSamples", 32);
  // No surface to shade, other medium to scatter, or backdrop to light.
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::commitParameters(d, s.renderer);
  const auto off = s.render();
  anari::setParameter(d, s.renderer, "ambientRadiance", 4.f);
  anari::commitParameters(d, s.renderer);
  const auto on = s.render();
  return check("unlit TF appearance", off, {.5f, 0, 0, .5f})
      + (on.color != off.color);
}

int testSurfacePaths(anari::Device d)
{
  QualityScene s(d);
  // Camera faces a plane at z=1. A slab beyond it cannot cover the plane;
  // move it behind the camera and only BSDF continuations can reach it.
  auto g = anari::newObject<anari::Geometry>(d, "quad");
  const ObjectOwner geometryOwner(d, g);
  const std::array<Vec3, 4> vertices{
      Vec3{-2, -2, 1}, Vec3{-2, 2, 1}, Vec3{2, 2, 1}, Vec3{2, -2, 1}};
  anari::setParameterArray1D(d, g, "vertex.position", vertices.data(), 4);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "physicallyBased");
  const ObjectOwner materialOwner(d, m);
  anari::setParameter(d, m, "baseColor", Vec3{.75f, .75f, .75f});
  anari::setParameter(d, m, "roughness", 0.f);
  anari::setParameter(d, m, "metallic", 1.f);
  anari::commitParameters(d, m);
  auto surface = anari::newObject<anari::Surface>(d);
  const ObjectOwner surfaceOwner(d, surface);
  anari::setParameter(d, surface, "id", 52u);
  anari::setParameter(d, surface, "geometry", g);
  anari::setParameter(d, surface, "material", m);
  anari::commitParameters(d, surface);
  anari::setParameterArray1D(d, s.world, "surface", &surface, 1);
  anari::commitParameters(d, s.world);
  slab(s, 2, RED, 1);
  const auto clipped = s.render();
  int failures = check("slab behind mirror", clipped, {0, 0, 0, 1});
  for (size_t i = 0; i < clipped.color.size(); ++i)
    failures +=
        clipped.object[i] != 52 || std::abs(clipped.depth[i] - 1) > .0001f;
  // Bisect a half-opacity slab with the surface. Ignore reflected light
  // for this measurement: the visible half-unit absorbs 1 - sqrt(0.5).
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(d, s.renderer);
  slab(s, .5f, RED, .5f);
  failures += check("surface inside slab", s.render(), {.292893f, 0, 0, 1});
  anari::setParameter(d, s.renderer, "maxRayDepth", 4);
  anari::commitParameters(d, s.renderer);
  slab(s, -2, RED, 1);
  failures += check("mirror continuation", s.render(), {.75f, 0, 0, 1});

  // The small reflected throughput still returns unit radiance from an HDR slab.
  anari::setParameter(d, m, "baseColor", Vec3{1e-9f, 1e-9f, 1e-9f});
  anari::commitParameters(d, m);
  slab(s, -2, {1e9f, 0, 0}, 1);
  failures += check("low-throughput HDR reflection", s.render(), {1, 0, 0, 1});

  slab(s, -2, RED, 1);
  anari::setParameter(d, m, "baseColor", Vec3{.75f, .75f, .75f});
  anari::setParameter(d, m, "roughness", 1.f);
  anari::setParameter(d, m, "metallic", 0.f);
  anari::commitParameters(d, m);
  const auto diffuse = mean(s.render());
  printf("diffuse continuation: (%g, %g, %g)\n",
      diffuse[0],
      diffuse[1],
      diffuse[2]);
  failures += !(diffuse[0] > .1f && diffuse[1] == 0 && diffuse[2] == 0);

  // TF's intrinsic color stays red, but it still transmits changes in
  // surface illumination. Only the blue plane can add blue to this image.
  slab(s, .25f, RED, .5f);
  anari::setParameter(d, m, "baseColor", Vec3{0, 0, 1});
  anari::setParameter(d, m, "specular", 0.f);
  anari::commitParameters(d, m);
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(d, s.renderer);
  const auto dark = mean(s.render());
  anari::setParameter(d, s.renderer, "ambientRadiance", 1.f);
  anari::commitParameters(d, s.renderer);
  const auto lit = mean(s.render());
  printf(
      "TF transmits surface response, blue off/on: %g/%g\n", dark[2], lit[2]);
  failures += !(dark[0] > .3f && dark[2] == 0 && lit[2] > .05f
      && std::abs(dark[0] - lit[0]) < .025f);
  return failures;
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner deviceOwner(d, d);
  int failures = testLayers(d);
  failures += testSurfacePaths(d);
  failures += testPreviewTransport(d);
  for (const char *mode : {"interactive", "quality"}) {
    failures += testTinyUnitOpacity(d, mode);
    failures += testAmbientIsolation(d, mode);
  }
  printf("TF1D appearance: %d failure(s)\n", failures);
  return failures ? 1 : 0;
}
