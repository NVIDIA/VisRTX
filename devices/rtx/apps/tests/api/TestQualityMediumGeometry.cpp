// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "VolumeIntervalTestScene.h"

namespace {
using namespace visrtx::volumetest;
constexpr float fourPi = 12.5663706f;
constexpr Box3 slab{{{-2, -2, 2}, {2, 2, 3}}};

void setup(Scene &s)
{
  anari::setParameter(s.d, s.camera, "height", .0001f);
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 512);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(s.d, s.renderer);
  anari::setParameter(s.d, s.volume, "density", 2.f); // field = .5
  anari::commitParameters(s.d, s.volume);
}

void scaleSlab(Scene &s, float scale)
{
  Mat4 m{scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, 1};
  anariSetParameter(s.d, s.instance, "transform", ANARI_FLOAT32_MAT4, m.data());
  anari::commitParameters(s.d, s.instance);
  anari::setParameter(s.d, s.volume, "density", 2.f / scale);
  anari::commitParameters(s.d, s.volume);
  anari::setParameter(s.d, s.camera, "height", .0001f * scale);
  anari::commitParameters(s.d, s.camera);
}

double mean(Scene &s)
{
  const auto image = s.render();
  double red = 0.;
  for (const auto &p : image.color)
    red += p[0];
  return red / image.color.size();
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

// Integrate over first flight z and the off-axis square emitter. Camera tau
// is z; the shadow leaves the scattering slab at x=.125, then optionally
// crosses a unit-optical-depth absorbing film almost touching the emitter.
double squareReference(bool film)
{
  constexpr int n = 48;
  double sum = 0.;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k) {
        const double z = (i + .5) / n;
        const double y = .25 * ((j + .5) / n - .5);
        const double dz = .375 + .25 * (k + .5) / n - z;
        const double r = std::sqrt(.25 + y * y + dz * dz), cosine = .5 / r;
        sum += std::exp(-z - (.125 + double(film)) / cosine) * cosine / (r * r);
      }
  // Radiance 4*pi cancels isotropic phase; area = .25^2.
  return .0625 * sum / (n * n * n);
}

anari::Surface panel(anari::Device d,
    float x,
    float radius,
    float radiance,
    bool triangles = true,
    float scale = 1.f)
{
  Vec3 p[] = {{x, -radius, 2.5f - radius},
      {x, radius, 2.5f - radius},
      {x, radius, 2.5f + radius},
      {x, -radius, 2.5f + radius}};
  const std::array<unsigned, 3> tris[] = {{0, 1, 2}, {0, 2, 3}};
  for (auto &v : p)
    for (auto &c : v)
      c *= scale;
  auto g =
      anari::newObject<anari::Geometry>(d, triangles ? "triangle" : "quad");
  anari::setParameterArray1D(d, g, "vertex.position", p, 4);
  if (triangles)
    anari::setParameterArray1D(d, g, "primitive.index", tris, 2);
  anari::commitParameters(d, g);
  auto mat = anari::newObject<anari::Material>(d, "physicallyBased");
  anari::setParameter(d, mat, "baseColor", Vec3{});
  anari::setParameter(d, mat, "emissive", Vec3{radiance, radiance, radiance});
  anari::commitParameters(d, mat);
  auto s = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, s, "geometry", g);
  anari::setAndReleaseParameter(d, s, "material", mat);
  anari::commitParameters(d, s);
  return s;
}

// At depth two, C(a) = a*single + a^2*double for scattering albedo a.
// With RGB albedo (1,.5,0), extract the first-order term: depositing both
// NEE and the phase hit would double the reference.
double firstOrder(Scene &s)
{
  const auto image = s.render();
  double single = 0.;
  for (const auto &p : image.color)
    single += 4 * p[1] - p[0];
  return single / image.color.size();
}

int finiteEndpoint(anari::Device d)
{
  Scene s(d, "quality", {32, 32}, "principled");
  setup(s);
  const Box3 receiver{slab[0], Vec3{.125f, 2, 3}};
  s.fieldBounds(slab, &receiver);
  const auto emitter = panel(d, .5f, .125f, fourPi);
  const auto blocker = panel(d, .5f - .00003f, .25f, 0.f);
  const ObjectOwner emitterOwner(d, emitter), blockerOwner(d, blocker);
  const anari::Surface surfaces[] = {emitter, blocker};
  anari::setParameterArray1D(d, s.world, "surface", surfaces, 1);
  anari::commitParameters(d, s.world);
  const double open = squareReference(false);
  int failures = near("mesh-only medium NEE", mean(s), open, .002);
  anari::setParameterArray1D(d, s.world, "surface", surfaces, 2);
  anari::commitParameters(d, s.world);
  failures += near("distinct near-end blocker", mean(s), 0., 0.);

  VolumeInstance absorber(d, "principled");
  constexpr float h = 1.f / 32768.f;
  anari::setParameter(d, absorber.volume, "density", 2.f / h);
  anari::setParameter(d, absorber.volume, "scattering", Vec3{});
  anari::commitParameters(d, absorber.volume);
  const anari::Instance instances[] = {s.instance, absorber.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances, 2);
  anari::setParameterArray1D(d, s.world, "surface", surfaces, 1);
  anari::commitParameters(d, s.world);
  for (bool before : {true, false}) {
    const float x = before ? .5f - 2 * h : .5f + h;
    const Box3 film{{{x, -2, 2}, {x + h, 2, 3}}};
    absorber.fieldBounds(slab, &film);
    failures += near(before ? "film before mesh" : "film beyond mesh",
        mean(s),
        before ? squareReference(true) : open,
        .002);
  }
  anari::setParameterArray1D(d, s.world, "instance", instances, 1);
  anari::commitParameters(d, s.world);
  anari::setParameter(d, s.volume, "scattering", Vec3{1, .5f, 0});
  anari::commitParameters(d, s.volume);
  anari::setParameter(d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(d, s.renderer);
  failures +=
      near("mesh first-order term counted once", firstOrder(s), open, .002);

  // The same square as an unsampled quad is visible ONLY to the phase ray.
  // At depth two this is exactly the one-collision integral, including T
  // from the collision to the surface. A fixed origin offset jumps over it.
  constexpr float scale = 1.f / 32768.f;
  const auto quad = panel(d, .5f, .125f, fourPi, false, scale);
  const ObjectOwner quadOwner(d, quad);
  anari::setParameterArray1D(d, s.world, "surface", &quad, 1);
  anari::commitParameters(d, s.world);
  scaleSlab(s, scale);
  failures += near("phase reaches unsampled surface", mean(s), open, .008);
  return failures;
}

// A blue source dominates Pick Power but contributes nothing to the red or
// green channel. The dim emitter's surface-pick mass underflows on device;
// the medium uniform component still owns it, including after a phase hit.
int dimHitOwnership(anari::Device d)
{
  Scene s(d, "quality", {32, 32}, "principled");
  setup(s);
  const Box3 receiver{slab[0], Vec3{.125f, 2, 3}};
  s.fieldBounds(slab, &receiver);
  anari::setParameter(d, s.volume, "scattering", Vec3{1, .5f, 0});
  anari::commitParameters(d, s.volume);
  anari::setParameter(d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(d, s.renderer);
  auto blue = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner blueOwner(d, blue);
  anari::setParameter(d, blue, "color", Vec3{0, 0, 1});
  anari::setParameter(d, blue, "irradiance", 1e32f);
  anari::commitParameters(d, blue);
  constexpr float dim = 1e-14f;
  auto mesh = panel(d, .5f, .125f, dim * fourPi);
  const ObjectOwner meshOwner(d, mesh);
  anari::setParameterArray1D(d, s.world, "light", &blue, 1);
  anari::setParameterArray1D(d, s.world, "surface", &mesh, 1);
  anari::commitParameters(d, s.world);
  const double open = squareReference(false);
  int failures = near("dim mesh counted once", firstOrder(s) / dim, open, .006);
  auto rect = anari::newObject<anari::Light>(d, "quad");
  const ObjectOwner rectOwner(d, rect);
  anari::setParameter(d, rect, "position", Vec3{.5f, -.125f, 2.375f});
  anari::setParameter(d, rect, "edge1", Vec3{0, .25f, 0});
  anari::setParameter(d, rect, "edge2", Vec3{0, 0, .25f});
  anari::setParameter(d, rect, "side", "both");
  anari::setParameter(d, rect, "intensity", dim * fourPi);
  anari::commitParameters(d, rect);
  const anari::Light lights[] = {blue, rect};
  anari::unsetParameter(d, s.world, "surface");
  anari::setParameterArray1D(d, s.world, "light", lights, 2);
  anari::commitParameters(d, s.world);
  failures += near("dim proxy counted once", firstOrder(s) / dim, open, .006);
  return failures;
}

// A change of length units cannot change the once- or twice-scattered
// radiance. Subtract depth one: the remainder needs a real phase continuation
// and a second accepted flight; it cannot be supplied by primary NEE alone.
int phaseContinuation(anari::Device d)
{
  Scene s(d, "quality", {32, 32}, "principled");
  setup(s);
  s.fieldBounds(slab, nullptr);
  anari::setParameter(d, s.renderer, "ambientRadiance", 1.f);
  double secondAtUnitScale = 0.;
  int failures = 0;
  for (float scale : {1.f, 1.f / 32768.f}) {
    scaleSlab(s, scale);
    anari::setParameter(d, s.renderer, "maxRayDepth", 1);
    anari::commitParameters(d, s.renderer);
    const double first = mean(s);
    anari::setParameter(d, s.renderer, "maxRayDepth", 2);
    anari::commitParameters(d, s.renderer);
    const double second = mean(s) - first;
    printf(
        "scale %g, one scatter %g, second scatter %g\n", scale, first, second);
    if (scale == 1.f) {
      secondAtUnitScale = second;
      failures += !(second > .05);
    } else
      failures +=
          near("second flight at fixed tau", second, secondAtUnitScale, .006);
  }
  return failures;
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner owner(d, d);
  int failures = finiteEndpoint(d);
  failures += phaseContinuation(d);
  failures += dimHitOwnership(d);
  return failures ? 1 : 0;
}
