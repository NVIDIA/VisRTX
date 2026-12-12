// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "MdlVolumeTestScene.h"

namespace {
using Box = std::array<float, 6>;
constexpr Box sourceBox{.45f, -.125f, 2.375f, .70f, .125f, 2.625f};
constexpr double pi = 3.14159265358979323846;
constexpr char brightSource[] = R"mdl(mdl 1.10;
export material main(uniform color j=color(128)) = material(volume:material_volume(emission_intensity:j));
)mdl";

void near(const char *label, double value, double expected, double tolerance)
{
  printf("%s = %.8g (expected %.8g +/- %.4g)\n",
      label,
      value,
      expected,
      tolerance);
  require(std::abs(value - expected) <= tolerance, label);
}

struct LightScene : Scene
{
  LightScene();
  ~LightScene();
  LightScene(const LightScene &) = delete;
  LightScene &operator=(const LightScene &) = delete;

  template <class T>
  T own(T obj);
  template <class T>
  void list(const char *param, std::initializer_list<T> values);
  void volumes(std::initializer_list<anari::Volume> values);
  void surfaces(std::initializer_list<anari::Surface> values);
  void code(anari::Material m, const char *text);
  void domain(anari::Volume v, const Box &b);
  anari::Surface quad(anari::Material m, const std::array<V3, 4> &vertices);
  void settings(const char *rendererName, int spp, int depth = 2);
  void phaseReceiver();
  void membership(unsigned expected);

  anari::Material source{}, diffuse{};
  anari::Volume emitter{};
  anari::Surface receiver{};

 private:
  std::vector<anari::Object> m_objects;
};

template <class T>
T LightScene::own(T obj)
{
  m_objects.push_back(obj);
  return obj;
}

LightScene::LightScene()
{
  source = own(anari::newObject<anari::Material>(d, "mdl"));
  emitter = own(anari::newObject<anari::Volume>(d, "mdl"));
#ifdef VISRTX_TEST_MDL_PBR
  // The class-compiled PBR wrapper can retain a mixed root even when its
  // current parameters look diffuse. Use an actual elemental receiver for
  // the direct estimator oracle; the wrapper fallback is checked separately.
  diffuse = own(anari::newObject<anari::Material>(d, "mdl"));
  code(diffuse,
      R"mdl(mdl 1.10; import ::df::*; export material main(uniform color baseColor=color(1),uniform float opacity=1.)=material(
 surface:material_surface(scattering:df::diffuse_reflection_bsdf(tint:baseColor)),geometry:material_geometry(cutout_opacity:opacity));)mdl");
#else
  diffuse = own(anari::newObject<anari::Material>(d, "physicallyBased"));
  anari::setParameter(d, diffuse, "metallic", 0.f);
#endif
  anari::unsetParameter(d, world, "light");
  anari::setParameter(d, camera, "height", .0001f);
  anari::commitParameters(d, camera);
  code(source, brightSource);
  anari::setParameter(d, emitter, "material", source);
  anari::setParameter(d, emitter, "extinctionMajorant", 0.f);
  domain(emitter, sourceBox);
  anari::setParameter(d, diffuse, "baseColor", V3{1, 1, 1});
  anari::commitParameters(d, diffuse);
  receiver = quad(diffuse, {{{-1, -1, 3}, {-1, 1, 3}, {1, 1, 3}, {1, -1, 3}}});
  surfaces({receiver});
  volumes({emitter});
}

LightScene::~LightScene()
{
  for (auto it = m_objects.rbegin(); it != m_objects.rend(); ++it)
    anari::release(d, *it);
}

void LightScene::code(anari::Material m, const char *text)
{
  anari::setParameter(d, m, "sourceType", "code");
  anari::setParameter(d, m, "source", text);
  anari::commitParameters(d, m);
}

void LightScene::domain(anari::Volume v, const Box &b)
{
  anari::unsetParameter(d, v, "value");
  anari::unsetParameter(d, v, "fieldName");
  anariSetParameter(d, v, "extent", ANARI_FLOAT32_BOX3, b.data());
  anari::setParameter(d, v, "stepSize", .025f);
  anari::commitParameters(d, v);
}

template <class T>
void LightScene::list(const char *param, std::initializer_list<T> values)
{
  if (values.size())
    anari::setParameterArray1D(d, world, param, values.begin(), values.size());
  else
    anari::unsetParameter(d, world, param);
  anari::commitParameters(d, world);
}

void LightScene::volumes(std::initializer_list<anari::Volume> v)
{
  list("volume", v);
}

void LightScene::surfaces(std::initializer_list<anari::Surface> v)
{
  list("surface", v);
}

anari::Surface LightScene::quad(
    anari::Material m, const std::array<V3, 4> &vertices)
{
  auto g = own(anari::newObject<anari::Geometry>(d, "quad"));
  anari::setParameterArray1D(d, g, "vertex.position", vertices.data(), 4);
  anari::commitParameters(d, g);
  auto surf = own(anari::newObject<anari::Surface>(d));
  anari::setParameter(d, surf, "material", m);
  anari::setParameter(d, surf, "geometry", g);
  anari::commitParameters(d, surf);
  return surf;
}

void LightScene::settings(const char *rendererName, int spp, int depth)
{
  mode(rendererName);
  anari::setParameter(d, renderer, "pixelSamples", spp);
  anari::setParameter(d, renderer, "maxRayDepth", depth);
  anari::commitParameters(d, renderer);
}

void LightScene::phaseReceiver()
{
  surfaces({});
  anari::setParameter(d, mdl, "extinctionMajorant", 8.f);
  coefficients(V3{}, V3{8, 8, 8});
  domain(mdl, {-.01f, -.25f, 2.95f, .01f, .25f, 3.05f});
  volumes({emitter, mdl});
}

void LightScene::membership(unsigned expected)
{
  uint32_t count = ~0u;
  require(anari::getProperty(
              d, world, "visrtx.test.volumeEmitterCount", count, ANARI_WAIT),
      "private emitter snapshot");
  if (count != expected)
    fprintf(stderr, "actual proposal %u, expected %u\n", count, expected);
  require(count == expected, "volume proposal membership");
}

// Reference quadrature in world space, independent of MDL, RNG and GLM.
template <class F>
double integrateBox(F f)
{
  constexpr int n = 24;
  double sum = 0.;
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < n; ++k)
      for (int h = 0; h < n; ++h)
        sum += f(.45 + .25 * (i + .5) / n,
            -.125 + .25 * (k + .5) / n,
            2.375 + .25 * (h + .5) / n);
  return sum * (.25 * .25 * .25) / (n * n * n);
}
double diffuseTarget()
{
  return integrateBox([](double x, double y, double z) {
    const double h = 3 - z, r2 = x * x + y * y + h * h;
    return 128 * h / (pi * r2 * std::sqrt(r2));
  });
}
} // namespace
