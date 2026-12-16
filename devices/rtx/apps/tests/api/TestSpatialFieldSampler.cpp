// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <anari/anari_cpp.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
using Vec3 = std::array<float, 3>;
using Vec4 = std::array<float, 4>;

void require(bool ok, const char *message)
{
  if (!ok)
    throw std::runtime_error(message);
}

bool contains(const char *const *list, const char *value)
{
  for (; list && *list; ++list) {
    if (std::strcmp(*list, value) == 0)
      return true;
  }
  return false;
}

void checkDiscovery(anari::Device d)
{
  const auto *extensions = static_cast<const char *const *>(anariGetObjectInfo(
      d, ANARI_DEVICE, nullptr, "extension", ANARI_STRING_LIST));
  require(contains(extensions, "ANARI_VISRTX_SAMPLER_SPATIAL_FIELD"),
      "VISRTX_SAMPLER_SPATIAL_FIELD extension missing");
  require(contains(anariGetObjectSubtypes(d, ANARI_SAMPLER), "spatialField"),
      "spatialField sampler subtype missing");
  const auto *params = static_cast<const ANARIParameter *>(anariGetObjectInfo(
      d, ANARI_SAMPLER, "spatialField", "parameter", ANARI_PARAMETER_LIST));
  bool field = false;
  for (auto *p = params; p && p->name; ++p)
    field |=
        std::strcmp(p->name, "field") == 0 && p->type == ANARI_SPATIAL_FIELD;
  require(field, "spatialField sampler field parameter missing or mistyped");
}

struct Scene
{
  anari::Device d = makeVisRTXDevice();
  std::vector<anari::Object> objects;

  ~Scene()
  {
    for (auto it = objects.rbegin(); it != objects.rend(); ++it)
      anari::release(d, *it);
    anari::release(d, d);
  }

  template <typename T>
  T own(T object)
  {
    objects.push_back(object);
    return object;
  }

  Vec4 render(anari::Frame f)
  {
    anari::render(d, f);
    anari::wait(d, f);
    const auto fb = anari::map<Vec4>(d, f, "channel.color");
    require(
        fb.data && fb.width == 32 && fb.height == 32, "valid sampler image");
    Vec4 result{};
    for (size_t i = 0; i < fb.width * fb.height; ++i)
      for (size_t c = 0; c < result.size(); ++c)
        result[c] += fb.data[i][c] / float(fb.width * fb.height);
    anari::unmap(d, f, "channel.color");
    return result;
  }
};

void checkRendering(Scene &s)
{
  const auto d = s.d;
  auto geom = s.own(anari::newObject<anari::Geometry>(d, "triangle"));
  const std::array<Vec3, 4> vertices{
      {{-2, -2, 0}, {2, -2, 0}, {2, 2, 0}, {-2, 2, 0}}};
  const std::array<std::array<unsigned, 3>, 2> indices{{{0, 1, 2}, {0, 2, 3}}};
  std::array<Vec3, 4> coords;
  coords.fill({0, .5f, .5f});
  anari::setParameterArray1D(
      d, geom, "vertex.position", vertices.data(), vertices.size());
  anari::setParameterArray1D(
      d, geom, "vertex.attribute0", coords.data(), coords.size());
  anari::setParameterArray1D(
      d, geom, "primitive.index", indices.data(), indices.size());
  anari::commitParameters(d, geom);

  auto field =
      anari::newObject<anari::SpatialField>(d, "structuredRectilinear");
  const std::array<float, 3> x{{0, 2, 5}};
  const std::array<float, 2> yz{{0, 1}};
  const std::array<float, 12> ramp{
      {0, .5f, 1, 0, .5f, 1, 0, .5f, 1, 0, .5f, 1}};
  anari::setParameterArray1D(d, field, "coordsX", x.data(), x.size());
  anari::setParameterArray1D(d, field, "coordsY", yz.data(), yz.size());
  anari::setParameterArray1D(d, field, "coordsZ", yz.data(), yz.size());
  anari::setParameterArray3D(d, field, "data", ramp.data(), 3, 2, 2);
  anari::commitParameters(d, field);

  auto sampler = s.own(anari::newObject<anari::Sampler>(d, "spatialField"));
  anari::setParameter(d, sampler, "field", field);
  anari::setParameter(d, sampler, "inOffset", Vec4{.5f, 0, 0, 0});
  anari::commitParameters(d, sampler);

  auto matte = s.own(anari::newObject<anari::Material>(d, "matte"));
  auto pbr = s.own(anari::newObject<anari::Material>(d, "physicallyBased"));
  for (auto mat : {matte, pbr}) {
    anari::setParameter(d, mat, "alphaMode", "blend");
    anari::commitParameters(d, mat);
  }
  anari::setParameter(d, pbr, "specular", 0.f);
  anari::setParameter(d, pbr, "metallic", 0.f);
  auto surface = s.own(anari::newObject<anari::Surface>(d));
  anari::setParameter(d, surface, "geometry", geom);
  anari::setParameter(d, surface, "material", matte);
  anari::commitParameters(d, surface);
  auto world = s.own(anari::newObject<anari::World>(d));
  anari::setParameterArray1D(d, world, "surface", &surface, 1);
  auto light = s.own(anari::newObject<anari::Light>(d, "directional"));
  anari::setParameter(d, light, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, light, "irradiance", 1.f);
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, world, "light", &light, 1);
  anari::commitParameters(d, world);
  auto camera = s.own(anari::newObject<anari::Camera>(d, "orthographic"));
  anari::setParameter(d, camera, "position", Vec3{0, 0, -3});
  anari::setParameter(d, camera, "direction", Vec3{0, 0, 1});
  anari::setParameter(d, camera, "height", 1.f);
  anari::commitParameters(d, camera);
  auto renderer = s.own(anari::newObject<anari::Renderer>(d, "interactive"));
  anari::setParameter(d, renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, renderer, "background", Vec4{0, 0, 0, 0});
  anari::setParameter(d, renderer, "denoise", false);
  anari::commitParameters(d, renderer);
  auto frame = s.own(anari::newObject<anari::Frame>(d));
  anari::setParameter(d, frame, "size", std::array<unsigned, 2>{32, 32});
  anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, frame, "world", world);
  anari::setParameter(d, frame, "camera", camera);
  anari::setParameter(d, frame, "renderer", renderer);
  anari::commitParameters(d, frame);

  auto check = [&](anari::Material material,
                   const char *param,
                   float expected,
                   const char *why) {
    anari::setParameter(d, material, param, Vec3{expected, 0, 0});
    anari::commitParameters(d, material);
    const auto reference = s.render(frame);
    require(expected == 0.f || reference[0] > .01f, "lit native reference");
    anari::setParameter(d, material, param, sampler);
    anari::commitParameters(d, material);
    const auto actual = s.render(frame);
    for (int c = 0; c < 4; ++c) {
      if (std::abs(reference[c] - actual[c]) >= .005f)
        fprintf(stderr,
            "%s channel %d: got %g expected %g\n",
            why,
            c,
            actual[c],
            reference[c]);
      require(std::abs(reference[c] - actual[c]) < .005f, why);
    }
    require(
        actual[3] > .99f, "one-channel sampler keeps implicit opaque alpha");
  };
  check(matte, "color", .125f, "linear field and unnormalized input offset");
  anari::setParameter(d, sampler, "inOffset", Vec4{6.f, 0, 0, 0});
  anari::commitParameters(d, sampler);
  check(matte, "color", 0.f, "outside field bounds yields zero without ROI");
  anari::setParameter(d, sampler, "inOffset", Vec4{.5f, 0, 0, 0});
  anari::commitParameters(d, sampler);
  anari::setParameter(d, field, "filter", "nearest");
  anari::commitParameters(d, field);
  check(matte, "color", 0.f, "live nearest field filter");
  anari::setParameter(d, field, "filter", "linear");
  const std::array<Vec3, 2> roi{{{1, 0, 0}, {5, 1, 1}}};
  anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
  anari::commitParameters(d, field);
  check(matte, "color", 0.f, "outside field ROI yields zero");
  anari::unsetParameter(d, field, "roi");
  std::array<float, 12> constant;
  constant.fill(.625f);
  anari::setParameterArray3D(d, field, "data", constant.data(), 3, 2, 2);
  anari::commitParameters(d, field);
  check(matte, "color", .625f, "live field data and ROI update");
  const std::array<float, 3> movedX{{1, 3, 6}};
  anari::setParameterArray1D(d, field, "coordsX", movedX.data(), movedX.size());
  anari::commitParameters(d, field);
  check(matte, "color", 0.f, "live field bounds update");
  anari::setParameterArray1D(d, field, "coordsX", x.data(), x.size());
  anari::commitParameters(d, field);
  anari::unsetParameter(d, sampler, "field");
  anari::commitParameters(d, sampler);
  check(matte, "color", 0.f, "unset field cannot sample a stale index");
  anari::setAndReleaseParameter(d, sampler, "field", field);
  anari::commitParameters(d, sampler);
  anari::setParameter(d, surface, "material", pbr);
  anari::commitParameters(d, surface);
  check(pbr, "baseColor", .625f, "native PBR and retained field");
}
} // namespace

int main()
{
  try {
    Scene s;
    checkDiscovery(s.d);
    checkRendering(s);
    puts("Spatial-field sampler discovery and native shading passed");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
