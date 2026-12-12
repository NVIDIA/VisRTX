#pragma once
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <algorithm>
#include <anari/anari_cpp.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using V3 = std::array<float, 3>;
using V4 = std::array<float, 4>;
void require(bool ok, const char *why)
{
  if (!ok)
    throw std::runtime_error(why);
}
struct Scene
{
  unsigned errors = 0;
  unsigned unknownArgumentWarnings = 0;
  std::string message;
  static void status(const void *u,
      ANARIDevice,
      ANARIObject,
      ANARIDataType,
      ANARIStatusSeverity severity,
      ANARIStatusCode,
      const char *text)
  {
    auto &s = *static_cast<Scene *>(const_cast<void *>(u));
    if (severity == ANARI_SEVERITY_WARNING
        && std::strstr(text, "is not a valid parameter for an MDL material"))
      ++s.unknownArgumentWarnings;
    if (severity <= ANARI_SEVERITY_ERROR) {
      ++s.errors;
      s.message = text;
      fprintf(stderr, "%s\n", text);
    }
  }
  anari::Device d;
  anari::Material material = anari::newObject<anari::Material>(d, "mdl");
  anari::SpatialField field =
      anari::newObject<anari::SpatialField>(d, "structuredRegular");
  anari::Volume mdl = anari::newObject<anari::Volume>(d, "mdl");
  anari::Volume tf = anari::newObject<anari::Volume>(d, "transferFunction1D");
  anari::World world = anari::newObject<anari::World>(d);
  anari::Camera camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::Renderer renderer = nullptr;
  anari::Frame frame = anari::newObject<anari::Frame>(d);
  anari::Light env = anari::newObject<anari::Light>(d, "hdri");
  explicit Scene(ANARIStatusCallback callback = status)
      : d(makeVisRTXDevice(callback, this))
  {
    anari::setParameter(d, material, "sourceType", "code");
    anari::setParameter(d, material, "source", R"mdl(mdl 1.7;
export material main(uniform color absorption=color(0), uniform color scattering=color(1))
 = material(volume:material_volume(absorption_coefficient:absorption,
 scattering_coefficient:scattering));)mdl");
    anari::commitParameters(d, material);
    const std::array<float, 2 * 2 * 257> values{};
    anari::setParameterArray3D(d, field, "data", values.data(), 2, 2, 257);
    anari::setParameter(d, field, "origin", V3{-1, -1, 2});
    anari::setParameter(d, field, "spacing", V3{2, 2, 1.f / 256});
    anari::commitParameters(d, field);
    for (auto v : {mdl, tf}) {
      anari::setParameter(d, v, "value", field);
      anari::setParameter(d, v, "id", 17u);
    }
    anari::setParameter(d, mdl, "material", material);
    anari::setParameter(d, mdl, "fieldName", "density");
    anari::setParameter(d, mdl, "extinctionMajorant", 2.f);
    anari::commitParameters(d, mdl);
    anari::setParameter(d, tf, "opacity", 1.f - std::exp(-1.f));
    anari::setParameter(d, tf, "color", V3{1, 1, 1});
    anari::commitParameters(d, tf);
    anari::setParameter(d, camera, "position", V3{0, 0, 0});
    anari::setParameter(d, camera, "direction", V3{0, 0, 1});
    anari::setParameter(d, camera, "up", V3{0, 1, 0});
    anari::setParameter(d, camera, "height", .05f);
    anari::commitParameters(d, camera);
    V3 white{1, 1, 1};
    anari::setParameterArray2D(d, env, "radiance", &white, 1, 1);
    anari::commitParameters(d, env);
    anari::setParameterArray1D(d, world, "light", &env, 1);
    anari::commitParameters(d, world);
    anari::setParameter(d, frame, "size", std::array<unsigned, 2>{16, 16});
    anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
    anari::setParameter(d, frame, "world", world);
    anari::setParameter(d, frame, "camera", camera);
    mode("quality");
  }
  ~Scene()
  {
    for (auto o : {anari::Object(frame),
             anari::Object(renderer),
             anari::Object(camera),
             anari::Object(world),
             anari::Object(mdl),
             anari::Object(tf),
             anari::Object(field),
             anari::Object(material),
             anari::Object(env)})
      anari::release(d, o);
    anari::release(d, d);
  }
  void mode(const char *name)
  {
    if (renderer)
      anari::release(d, renderer);
    renderer = anari::newObject<anari::Renderer>(d, name);
    anari::setParameter(d, renderer, "denoise", false);
    anari::setParameter(d, renderer, "fireflyFilterMode", "none");
    // The slab checks average 256 pixels. Tests of higher-variance light
    // paths set their own sample counts.
    anari::setParameter(
        d, renderer, "pixelSamples", std::string(name) == "quality" ? 256 : 8);
    anari::setParameter(d, renderer, "sampleLimit", 0);
    anari::setParameter(d, renderer, "volumeSamplingRate", 1.f);
    anari::setParameter(d, renderer, "volumeSamplingRateShadows", 1.f);
    anari::setParameter(d, renderer, "maxRayDepth", 16);
    anari::setParameter(d, renderer, "ambientRadiance", 0.f);
    anari::setParameter(d, renderer, "background", V4{0, 0, 0, 0});
    anari::commitParameters(d, renderer);
    anari::setParameter(d, frame, "renderer", renderer);
    anari::commitParameters(d, frame);
  }
  void coefficients(V3 a, V3 s)
  {
    anari::setParameter(d, material, "absorption", a);
    anari::setParameter(d, material, "scattering", s);
    anari::commitParameters(d, material);
  }
  void select(anari::Volume v)
  {
    anari::setParameterArray1D(d, world, "volume", &v, 1);
    anari::commitParameters(d, world);
  }
  V4 image(anari::Volume v, unsigned side = 16)
  {
    select(v);
    return renderImage(side);
  }
  V4 renderImage(unsigned side = 16)
  {
    anari::render(d, frame);
    anari::wait(d, frame);
    require(errors == 0, message.c_str());
    auto mapped = anari::map<float>(d, frame, "channel.color");
    require(mapped.data && mapped.width == side && mapped.height == side,
        "valid image");
    V4 mean{};
    const unsigned pixels = side * side;
    for (unsigned i = 0; i < pixels; ++i)
      for (int c = 0; c < 4; ++c)
        mean[c] += mapped.data[4 * i + c] / pixels;
    anari::unmap(d, frame, "channel.color");
    return mean;
  }
};
} // namespace
