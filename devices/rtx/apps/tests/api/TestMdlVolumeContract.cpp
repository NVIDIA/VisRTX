// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"

namespace {
void expectInvalidInput(Scene &s)
{
  s.errors = 0;
  anari::render(s.d, s.frame);
  anari::wait(s.d, s.frame);
  require(s.errors > 0, "invalid volume input is diagnosed at finalization");
}
void checkTransmission(Scene &s, float expected, float tolerance)
{
  s.errors = 0;
  const auto image = s.renderImage();
  for (int c = 0; c < 3; ++c)
    require(std::abs(image[c] - expected) < tolerance,
        "disjoint volume transmission");
}
void checkMajorantRange()
{
  Scene s;
  auto check = [&](float rate, bool expectedValid) {
    s.errors = 0;
    anari::setParameter(s.d, s.mdl, "extinctionMajorant", rate);
    anari::commitParameters(s.d, s.mdl);
    bool valid = false;
    require(anari::getProperty(s.d, s.mdl, "valid", valid, ANARI_WAIT)
            && valid == expectedValid,
        "MDL extinctionMajorant tracking range");
    if (expectedValid)
      require(s.errors == 0, "valid MDL majorant diagnosed as an error");
    else
      require(
          s.errors && s.message.find("extinctionMajorant") != std::string::npos,
          "out-of-range majorant diagnostic must identify its parameter");
  };
  constexpr float limit = 0x1p102f;
  check(std::nextafter(limit, std::numeric_limits<float>::max()), false);
  check(limit, true);
  check(std::numeric_limits<float>::max(), false);
  s.coefficients(V3{0, 0, 0}, V3{0, 0, 0});
  check(0.f, true);
  s.coefficients(V3{.5f, .5f, .5f}, V3{0, 0, 0});
  check(2.f, true);
  s.select(s.mdl);
  checkTransmission(s, std::exp(-.5f), .025f);
}
void disjointVolumeScenes()
{
  Scene s;
  s.coefficients(V3{.5f, .5f, .5f}, V3{0, 0, 0});
  auto field = anari::newObject<anari::SpatialField>(s.d, "structuredRegular");
  const std::array<float, 2 * 2 * 257> data{};
  anari::setParameterArray3D(s.d, field, "data", data.data(), 2, 2, 257);
  anari::setParameter(s.d, field, "origin", V3{-1, -1, 4});
  anari::setParameter(s.d, field, "spacing", V3{2, 2, 1.f / 256});
  anari::commitParameters(s.d, field);
  auto mdl = anari::newObject<anari::Volume>(s.d, "mdl");
  auto tf = anari::newObject<anari::Volume>(s.d, "transferFunction1D");
  anari::setParameter(s.d, mdl, "value", field);
  anari::setParameter(s.d, mdl, "fieldName", "density");
  anari::setParameter(s.d, mdl, "material", s.material);
  anari::setParameter(s.d, mdl, "extinctionMajorant", 2.f);
  anari::commitParameters(s.d, mdl);
  anari::setParameter(s.d, tf, "value", field);
  for (auto v : {s.tf, tf}) {
    anari::setParameter(s.d, v, "color", V3{0, 0, 0});
    anari::setParameter(s.d, v, "opacity", 1.f - std::exp(-.5f));
    anari::commitParameters(s.d, v);
  }
  for (const char *mode : {"interactive", "quality"}) {
    s.mode(mode);
    const float tolerance = std::string(mode) == "quality" ? .04f : .02f;
    for (auto pair : {std::array<anari::Volume, 2>{s.mdl, mdl},
             std::array<anari::Volume, 2>{s.mdl, tf},
             std::array<anari::Volume, 2>{s.tf, mdl}}) {
      anari::setParameterArray1D(s.d, s.world, "volume", pair.data(), 2);
      anari::commitParameters(s.d, s.world);
      checkTransmission(s, .36787944f, tolerance);
      anari::setParameter(s.d, pair[1], "visible", false);
      anari::commitParameters(s.d, pair[1]);
      checkTransmission(s, .60653066f, tolerance);
      anari::setParameter(s.d, pair[1], "visible", true);
      anari::commitParameters(s.d, pair[1]);
    }
    auto group = anari::newObject<anari::Group>(s.d);
    auto instance = anari::newObject<anari::Instance>(s.d, "transform");
    anari::setParameterArray1D(s.d, group, "volume", &s.mdl, 1);
    anari::commitParameters(s.d, group);
    anari::setParameter(s.d, instance, "group", group);
    std::array<std::array<float, 16>, 2> matrices{
        {{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1},
            {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 2, 1}}};
    auto transforms = anariNewArray1D(
        s.d, matrices.data(), nullptr, nullptr, ANARI_FLOAT32_MAT4, 2);
    anari::setParameter(s.d, instance, "transform", transforms);
    anari::release(s.d, transforms);
    anari::commitParameters(s.d, instance);
    anari::unsetParameter(s.d, s.world, "volume");
    anari::setParameterArray1D(s.d, s.world, "instance", &instance, 1);
    anari::commitParameters(s.d, s.world);
    checkTransmission(s, .36787944f, tolerance);
    anari::unsetParameter(s.d, s.world, "instance");
    anari::commitParameters(s.d, s.world);
    anari::release(s.d, instance);
    anari::release(s.d, group);
  }
  // Black MDL absorption and red TF appearance are distinguishable even
  // without lights. A missed front interval must not tag the next event.
  anari::unsetParameter(s.d, s.world, "light");
  for (auto v : {s.tf, tf}) {
    anari::setParameter(s.d, v, "color", V3{1, 0, 0});
    anari::commitParameters(s.d, v);
  }
  for (bool tfFirst : {false, true}) {
    const std::array<anari::Volume, 2> pair = tfFirst
        ? std::array<anari::Volume, 2>{s.tf, mdl}
        : std::array<anari::Volume, 2>{s.mdl, tf};
    anari::setParameterArray1D(s.d, s.world, "volume", pair.data(), 2);
    anari::commitParameters(s.d, s.world);
    const auto image = s.renderImage();
    // Red probability: (1 - T) in front, T * (1 - T) behind; T = exp(-.5).
    const float red = tfFirst ? .39346934f : .23865122f;
    require(std::abs(image[0] - red) < .04f && image[1] == 0.f
            && image[2] == 0.f && std::abs(image[3] - .63212056f) < .04f,
        "first real event across disjoint TF and MDL intervals");
  }
  // Replace black absorption with a clear blue source. It contributes on
  // every ray in front, but only on paths that survive an intervening TF.
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
export material main() = material(volume:material_volume(emission_intensity:color(0,0,1)));)mdl");
  anari::commitParameters(s.d, s.material);
  for (const char *mode : {"interactive", "quality"}) {
    s.mode(mode);
    for (bool tfFirst : {false, true}) {
      const std::array<anari::Volume, 2> pair = tfFirst
          ? std::array<anari::Volume, 2>{s.tf, mdl}
          : std::array<anari::Volume, 2>{s.mdl, tf};
      anari::setParameterArray1D(s.d, s.world, "volume", pair.data(), 2);
      anari::commitParameters(s.d, s.world);
      const auto image = s.renderImage();
      const float tol = std::string(mode) == "quality" ? .04f : .015f;
      require(std::abs(image[0] - .39346934f) < tol && image[1] == 0.f
              && std::abs(image[2] - (tfFirst ? .60653066f : 1.f)) < tol
              && std::abs(image[3] - .39346934f) < tol,
          "clear MDL emission and TF appearance retain their depth order");
    }
  }
  anari::release(s.d, mdl);
  anari::release(s.d, tf);
  anari::release(s.d, field);
}
} // namespace
int main()
{
  try {
    checkMajorantRange();
    {
      Scene procedural;
      procedural.coefficients(V3{.5f, .5f, .5f}, V3{0, 0, 0});
      anari::unsetParameter(procedural.d, procedural.mdl, "value");
      anari::unsetParameter(procedural.d, procedural.mdl, "fieldName");
      const float extent[6] = {-1, -1, 2, 1, 1, 3};
      anariSetParameter(
          procedural.d, procedural.mdl, "extent", ANARI_FLOAT32_BOX3, extent);
      procedural.select(procedural.mdl);
      procedural.mode("interactive");
      anari::commitParameters(procedural.d, procedural.mdl);
      checkTransmission(procedural, std::exp(-.5f), .025f);
      anari::setParameter(procedural.d, procedural.mdl, "stepSize", .04f);
      anari::commitParameters(procedural.d, procedural.mdl);
      checkTransmission(procedural, std::exp(-.5f), .025f);
      procedural.mode("quality");
      checkTransmission(procedural, std::exp(-.5f), .025f);
      // Reconstructing the upper face as lower + width in FP32 gives 0.
      const float wide[6] = {-1, -1, -33554432.f, 1, 1, 1};
      anariSetParameter(
          procedural.d, procedural.mdl, "extent", ANARI_FLOAT32_BOX3, wide);
      anari::commitParameters(procedural.d, procedural.mdl);
      anari::setParameter(
          procedural.d, procedural.camera, "position", V3{0, 0, .5f});
      anari::commitParameters(procedural.d, procedural.camera);
      for (const char *mode : {"interactive", "quality"}) {
        procedural.mode(mode);
        checkTransmission(procedural, std::exp(-.25f), .025f);
      }
    }
    disjointVolumeScenes();
    Scene s;
    s.image(s.mdl);
    anari::unsetParameter(s.d, s.mdl, "value");
    anari::commitParameters(s.d, s.mdl);
    expectInvalidInput(s);
    anari::setParameter(s.d, s.mdl, "value", s.field);
    anari::unsetParameter(s.d, s.mdl, "fieldName");
    anari::commitParameters(s.d, s.mdl);
    expectInvalidInput(s);
    anari::setParameter(s.d, s.mdl, "fieldName", "density");
    anari::commitParameters(s.d, s.mdl);
    s.errors = 0;
    s.image(s.mdl);
    puts("ordinary field-backed MDL volume participation: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
