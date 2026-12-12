// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "../MdlVolumeTextureFixture.h"
#include "MdlVolumeTestScene.h"

namespace {
void textureAliases(const MdlVolumeTextureFixture &files, int first)
{
  Scene s;
  s.mode("interactive");
  anari::setParameter(s.d, s.d, "mdlSearchPaths", files.root.string());
  anari::commitParameters(s.d, s.d);
  std::array<anari::Material, 2> materials;
  materials[first] = s.material;
  materials[1 - first] = anari::newObject<anari::Material>(s.d, "mdl");
  auto checkImage = [&](int alias, float scale) {
    const auto image = s.renderImage();
    std::printf("alias %d scale %g RGB %g %g %g\n",
        alias,
        scale,
        image[0],
        image[1],
        image[2]);
    const V3 bytes{40.f + alias * 120, 120.f, 80.f};
    for (int c = 0; c < 3; ++c)
      require(std::abs(image[c] - scale * bytes[c] / 255) < .01f,
          "volume did not sample source-local defaults");
  };
  anari::unsetParameter(s.d, s.world, "light");
  s.select(s.mdl);
  for (int alias : {first, 1 - first}) {
    auto m = materials[alias];
    anari::setParameter(s.d, m, "sourceType", "module");
    anari::setParameter(
        s.d, m, "source", "::resources" + std::to_string(alias));
    anari::setParameter(s.d, m, "materialName", "main");
    anari::commitParameters(s.d, m);
    anari::setParameter(s.d, s.mdl, "material", m);
    anari::commitParameters(s.d, s.mdl);
    checkImage(alias, 1.f);
  }
  uint32_t classes = 0;
  require(anari::getProperty(
              s.d, s.d, "numRegisteredMdlMaterials", classes, ANARI_WAIT)
          && classes == 1,
      "textured definitions did not share one class");
  anari::setParameter(s.d, materials[1 - first], "scale", .5f);
  anari::commitParameters(s.d, materials[1 - first]);
  checkImage(1 - first, .5f);
  anari::setParameter(s.d, s.mdl, "material", materials[first]);
  anari::commitParameters(s.d, s.mdl);
  anari::release(s.d, materials[1 - first]);
  checkImage(first, 1.f);

  // Replace every captured default with a distinct ANARI sampler. Only 17
  // textures are reachable by the volume after this commit.
  for (int i = 0; i < files.count; ++i) {
    auto sampler = anari::newObject<anari::Sampler>(s.d, "image2D");
    const V3 color{.25f, i / 16.f, .75f};
    anari::setParameterArray2D(s.d, sampler, "image", &color, 1, 1);
    anari::commitParameters(s.d, sampler);
    anari::setParameter(
        s.d, materials[first], ("t" + std::to_string(i)).c_str(), sampler);
    anari::release(s.d, sampler);
  }
  anari::commitParameters(s.d, materials[first]);
  const auto overrideImage = s.renderImage();
  for (int c = 0; c < 3; ++c)
    require(std::abs(overrideImage[c] - V3{.25f, .5f, .75f}[c]) < .006f,
        "replaced defaults consumed volume texture slots");
  for (int i = 0; i < files.count; ++i)
    anari::unsetParameter(
        s.d, materials[first], ("t" + std::to_string(i)).c_str());
  anari::commitParameters(s.d, materials[first]);
  checkImage(first, 1.f);
}
void bodyTextureAlias(const MdlVolumeTextureFixture &files)
{
  Scene s;
  s.mode("interactive");
  anari::setParameter(s.d, s.d, "mdlSearchPaths", files.root.string());
  anari::commitParameters(s.d, s.d);
  anari::unsetParameter(s.d, s.world, "light");
  s.select(s.mdl);
  anari::setParameter(s.d, s.material, "sourceType", "module");
  anari::setParameter(s.d, s.material, "source", "::shared_resources");
  // m1's captured default aliases the literal baked into its implementation.
  // Overriding the argument must leave the literal in its fixed slot.
  anari::setParameter(s.d, s.material, "materialName", "m1");
  anari::commitParameters(s.d, s.material);
  auto check = [&](float red) {
    require(std::abs(s.renderImage()[0] - red) < .006f,
        "volume body texture changed when rebinding its alias");
  };
  const float body = 32.f / 255;
  check(body);
  auto sampler = anari::newObject<anari::Sampler>(s.d, "image2D");
  const V3 color{.8f, 0.f, 0.f};
  anari::setParameterArray2D(s.d, sampler, "image", &color, 1, 1);
  anari::commitParameters(s.d, sampler);
  anari::setParameter(s.d, s.material, "t", sampler);
  anari::release(s.d, sampler);
  anari::commitParameters(s.d, s.material);
  check(.5f * (body + color[0]));
  anari::unsetParameter(s.d, s.material, "t");
  anari::commitParameters(s.d, s.material);
  check(body);
}

// A material-only edit takes an already published volume out of, then back
// into, the world. Drop an interior override so simply trimming the vector's
// tail cannot pass this test: the surviving high slot must still be sampled.
void recoverCapacity()
{
  unsigned removedImages = 0; // outlives the scene, including failure cleanup
  Scene s;
  s.mode("interactive");
  anari::unsetParameter(s.d, s.world, "light");
  s.select(s.mdl);
  std::string args, sum;
  for (int i = 0; i < 33; ++i) {
    const auto name = "t" + std::to_string(i);
    args += (i ? "," : "") + std::string("uniform texture_2d ") + name
        + "=texture_2d()";
    sum += (i ? "+" : "") + std::string("tex::lookup_color(") + name
        + ",float2(0.5))";
  }
  anari::setParameter(s.d,
      s.material,
      "source",
      "mdl 1.10; import ::tex::*; export material main(" + args
          + ")=material(volume:material_volume(emission_intensity:" + sum
          + "));");
  auto bind = [&](int i, V3 color) {
    auto sampler = anari::newObject<anari::Sampler>(s.d, "image2D");
    if (i == 5) {
      auto image = anariNewArray2D(
          s.d,
          new V3(color),
          [](const void *user, const void *data) {
            ++*static_cast<unsigned *>(const_cast<void *>(user));
            delete static_cast<const V3 *>(data);
          },
          &removedImages,
          ANARI_FLOAT32_VEC3,
          1,
          1);
      anari::setParameter(s.d, sampler, "image", image);
      anari::release(s.d, image);
    } else
      anari::setParameterArray2D(s.d, sampler, "image", &color, 1, 1);
    anari::commitParameters(s.d, sampler);
    anari::setParameter(
        s.d, s.material, ("t" + std::to_string(i)).c_str(), sampler);
    anari::release(s.d, sampler);
  };
  auto valid = [&](bool wanted) {
    s.errors = 0;
    bool value = !wanted;
    require(anari::getProperty(s.d, s.mdl, "valid", value, ANARI_WAIT)
            && value == wanted,
        wanted ? "volume did not recover active texture capacity"
               : "33 active resources must invalidate the volume");
    if (!wanted)
      require(
          s.errors && s.message.find("texture resources") != std::string::npos,
          "missing volume capacity diagnostic");
    else
      require(!s.errors, "valid volume reported an error");
    s.errors = 0;
  };
  auto color = [&](V3 expected) {
    const auto image = s.renderImage();
    for (int c = 0; c < 3; ++c)
      require(std::abs(image[c] - expected[c]) < .006f,
          "wrong recovered volume membership or texture slot");
  };
  for (int i = 1; i < 33; ++i)
    bind(i, i == 5 ? V3{.3f, .1f, .25f} : V3{.01f, .01f, .01f});
  anari::commitParameters(s.d, s.material);
  valid(true);
  color({.61f, .41f, .56f});
  require(removedImages == 0, "bound override image was released");
  bind(0, {.5f, .3f, .1f});
  anari::commitParameters(s.d, s.material);
  valid(false);
  color({0.f, 0.f, 0.f});
  anari::unsetParameter(s.d, s.material, "t5");
  anari::commitParameters(s.d, s.material);
  valid(true);
  color({.81f, .61f, .41f});
  require(removedImages == 1, "removed override retained its sampler/image");

  // A failed replacement must also clear the previous texture ID.
  anari::setParameter(s.d, s.material, "t0", "absent-volume-override.ppm");
  anari::commitParameters(s.d, s.material);
  bool ready = false;
  require(anari::getProperty(s.d, s.mdl, "valid", ready, ANARI_WAIT) && ready,
      "an unresolved texture should leave the volume usable");
  s.errors = 0; // The missing file can be diagnosed during the flush.
  color({.31f, .31f, .31f});
}
} // namespace
int main()
{
  try {
    recoverCapacity();
    MdlVolumeTextureFixture files;
    bodyTextureAlias(files);
    for (int first : {0, 1})
      textureAliases(files, first);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
