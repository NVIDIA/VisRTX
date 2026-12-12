// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"
namespace {
void check(Scene &s, float opticalDepth)
{
  const auto c = s.image(s.mdl);
  for (int i = 0; i < 3; ++i)
    require(std::abs(c[i] - std::exp(-opticalDepth)) < .015f,
        "updated resource/argument optical depth");
}
void surfaceVolumeSbtChurn(Scene &s, float expected)
{
  auto other = anari::newObject<anari::Renderer>(s.d, "quality");
  anari::setParameter(s.d, other, "denoise", false);
  anari::setParameter(s.d, other, "fireflyFilterMode", "none");
  anari::setParameter(s.d, other, "pixelSamples", 4096);
  anari::setParameter(s.d, other, "sampleLimit", 0);
  anari::setParameter(s.d, other, "ambientRadiance", 0.f);
  anari::commitParameters(s.d, other);
  auto checkBoth = [&] {
    for (auto renderer : {s.renderer, other}) {
      anari::setParameter(s.d, s.frame, "renderer", renderer);
      anari::commitParameters(s.d, s.frame);
      const auto color = s.renderImage();
      require(std::abs(color[0] - expected) < .01f,
          "live surface/volume SBT survives section growth and reuse");
    }
  };
  auto code = [](int index) {
    return std::string(
               "mdl 1.8; import ::df::*; export material main()=material(surface:material_surface(scattering:df::diffuse_reflection_bsdf(tint:color(")
        + std::to_string(.1 * (index + 1))
        + "))),volume:material_volume(absorption_coefficient:color(0.5)));";
  };
  auto make = [&](int index) {
    auto material = anari::newObject<anari::Material>(s.d, "mdl");
    anari::setParameter(s.d, material, "sourceType", "code");
    anari::setParameter(s.d, material, "source", code(index).c_str());
    anari::commitParameters(s.d, material);
    return material;
  };
  checkBoth();
  std::array<anari::Material, 3> extra{};
  for (int i = 0; i < 3; ++i) {
    extra[i] = make(i);
    checkBoth();
  }
  anari::release(s.d, extra[1]);
  extra[1] = nullptr;
  checkBoth();
  extra[1] = make(4);
  checkBoth();
  anari::setParameter(s.d, extra[0], "source", code(5).c_str());
  anari::commitParameters(s.d, extra[0]);
  checkBoth();
  anari::setParameter(s.d, extra[0], "source", code(0).c_str());
  anari::commitParameters(s.d, extra[0]);
  checkBoth();
  anari::setParameter(s.d, s.frame, "renderer", s.renderer);
  anari::commitParameters(s.d, s.frame);
  for (auto material : extra)
    anari::release(s.d, material);
  anari::release(s.d, other);
}
} // namespace
int main()
{
  try {
    Scene s;
    s.mode("interactive");
    anari::setParameter(s.d,
        s.material,
        "source",
        R"mdl(mdl 1.8; import ::tex::*; import ::state::*;
export material main(uniform texture_2d image=texture_2d(), uniform float scale=1.0) = material(
 volume:material_volume(absorption_coefficient:scale*tex::lookup_color(image,float2(state::position().z/4.0,0.5))));)mdl");
    V3 texel{.25f, .25f, .25f};
    auto image = anari::newArray2D(s.d, &texel, 1, 1);
    auto sampler = anari::newObject<anari::Sampler>(s.d, "image2D");
    anari::setParameter(s.d, sampler, "image", image);
    anari::commitParameters(s.d, sampler);
    anari::setParameter(s.d, s.material, "image", sampler);
    anari::commitParameters(s.d, s.material);
    check(s, .25f);
    s.unknownArgumentWarnings = 0;
    anari::setParameter(s.d, s.material, "unknownArgument", 1.f);
    anari::commitParameters(s.d, s.material);
    check(s, .25f);
    require(s.unknownArgumentWarnings == 1,
        "one unknown argument produces one warning, not one per target");
    anari::unsetParameter(s.d, s.material, "unknownArgument");
    anari::setParameter(s.d, s.material, "scale", 2.f);
    anari::commitParameters(s.d, s.material);
    check(s, .5f);
    auto mapped = static_cast<V3 *>(anariMapArray(s.d, image));
    *mapped = V3{.5f, .5f, .5f};
    anariUnmapArray(s.d, image);
    check(s, 1.f);
    const V3 replacement{.125f, .125f, .125f};
    auto image2 = anari::newArray2D(s.d, &replacement, 1, 1);
    anari::setParameter(s.d, sampler, "image", image2);
    anari::commitParameters(s.d, sampler);
    check(s, .25f);
    // One Material used simultaneously by a surface and the medium. Surface
    // texture coordinates must not leak into volume-only initialization, and
    // both bundles must retain their own target-code resource indices.
    const std::string sharedSource = R"mdl(mdl 1.8;
import ::tex::*; import ::state::*; import ::df::*;
export material main(uniform texture_2d image=texture_2d(), uniform float scale=1.0)=material(
 surface:material_surface(emission:material_emission(emission:df::diffuse_edf(),
 intensity:3.141592653589793*tex::lookup_color(image,float2(state::texture_coordinate(0).x,state::texture_coordinate(0).y)))),
 volume:material_volume(absorption_coefficient:scale*tex::lookup_color(image,float2(state::position().z/4.0,0.5))));)mdl";
    auto alias = anari::newObject<anari::Material>(s.d, "mdl");
    anari::setParameter(s.d, alias, "sourceType", "code");
    anari::setParameter(s.d, alias, "source", sharedSource + "\n// alias");
    anari::setParameter(s.d, alias, "image", sampler);
    anari::commitParameters(s.d, alias);
    auto geometry = anari::newObject<anari::Geometry>(s.d, "quad");
    auto surface = anari::newObject<anari::Surface>(s.d);
    const std::array<V3, 4> vertices{
        V3{-5, -5, 4}, V3{-5, 5, 4}, V3{5, 5, 4}, V3{5, -5, 4}};
    anari::setParameterArray1D(
        s.d, geometry, "vertex.position", vertices.data(), 4);
    anari::commitParameters(s.d, geometry);
    anari::setParameter(s.d, surface, "geometry", geometry);
    anari::setParameter(s.d, surface, "material", alias);
    anari::commitParameters(s.d, surface);
    anari::unsetParameter(s.d, s.world, "volume");
    anari::setParameterArray1D(s.d, s.world, "surface", &surface, 1);
    anari::commitParameters(s.d, s.world);
    require(std::abs(s.renderImage()[0] - .125f) < .01f,
        "surface-only alias renders before its volume block is activated");
    // Activate the same compiled class via a different source binding.
    anari::setParameter(s.d, s.material, "source", sharedSource);
    anari::commitParameters(s.d, s.material);
    require(std::abs(s.image(s.mdl)[0] - .125f * std::exp(-.25f)) < .01f,
        "lazy volume activation preserves the live surface alias");
    uint32_t classes = 0;
    require(anari::getProperty(
                s.d, s.d, "numRegisteredMdlMaterials", classes, ANARI_WAIT)
            && classes == 1,
        "surface and volume fixtures must share one MDL class");
    anari::setParameter(s.d, surface, "material", s.material);
    anari::commitParameters(s.d, surface);
    anari::release(s.d, alias);
    const auto shared = s.image(s.mdl);
    require(std::abs(shared[0] - .125f * std::exp(-.25f)) < .01f,
        "shared surface/volume material preserves independent initialization and resources");
    surfaceVolumeSbtChurn(s, .125f * std::exp(-.25f));
    anari::unsetParameter(s.d, s.world, "volume");
    anari::commitParameters(s.d, s.world);
    require(std::abs(s.renderImage()[0] - .125f) < .01f,
        "surface clears sampled scalar context");
    s.image(s.mdl);
    anari::unsetParameter(s.d, s.world, "volume");
    anari::commitParameters(s.d, s.world);
    require(std::abs(s.renderImage()[0] - .125f) < .01f,
        "surface/volume/surface context lifetime");
    anari::unsetParameter(s.d, s.world, "surface");
    anari::commitParameters(s.d, s.world);
    anari::release(s.d, surface);
    anari::release(s.d, geometry);
    // Same compiled class, distinct defaults: target-code sharing must not
    // share another source's argument values or resource index mappings.
    anari::unsetParameter(s.d, s.material, "image");
    anari::unsetParameter(s.d, s.material, "scale");
    anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.8;
export material main(uniform color coefficient=color(0.25))=material(volume:material_volume(absorption_coefficient:coefficient));)mdl");
    anari::commitParameters(s.d, s.material);
    check(s, .25f);
    auto other = anari::newObject<anari::Material>(s.d, "mdl");
    anari::setParameter(s.d, other, "sourceType", "code");
    anari::setParameter(s.d, other, "source", R"mdl(mdl 1.8;
export material main(uniform color coefficient=color(0.75))=material(volume:material_volume(absorption_coefficient:coefficient));)mdl");
    anari::commitParameters(s.d, other);
    anari::setParameter(s.d, s.mdl, "material", other);
    anari::commitParameters(s.d, s.mdl);
    check(s, .75f);
    anari::setParameter(s.d, s.mdl, "material", s.material);
    anari::commitParameters(s.d, s.mdl);
    check(s, .25f);
    anari::release(s.d, other);
    anari::release(s.d, image2);
    anari::release(s.d, sampler);
    anari::release(s.d, image);
    puts("MDL volume argument/resource/source updates: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
