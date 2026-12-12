// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"
namespace {
void qualityScatterResponse(Scene &s)
{
  // Multiple scattering has higher variance than slab coverage and shadows.
  anari::setParameter(s.d, s.renderer, "pixelSamples", 2048);
  s.coefficients(V3{}, V3{1, 1, 1});
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(s.d, s.renderer);
  const auto dark = s.image(s.mdl);
  const V3 sky{.25f, .5f, 1.f};
  anari::setParameterArray2D(s.d, s.env, "radiance", &sky, 1, 1);
  anari::setParameter(s.d, s.env, "visible", false);
  anari::commitParameters(s.d, s.env);
  float single = 0.f;
  for (int depth : {1, 8}) {
    anari::setParameter(s.d, s.renderer, "maxRayDepth", depth);
    anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
    anari::commitParameters(s.d, s.renderer);
    anari::setParameterArray1D(s.d, s.world, "light", &s.env, 1);
    anari::commitParameters(s.d, s.world);
    const auto hdri = s.renderImage();
    anari::unsetParameter(s.d, s.world, "light");
    anari::commitParameters(s.d, s.world);
    anari::setParameter(s.d, s.renderer, "ambientColor", sky);
    anari::setParameter(s.d, s.renderer, "ambientRadiance", 1.f);
    anari::commitParameters(s.d, s.renderer);
    const auto ambient = s.renderImage();
    printf("quality MDL depth=%d blue: ambient=%g HDRI=%g alpha=%g\n",
        depth,
        ambient[2],
        hdri[2],
        ambient[3]);
    for (int c = 0; c < 3; ++c)
      require(std::abs(ambient[c] - hdri[c]) < .01f && hdri[c] > .03f,
          "ambient and equal hidden HDRI illuminate MDL collisions equally");
    require(std::abs(ambient[3] - dark[3]) < .005f, "same primary extinction");
    if (depth == 1)
      single = ambient[2];
    else
      require(ambient[2] > single + .05f, "later collisions receive ambient");
  }
  const V3 white{1, 1, 1};
  anari::setParameterArray2D(s.d, s.env, "radiance", &white, 1, 1);
  anari::setParameter(s.d, s.env, "visible", true);
  anari::commitParameters(s.d, s.env);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
  anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
  anari::commitParameters(s.d, s.renderer);
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, light, "direction", V3{0, 0, 1});
  anari::setParameter(s.d, light, "irradiance", 10.f);
  anari::commitParameters(s.d, light);
  anari::setParameterArray1D(s.d, s.world, "light", &light, 1);
  anari::commitParameters(s.d, s.world);
  const auto lit = s.image(s.mdl);
  anari::release(s.d, light);
  for (int c = 0; c < 3; ++c)
    require(dark[c] == 0.f && lit[c] > .1f,
        "MDL collision responds to direct light");
  anari::setParameterArray1D(s.d, s.world, "light", &s.env, 1);
  anari::commitParameters(s.d, s.world);
}
void shadowCases()
{
  Scene s;
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
export material main(uniform color absorption=color(0), uniform color scattering=color(0))
 = material(volume:material_volume(absorption_coefficient:absorption,
    scattering_coefficient:scattering, emission_intensity:color(0,1,3)));)mdl");
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.field, "origin", V3{1, -1, 1});
  anari::setParameter(s.d, s.field, "spacing", V3{2, 2, 2.f / 256});
  anari::commitParameters(s.d, s.field);
  auto geometry = anari::newObject<anari::Geometry>(s.d, "quad");
  auto material = anari::newObject<anari::Material>(s.d, "matte");
  auto surface = anari::newObject<anari::Surface>(s.d);
  const std::array<V3, 4> vertices{
      V3{-5, -5, 4}, V3{-5, 5, 4}, V3{5, 5, 4}, V3{5, -5, 4}};
  anari::setParameterArray1D(
      s.d, geometry, "vertex.position", vertices.data(), 4);
  anari::commitParameters(s.d, geometry);
  anari::setParameter(s.d, material, "color", V3{1, 1, 1});
  anari::commitParameters(s.d, material);
  anari::setParameter(s.d, surface, "geometry", geometry);
  anari::setParameter(s.d, surface, "material", material);
  anari::commitParameters(s.d, surface);
  anari::setParameterArray1D(s.d, s.world, "surface", &surface, 1);
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, light, "direction", V3{-1, 0, 1});
  anari::setParameter(s.d, light, "irradiance", 3.f);
  anari::commitParameters(s.d, light);
  anari::setParameterArray1D(s.d, s.world, "light", &light, 1);
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.tf, "color", V3{1, 0, 0});
  anari::setParameter(s.d, s.tf, "opacity", 1.f - std::exp(-.5f));
  anari::commitParameters(s.d, s.tf);
  auto shadowRenderer = [&](const char *mode) {
    s.mode(mode);
    anari::setParameter(s.d,
        s.renderer,
        "pixelSamples",
        std::string(mode) == "quality" ? 64 : 8);
    // Direct shadows only: an indirect surface bounce can collect TF color.
    anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
    anari::commitParameters(s.d, s.renderer);
  };
  for (const char *mode : {"interactive", "quality"}) {
    shadowRenderer(mode);
    s.coefficients(V3{0, 0, 0}, V3{0, 0, 0});
    const auto clear = s.image(s.mdl);
    s.coefficients(V3{.5f, .5f, .5f}, V3{0, 0, 0});
    const auto medium = s.image(s.mdl);
    // The emitting slab is off camera but on the direct-light shadow ray.
    // Red has no authored source: isolate the physical light shadow from
    // legitimate green/blue direct emitter lighting in interactive.
    const auto tf = s.image(s.tf);
    require(clear[0] > .05f, "shadow fixture must be lit");
    require(std::abs(medium[0] / clear[0] - .24311673f) < .02f,
        "analytic directional medium shadow");
    require(std::abs(medium[0] - tf[0]) < .02f, "TF1D medium shadow parity");
    for (int c = 0; c < 3; ++c)
      require(std::abs(tf[c] / clear[0] - .24311673f) < .02f,
          "red TF casts a neutral shadow with analytic transmittance");
    if (std::string(mode) == "interactive") {
      anari::setParameter(s.d, s.renderer, "volumeSamplingRateShadows", .0001f);
      anari::commitParameters(s.d, s.renderer);
      const auto coarse = s.image(s.mdl);
      require(std::abs(coarse[0] - medium[0]) < .02f,
          "homogeneous shadow integral clips even an oversized last step");
    }
  }
  anari::release(s.d, light);
  light = anari::newObject<anari::Light>(s.d, "point");
  anari::setParameter(s.d, light, "position", V3{2, 0, 2});
  anari::setParameter(s.d, light, "intensity", 10.f);
  anari::commitParameters(s.d, light);
  anari::setParameterArray1D(s.d, s.world, "light", &light, 1);
  anari::commitParameters(s.d, s.world);
  for (const char *mode : {"interactive", "quality"}) {
    shadowRenderer(mode);
    s.coefficients(V3{0, 0, 0}, V3{0, 0, 0});
    const auto clear = s.image(s.mdl);
    s.coefficients(V3{.5f, .5f, .5f}, V3{0, 0, 0});
    const auto medium = s.image(s.mdl);
    require(clear[0] > .01f, "finite light fixture must be lit");
    const auto tf = s.image(s.tf);
    printf("interior light %s: TF1D=%g MDL=%g\n",
        mode,
        tf[0] / clear[0],
        medium[0] / clear[0]);
    // The point is halfway through the diagonal chord: the remaining
    // sqrt(2) of medium behind it does not attenuate the receiver.
    require(std::abs(tf[0] / clear[0] - std::exp(-.5f * std::sqrt(2.f))) < .02f,
        "shadow interval stops at interior point light");
    require(std::abs(medium[0] - tf[0]) < .02f,
        "MDL uses the same shadow intervals as existing volumes");
    s.coefficients(V3{}, V3{.5f, .5f, .5f});
    const auto pureScatter = s.image(s.mdl);
    require(std::abs(pureScatter[0] - medium[0]) < .02f,
        "pure scattering shadows the receiver just like absorption");
    if (std::string(mode) == "interactive") {
      anari::setParameter(s.d, s.renderer, "volumeSamplingRateShadows", .0001f);
      anari::commitParameters(s.d, s.renderer);
      const auto coarse = s.image(s.tf);
      require(std::abs(coarse[0] - tf[0]) < .02f,
          "even one TF shadow step stops at the light");
      require(std::abs(s.image(s.mdl)[0] - medium[0]) < .02f,
          "even one physical shadow step stops at the light");
    }
  }
  for (auto o : {anari::Object(surface),
           anari::Object(material),
           anari::Object(geometry),
           anari::Object(light)})
    anari::release(s.d, o);
}
} // namespace
int main(int argc, char **)
{
  try {
    Scene s;
    if (argc == 1)
      for (V3 color : {V3{0, 0, 0}, V3{.25f, .5f, 1}, V3{1, 1, 1}}) {
        s.coefficients(V3{1 - color[0], 1 - color[1], 1 - color[2]}, color);
        anari::setParameter(s.d, s.tf, "color", color);
        anari::commitParameters(s.d, s.tf);
        // Hide the environment from the camera for colored media so alpha
        // measures event coverage rather than the opaque white backdrop.
        anari::setParameter(s.d, s.env, "visible", color == V3{});
        anari::commitParameters(s.d, s.env);
        const auto mdl = s.image(s.mdl), tf = s.image(s.tf);
        for (int c = 0; c < 4; ++c) {
          printf("quality channel %d: mdl=%g tf=%g\n", c, mdl[c], tf[c]);
          if (c == 3 || color == V3{})
            require(std::abs(mdl[c] - tf[c]) < .04f,
                "quality coverage/absorption parity");
          if (color != V3{}) {
            const float expected = .63212056f * (c == 3 ? 1.f : color[c]);
            require(std::abs(tf[c] - expected) < .04f,
                "quality TF appearance at unit optical depth");
          }
        }
        if (color == V3{0, 0, 0})
          require(std::abs(mdl[0] - .36787944f) < .04f,
              "analytic unit optical depth");
      }
    anari::setParameter(s.d, s.env, "visible", true);
    anari::commitParameters(s.d, s.env);
    qualityScatterResponse(s);
    s.coefficients(V3{0, 0, 0}, V3{0, 0, 0});
    auto vacuum = s.image(s.mdl);
    require(std::abs(vacuum[0] - 1.f) < .01f, "vacuum preserves environment");
    for (const char *mode : {"interactive", "default"}) {
      s.mode(mode);
      anari::unsetParameter(s.d, s.world, "light");
      anari::commitParameters(s.d, s.world);
      s.coefficients(V3{.75f, .5f, 0}, V3{.25f, .5f, 1});
      anari::setParameter(s.d, s.tf, "color", V3{.25f, .5f, 1});
      anari::commitParameters(s.d, s.tf);
      anari::setParameter(s.d, s.frame, "channel.albedo", ANARI_FLOAT32_VEC3);
      anari::commitParameters(s.d, s.frame);
      const auto mdl = s.image(s.mdl);
      auto albedo = anari::map<V3>(s.d, s.frame, "channel.albedo");
      require(albedo.data, "valid interactive albedo");
      for (int c = 0; c < 3; ++c)
        require(std::abs(albedo.data[128][c] - .63212056f * V3{.25f, .5f, 1}[c])
                < .015f,
            "MDL keeps its scattering albedo AOV without adding it to radiance");
      anari::unmap(s.d, s.frame, "channel.albedo");
      const auto tf = s.image(s.tf);
      for (int c = 0; c < 4; ++c) {
        const float expected =
            c == 3 ? .63212056f : .63212056f * V3{.25f, .5f, 1}[c];
        printf("%s channel %d: mdl=%g tf=%g expected=%g\n",
            mode,
            c,
            mdl[c],
            tf[c],
            expected);
        require(std::abs(tf[c] - expected) < .02f, "interactive TF appearance");
        require(std::abs(mdl[c] - (c == 3 ? expected : 0.f)) < .015f,
            "unlit non-emitting MDL attenuates without albedo glow");
      }
      anari::setParameter(s.d, s.renderer, "volumeSamplingRate", .0001f);
      anari::commitParameters(s.d, s.renderer);
      const auto coarse = s.image(s.mdl);
      require(std::abs(coarse[3] - .63212056f) < .015f,
          "oversized primary step clips to the slab length");
      anari::setParameter(s.d, s.renderer, "volumeSamplingRate", 1.f);
      anari::commitParameters(s.d, s.renderer);
      anari::setParameterArray1D(s.d, s.world, "light", &s.env, 1);
      anari::commitParameters(s.d, s.world);
      const auto lit = s.image(s.mdl);
      // Each channel adds single scattering of the same environment,
      // proportional to its authored scattering coefficient.
      const float transmitted = std::exp(-1.f);
      require(lit[2] > transmitted + .1f, "environment lights the medium");
      for (int c = 0; c < 3; ++c)
        require(std::abs((lit[c] - transmitted)
                    - (lit[2] - transmitted) * V3{.25f, .5f, 1}[c])
                < .015f,
            "environment scatter plus transmitted backdrop");
    }
    shadowCases();
    puts("MDL quality scattering, interactive attenuation and shadows: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
