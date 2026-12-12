// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"
namespace {
void source(Scene &s, const std::string &expression)
{
  const std::string code =
      "mdl 1.8; import ::state::*; export material main() = material(volume:material_volume(absorption_coefficient:color("
      + expression + ")));";
  anari::setParameter(s.d, s.material, "source", code.c_str());
  anari::commitParameters(s.d, s.material);
}
void check(Scene &s, float opticalDepth, bool direct = true)
{
  const auto c = direct ? s.image(s.mdl) : s.renderImage();
  require(std::abs(c[0] - std::exp(-opticalDepth)) < .015f,
      "volume state optical depth");
}
} // namespace
int main()
{
  try {
    Scene s;
    s.mode("interactive");
    source(s, "0.25+0.1*state::position().z");
    check(s, .5f);
    auto group = anari::newObject<anari::Group>(s.d);
    auto instance = anari::newObject<anari::Instance>(s.d, "transform");
    anari::setParameterArray1D(s.d, group, "volume", &s.mdl, 1);
    anari::commitParameters(s.d, group);
    anari::setParameter(s.d, instance, "group", group);
    const std::array<float, 16> matrix{
        2, 0, 0, 0, 0, .5f, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1};
    anariSetParameter(
        s.d, instance, "transform", ANARI_FLOAT32_MAT4, matrix.data());
    anari::commitParameters(s.d, instance);
    anari::unsetParameter(s.d, s.world, "volume");
    anari::setParameterArray1D(s.d, s.world, "instance", &instance, 1);
    anari::commitParameters(s.d, s.world);
    check(s, 1.5f, false); // World z=4..6, mean extinction .75.
    anari::setParameter(s.d, s.camera, "far", 5.f);
    anari::commitParameters(s.d, s.camera);
    check(s, .7f, false); // Far clipping leaves world z=4..5.
    anari::unsetParameter(s.d, s.camera, "far");
    anari::setParameter(s.d, s.camera, "position", V3{0, 0, 5});
    anari::commitParameters(s.d, s.camera);
    check(s, .8f, false); // Start inside: remaining world z=5..6.
    anari::setParameter(s.d, s.camera, "position", V3{0, 0, 0});
    anari::commitParameters(s.d, s.camera);
    // Object z stays in [2,3]. With z scale 2, mean world z is 5;
    // translating the instance by +1 changes only the world term to 6.
    anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.8;
import ::df::*; import ::state::*;
export material main() = let {
  float z = state::position().z;
  float zo = state::transform_point(state::coordinate_internal, state::coordinate_object, state::position()).z;
  float zw = state::transform_point(state::coordinate_internal, state::coordinate_world, state::position()).z;
} in material(surface: material_surface(emission: material_emission(emission: df::diffuse_edf(),
              intensity: color(3.14159265 * (0.05*z + 0.1*zo)))),
              volume: material_volume(absorption_coefficient: color(0.1*zo + 0.05*zw)));
)mdl");
    anari::commitParameters(s.d, s.material);
    check(s, 1.f, false); // 2 * (0.1 * 2.5 + 0.05 * 5)
    auto translated = matrix;
    translated[14] = 1.f;
    anariSetParameter(
        s.d, instance, "transform", ANARI_FLOAT32_MAT4, translated.data());
    anari::commitParameters(s.d, instance);
    check(s, 1.1f, false); // 2 * (0.1 * 2.5 + 0.05 * 6)
    // Same material and instance, now also shading a quad behind the slab.
    // Surface state::position() is world-space (z=9), explicit object z=4.
    auto quad = anari::newObject<anari::Geometry>(s.d, "quad");
    auto surface = anari::newObject<anari::Surface>(s.d);
    const V3 vertices[] = {{-1, -1, 4}, {-1, 1, 4}, {1, 1, 4}, {1, -1, 4}};
    anari::setParameterArray1D(s.d, quad, "vertex.position", vertices, 4);
    anari::commitParameters(s.d, quad);
    anari::setParameter(s.d, surface, "geometry", quad);
    anari::setParameter(s.d, surface, "material", s.material);
    anari::commitParameters(s.d, surface);
    anari::setParameterArray1D(s.d, group, "surface", &surface, 1);
    anari::commitParameters(s.d, group);
    require(std::abs(s.renderImage()[0] - .85f * std::exp(-1.1f)) < .015f,
        "world-space surface emission through object-space medium");
    anari::release(s.d, surface);
    anari::release(s.d, quad);
    anari::unsetParameter(s.d, s.world, "instance");
    anari::commitParameters(s.d, s.world);
    anari::release(s.d, instance);
    anari::release(s.d, group);
    source(s, "state::animation_time()");
    anari::setParameter(s.d, s.frame, "mdl.animationTime", .25f);
    anari::commitParameters(s.d, s.frame);
    check(s, .25f);
    anari::setParameter(s.d, s.frame, "mdl.animationTime", .5f);
    anari::commitParameters(s.d, s.frame);
    check(s, .5f);
    source(s, "float(state::object_id())/34.0");
    check(s, .5f);
    for (const char *expr :
        {"state::texture_coordinate(0).x", "state::direction().x"}) {
      source(s, expr);
      s.errors = 0;
      s.select(s.mdl);
      anari::render(s.d, s.frame);
      anari::wait(s.d, s.frame);
      require(s.errors > 0, "unsupported volume state must reject");
    }
    // Dropping a surface-dependent bias must not make a surface-dependent
    // coefficient legal. The retried bundle goes through ordinary validation.
    anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::df::*; import ::state::*;
export material main() = material(volume: material_volume(
  scattering: df::anisotropic_vdf(state::texture_coordinate(0).x),
  absorption_coefficient: color(state::texture_coordinate(0).y)));)mdl");
    anari::commitParameters(s.d, s.material);
    bool valid = true;
    s.errors = 0;
    require(anari::getProperty(s.d, s.mdl, "valid", valid, ANARI_WAIT) && !valid
            && s.errors > 0
            && s.message.find("unsupported MDL volume state")
                != std::string::npos,
        "isotropic fallback must diagnose an invalid coefficient");
    // A capacity check on an unchanged source must not clear a real
    // compilation/validation error just because the binding fits.
    anari::commitParameters(s.d, s.material);
    require(
        anari::getProperty(s.d, s.mdl, "valid", valid, ANARI_WAIT) && !valid,
        "material-only recommit cleared unsupported volume state");
    puts("MDL volume state and clipped transforms: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
