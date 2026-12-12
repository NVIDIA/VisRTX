// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"

namespace {
// The unit slab has collisions only in its rear half: tau = .5 * .2 = .1.
// Sampling bias at entry, or at the independent emission probe, sees -bias
// instead of +bias. The camera looks along +Z.
void source(Scene &s, const char *phase)
{
  const auto code = std::string(R"mdl(mdl 1.10;
import ::df::*;
import ::scene::*;
import ::state::*;
export material main(uniform float bias=.5) = material(volume:material_volume(
  scattering_coefficient:color(state::position().z > 2.5 ? .2 : 0.),
  scattering:)mdl")
      + phase + "));";
  anari::setParameter(s.d, s.material, "source", code.c_str());
  anari::commitParameters(s.d, s.material);
}

void near(const char *label, float actual, float expected)
{
  printf("%s: %g (expected %g)\n", label, actual, expected);
  require(std::abs(actual - expected) < .05f * expected, label);
}

void direct(Scene &s)
{
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, light, "irradiance", 12.5663706f);
  anari::setParameter(s.d, light, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, light);
  anari::setParameterArray1D(s.d, s.world, "light", &light, 1);
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(s.d, s.renderer);
  // Backlit slab: camera + light paths always traverse its full thickness.
  const float iso = .1f * std::exp(-.1f);
  source(s, "vdf()");
  near("default VDF", s.image(s.mdl)[0], iso);
  source(s, R"mdl(df::normalized_mix(df::vdf_component[](
    df::vdf_component(.3, df::anisotropic_vdf(.8)),
    df::vdf_component(.7, df::anisotropic_vdf(.6)))))mdl");
  near("compound VDF retains isotropic medium", s.image(s.mdl)[0], iso);
  // A supported root alone isn't enough: surface texture coordinates are
  // not available in volume state. Don't reject otherwise usable transport.
  source(s, "df::anisotropic_vdf(state::texture_coordinate(0).x)");
  near("unsupported bias retains isotropic medium", s.image(s.mdl)[0], iso);
  source(s, "df::anisotropic_vdf(state::position().z > 2.5 ? bias : -bias)");
  near("forward scattering", s.image(s.mdl)[0], 6.f * iso);
  anari::setParameter(s.d, light, "direction", V3{0, 0, 1});
  anari::commitParameters(s.d, light);
  // Light on camera side: both paths traverse the same partial thickness.
  const float front = -.5f * std::expm1(-.2f);
  near("back scattering", s.image(s.mdl)[0], (2.f / 9.f) * front);
  anari::setParameter(s.d, s.material, "bias", -.5f);
  anari::commitParameters(s.d, s.material);
  near("negative bias on recommit", s.image(s.mdl)[0], 6.f * front);
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  // Scaling a light instance changes the length of its transformed direction,
  // not its angle. Compare against the same light/visibility with zero bias.
  auto group = anari::newObject<anari::Group>(s.d);
  auto instance = anari::newObject<anari::Instance>(s.d, "transform");
  anari::setParameterArray1D(s.d, group, "light", &light, 1);
  anari::commitParameters(s.d, group);
  anari::setParameter(s.d, instance, "group", group);
  const float scale[16] = {
      .5f, 0, 0, 0, 0, .5f, 0, 0, 0, 0, .5f, 0, 0, 0, 0, 1};
  anariSetParameter(s.d, instance, "transform", ANARI_FLOAT32_MAT4, scale);
  anari::commitParameters(s.d, instance);
  anari::setParameterArray1D(s.d, s.world, "instance", &instance, 1);
  anari::commitParameters(s.d, s.world);
  // A varying bias that reads only the bound field. Density rises from 0
  // to 1 along Z; at real collisions in the back half it exceeds .5.
  std::array<float, 2 * 2 * 257> data;
  for (int i = 0; i < 257; ++i)
    std::fill_n(data.begin() + 4 * i, 4, i / 256.f);
  anari::setParameterArray3D(s.d, s.field, "data", data.data(), 2, 2, 257);
  anari::commitParameters(s.d, s.field);
  source(s,
      R"mdl(df::anisotropic_vdf(scene::data_lookup_float("density", 0.) > .5 ? bias : -bias))mdl");
  anari::setParameter(s.d, s.material, "bias", 0.f);
  anari::commitParameters(s.d, s.material);
  const auto control = s.image(s.mdl);
  require(control[0] > 0.f, "scaled isotropic control");
  anari::setParameter(s.d, s.material, "bias", -.5f);
  anari::commitParameters(s.d, s.material);
  near("field bias with scaled directional light",
      s.image(s.mdl)[0],
      6.f * control[0]);
  anari::unsetParameter(s.d, s.world, "instance");
  anari::commitParameters(s.d, s.world);
  anari::release(s.d, instance);
  anari::release(s.d, group);
  anari::release(s.d, light);
}

void indirect(Scene &s)
{
  // No NEE. Only a continuation that turns back past the camera can reach
  // this clear area of emitting medium. Positive g favors continuing +Z.
  auto emitter = anari::newObject<anari::Volume>(s.d, "mdl");
  auto mat = anari::newObject<anari::Material>(s.d, "mdl");
  anari::setParameter(s.d, mat, "sourceType", "code");
  anari::setParameter(s.d, mat, "source", R"mdl(mdl 1.10;
export material main() = material(volume:material_volume(emission_intensity:color(1)));)mdl");
  anari::commitParameters(s.d, mat);
  anari::setParameter(s.d, emitter, "material", mat);
  const float box[6] = {-2, -2, -2, 2, 2, -1};
  anariSetParameter(s.d, emitter, "extent", ANARI_FLOAT32_BOX3, box);
  anari::setParameter(s.d, emitter, "extinctionMajorant", 0.f);
  anari::commitParameters(s.d, emitter);
  const anari::Volume volumes[] = {s.mdl, emitter};
  anari::setParameterArray1D(s.d, s.world, "volume", volumes, 2);
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(s.d, s.renderer);
  source(s, "df::anisotropic_vdf(state::position().z > 2.5 ? bias : -bias)");
  auto render = [&](float g) {
    anari::setParameter(s.d, s.material, "bias", g);
    anari::commitParameters(s.d, s.material);
    return s.renderImage()[0];
  };
  const float forward = render(.65f), isotropic = render(0.f),
              back = render(-.65f);
  printf("continuation: forward=%g isotropic=%g backward=%g\n",
      forward,
      isotropic,
      back);
  require(forward > 0.f && isotropic > 3.f * forward && back > 3.f * isotropic,
      "reciprocal continuation toward rear emitter");
  anari::release(s.d, emitter);
  anari::release(s.d, mat);
}
} // namespace

int main()
{
  try {
    Scene s;
    anari::setParameter(s.d, s.renderer, "pixelSamples", 1024);
    anari::commitParameters(s.d, s.renderer);
    anari::setParameter(s.d, s.mdl, "extinctionMajorant", .2f);
    anari::commitParameters(s.d, s.mdl);
    anari::unsetParameter(s.d, s.world, "light");
    anari::commitParameters(s.d, s.world);
    direct(s);
    indirect(s);
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
