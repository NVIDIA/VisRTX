// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"

namespace {

void textureBackedSpatialField()
{
  Scene s;
  auto field =
      anari::newObject<anari::SpatialField>(s.d, "structuredRectilinear");
  const std::array<float, 3> x{0, 2, 5};
  const std::array<float, 2> y{-1, 1}, z{2, 3};
  const std::array<float, 12> values{
      0, .5f, 1, 0, .5f, 1, 0, .5f, 1, 0, .5f, 1};
  anari::setParameterArray1D(s.d, field, "coordsX", x.data(), x.size());
  anari::setParameterArray1D(s.d, field, "coordsY", y.data(), y.size());
  anari::setParameterArray1D(s.d, field, "coordsZ", z.data(), z.size());
  anari::setParameterArray3D(s.d, field, "data", values.data(), 3, 2, 2);
  anari::commitParameters(s.d, field);

  auto sampler = anari::newObject<anari::Sampler>(s.d, "spatialField");
  anari::setAndReleaseParameter(s.d, sampler, "field", field);
  anari::setParameter(s.d, sampler, "inOffset", V4{.25f, 0, 0, 0});
  anari::commitParameters(s.d, sampler);
  auto image = anari::newObject<anari::Sampler>(s.d, "image3D");
  // A nonconstant image pins normalized wrapping and linear interpolation at
  // (.5,.5,.5), where the expected red channel is .25.
  const std::array<V3, 8> texels{V3{0, 0, 0},
      V3{.5f, 0, 0},
      V3{0, 0, 0},
      V3{.5f, 0, 0},
      V3{0, 0, 0},
      V3{.5f, 0, 0},
      V3{0, 0, 0},
      V3{.5f, 0, 0}};
  anari::setParameterArray3D(s.d, image, "image", texels.data(), 2, 2, 2);
  anari::commitParameters(s.d, image);
  anari::setParameter(s.d, s.material, "source", R"mdl(
mdl 1.8;
import ::state::*;
import ::tex::*;
export material main(uniform texture_3d grid=texture_3d(),
                     uniform texture_3d image=texture_3d(),
                     uniform float probe=0.0) = let {
  float3 p = state::transform_point(state::coordinate_internal,
      state::coordinate_object, state::position());
  float left = tex::lookup_float(grid, p+float3(0.75,0,0));
  float right = float3(tex::lookup_color(grid, p+float3(3.25,0,0))).x;
  float outside = tex::lookup_float(grid, p+float3(6,0,0));
  float texel = float3(tex::lookup_color(image,float3(0.5))).x;
  float sigma = probe == 1.0 ? left : probe == 2.0 ? right
      : probe == 3.0 ? outside : probe == 4.0 ? texel
      : left+2.0*right+outside+texel;
} in material(volume:material_volume(absorption_coefficient:color(sigma)));
)mdl");
  anari::setParameter(s.d, s.material, "grid", sampler);
  anari::setParameter(s.d, s.material, "image", image);
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 3.f);
  anari::commitParameters(s.d, s.mdl);
  const auto group = anari::newObject<anari::Group>(s.d);
  const auto instance = anari::newObject<anari::Instance>(s.d, "transform");
  anari::setParameterArray1D(s.d, group, "volume", &s.mdl, 1);
  anari::commitParameters(s.d, group);
  anari::setAndReleaseParameter(s.d, instance, "group", group);
  const std::array<float, 16> xf{
      2, 0, 0, 0, 0, 1.5f, 0, 0, 0, 0, .5f, 0, 4, 0, 2, 1};
  anariSetParameter(s.d, instance, "transform", ANARI_FLOAT32_MAT4, xf.data());
  anari::commitParameters(s.d, instance);
  anari::setParameterArray1D(s.d, s.world, "instance", &instance, 1);
  anari::release(s.d, instance);
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.camera, "position", V3{4, 0, 0});
  anari::commitParameters(s.d, s.camera);
  auto expect = [&](float tau, float tolerance, const char *why) {
    const float actual = s.renderImage()[0];
    const float expected = std::exp(-tau);
    if (std::abs(actual - expected) >= tolerance)
      fprintf(stderr, "%s: got %.6f expected %.6f\n", why, actual, expected);
    require(std::abs(actual - expected) < tolerance, why);
  };
  s.mode("interactive");
  const std::array<float, 4> depths{.125f, .375f, 0.f, .125f};
  const char *labels[] = {"left filtered scalar",
      "right filtered color",
      "out-of-domain field texture",
      "normalized image texture"};
  for (int i = 0; i < 4; ++i) {
    anari::setParameter(s.d, s.material, "probe", float(i + 1));
    anari::commitParameters(s.d, s.material);
    expect(depths[i], .02f, labels[i]);
  }
  anari::setParameter(s.d, s.material, "probe", 0.f);
  anari::commitParameters(s.d, s.material);
  for (const char *mode : {"interactive", "quality"}) {
    s.mode(mode);
    expect(1.f,
        .03f,
        "two displaced field lookups and a normalized image3D lookup");
  }
  s.mode("interactive");
  // Changing a resource must not disturb the other texture slot.
  anari::unsetParameter(s.d, s.material, "grid");
  anari::commitParameters(s.d, s.material);
  expect(.125f, .02f, "unset field texture leaves normalized image bound");
  anari::setParameter(s.d, s.material, "grid", sampler);
  anari::commitParameters(s.d, s.material);
  expect(1.f, .02f, "rebound field texture resumes displaced lookup");
  anari::release(s.d, image);
  anari::release(s.d, sampler);
}
} // namespace

int main()
{
  try {
    textureBackedSpatialField();
    puts("MDL filtered spatial-field sampler passed");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
