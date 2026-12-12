// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include "gpu/mdlVolumeProperties.h"
#include "gpu/volumeLightMeasure.h"
using namespace visrtx;
void require(bool ok, const char *why)
{
  if (!ok)
    throw std::runtime_error(why);
}
int main()
{
  try {
    require(validMdlVolumeEmission(vec3(2.f, 0.f, .125f)),
        "independent nonnegative HDR source");
    for (float bad : {-1.f,
             std::numeric_limits<float>::quiet_NaN(),
             std::numeric_limits<float>::infinity()})
      require(!validMdlVolumeEmission(vec3(0.f, bad, 1.f)),
          "invalid source channel");
    glm::mat4 xfm(1.f);
    xfm[0][0] = -2;
    xfm[1][0] = 7;
    xfm[1][1] = 3;
    xfm[2][2] = .5f;
    require(volumeLightMeasure(xfm, vec3(-1), vec3(1)) == 24.,
        "reflected, sheared affine world volume");
    xfm[0][0] = 0;
    require(volumeLightMeasure(xfm, vec3(-1), vec3(1)) == 0.,
        "singular not a candidate");
    require(volumeConnectionScale(2, 24., 4.) == 12.,
        "world volume mixture over distance squared");
    require(volumeConnectionScale(1, 1e-50, 1e-50) == 1.,
        "no near radius clamp or float underflow");
    require(volumeConnectionScale(1, 1., 0.) == 0., "coincident endpoints");
    const auto nearPoint =
        volumeConnectionGeometry(vec3(0.f), vec3(1e-25f, 0, 0));
    require(nearPoint.squared > 0. && nearPoint.squared < 2e-50
            && nearPoint.direction == vec3(1, 0, 0),
        "nearby finite connection survives r squared float underflow");
    require(volumeConnectionGeometry(vec3(1.f), vec3(1.f)).squared == 0.,
        "coincident geometry has no direction");
    glm::mat3x4 inverse(1.f);
    inverse[0][0] = -.25f;
    require(!outsideVolumeBox(inverse, vec3(0), vec3(1), vec3(-4, 0, 1)),
        "closed reflected box grazing corner");
    require(
        outsideVolumeBox(
            inverse, vec3(0), vec3(1), vec3(std::nextafter(-4.f, -5.f), 0, 1)),
        "one ulp outside box retains direct support");
    float t;
    vec3 color;
    auto convert = [&](vec3 a, vec3 s, float m) {
      return makeMdlVolumeProperties(a, s, m, t, color);
    };
    require(convert(vec3(.75f, .5f, 0.f), vec3(.25f, .5f, 1.f), 1.f),
        "colored albedo accepted");
    require(t == 1.f && color == vec3(.25f, .5f, 1.f),
        "scalar extinction and RGB albedo");
    require(
        convert(vec3(0.f), vec3(0.f), 0.f) && t == 0.f && color == vec3(0.f),
        "vacuum");
    for (float scale : {1.f, 1e-20f})
      require(!convert(scale * vec3(1.f, 2.f, 1.f), vec3(0.f), 4.f),
          "chromatic extinction rejected at every scale");
    require(!convert(vec3(-1.f), vec3(2.f), 4.f), "negative coefficient");
    require(
        !convert(vec3(std::numeric_limits<float>::infinity()), vec3(0.f), 4.f),
        "infinite coefficient");
    require(
        !convert(vec3(0.f), vec3(std::numeric_limits<float>::quiet_NaN()), 4.f),
        "NaN coefficient");
    require(!convert(vec3(1.f), vec3(.5f), 1.f), "majorant violation");
    require(!convert(vec3(1.f), vec3(std::ldexp(1.f, -80)), 1.f),
        "tiny positive coefficient cannot hide a bound violation");
    const float oneUlp = std::nextafter(1.f, 2.f);
    require(convert(vec3(1.f, oneUlp, 1.f), vec3(0.f), 2.f),
        "authoring roundoff accepted");
    require(t == oneUlp, "maximum channel bounds the roundoff envelope");
    require(
        !convert(
            vec3(1.f, 1.f + 16.f * std::numeric_limits<float>::epsilon(), 1.f),
            vec3(0.f),
            2.f),
        "chromaticity beyond roundoff rejected");
    puts("MDL scalar properties: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
