// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/ext/visrtx/visrtx_extensions.h>
#include <nanovdb/tools/CreatePrimitives.h>
#include <limits>
#include <string>
#include "VolumeIntervalTestScene.h"

namespace {
using namespace visrtx::volumetest;

int check(Scene &s, const char *label, Vec4 expected)
{
  Vec4 mean{};
  auto image = s.render();
  for (auto p : image.color)
    for (int i = 0; i < 4; ++i)
      mean[i] += p[i] / image.color.size();
  bool ok = true;
  for (int i = 0; i < 4; ++i)
    ok &= std::abs(mean[i] - expected[i]) < .018f;
  printf("%s: (%g %g %g %g) %s\n",
      label,
      mean[0],
      mean[1],
      mean[2],
      mean[3],
      ok ? "ok" : "FAILED");
  return !ok;
}

int testDiscovery(anari::Device d)
{
  const auto *params = static_cast<const ANARIParameter *>(anariGetObjectInfo(
      d, ANARI_VOLUME, "principled", "parameter", ANARI_PARAMETER_LIST));
  bool hasLegacyName = false;
  bool hasDensityField = false;
  for (auto *p = params; p && p->name; ++p) {
    const std::string name(p->name);
    if (name == "value" || name == "densityScale" || name == "albedo")
      hasLegacyName = true;
    if (name == "density.field" && p->type == ANARI_SPATIAL_FIELD)
      hasDensityField = true;
  }
  const auto *scale = static_cast<const float *>(anariGetParameterInfo(d,
      ANARI_VOLUME,
      "principled",
      "density",
      ANARI_FLOAT32,
      "default",
      ANARI_FLOAT32));
  const auto *albedo = static_cast<const float *>(anariGetParameterInfo(d,
      ANARI_VOLUME,
      "principled",
      "scattering",
      ANARI_FLOAT32_VEC3,
      "default",
      ANARI_FLOAT32_VEC3));
  const auto *g = static_cast<const float *>(anariGetParameterInfo(d,
      ANARI_VOLUME,
      "principled",
      "anisotropy",
      ANARI_FLOAT32,
      "default",
      ANARI_FLOAT32));
  const bool ok = g && *g == 0.f
      && visrtx::getObjectExtensions(d, ANARI_DEVICE, nullptr)
             .VISRTX_VOLUME_PRINCIPLED
      && visrtx::getObjectExtensions(d, ANARI_VOLUME, "principled")
             .VISRTX_VOLUME_PRINCIPLED
      && !visrtx::getObjectExtensions(d, ANARI_VOLUME, "transferFunction1D")
              .VISRTX_VOLUME_PRINCIPLED
      && visrtxListHasExtension(
          anariGetObjectSubtypes(d, ANARI_VOLUME), "principled")
      && !hasLegacyName && hasDensityField && scale && *scale == 1.f && albedo && albedo[0] == 1.f
      && albedo[1] == 1.f && albedo[2] == 1.f;
  printf("principled discovery: %s\n", ok ? "ok" : "FAILED");
  return !ok;
}

int testTransport(anari::Device d)
{
  Scene s(d, "quality", {64, 64}, "principled");
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, s.renderer, "pixelSamples", 4);
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(d, s.renderer);
  // rho=.5, L=4: 1 - exp(-2). No light, no radiance (even white albedo).
  int failures = check(s, "dark slab", {0, 0, 0, .864665f});
  auto light = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner lightOwner(d, light);
  anari::setParameter(d, light, "irradiance", 12.566371f);
  anari::setParameter(d, light, "direction", Vec3{0, 0, -1});
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, s.world, "light", &light, 1);
  anari::commitParameters(d, s.world);
  // Opposite-side collimated illumination: T(camera,x)*T(x,light)=exp(-2)
  // everywhere in the slab. Single-scatter radiance = albedo * 2 * exp(-2).
  failures += check(s, "lit white", {.270671f, .270671f, .270671f, .864665f});
  anari::setParameter(d, s.volume, "scattering", Vec3{1, .5f, 0});
  anari::commitParameters(d, s.volume);
  failures += check(s, "lit tinted", {.270671f, .135335f, 0, .864665f});

  anari::unsetParameter(d, s.world, "light");
  anari::commitParameters(d, s.world);
  anari::setParameter(d, s.renderer, "background", Vec4{1, 1, 1, 1});
  anari::commitParameters(d, s.renderer);
  auto transmission = [&](const char *label, float t) {
    failures += check(s, label, {t, t, t, 1});
  };
  auto scale = [&](float v) {
    anari::setParameter(d, s.volume, "density", v);
    anari::commitParameters(d, s.volume);
  };
  transmission("Beer transmission", .135335f);
  scale(.5f);
  transmission("scale edit", .367879f);
  s.fieldBounds(FULL, &CROP);
  transmission("cropped slab", .606531f);
  constexpr Mat4 xfm{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1};
  anariSetParameter(d, s.instance, "transform", ANARI_FLOAT32_MAT4, xfm.data());
  anari::commitParameters(d, s.instance);
  transmission("world distance", .367879f);
  anari::setParameter(d, s.volume, "visible", false);
  anari::commitParameters(d, s.volume);
  transmission("hidden", 1);
  anari::unsetParameter(d, s.volume, "visible");
  scale(-1.f);
  transmission("invalid scale", 1);
  scale(.5f);
  anari::setParameter(d, s.volume, "scattering", Vec3{1.1f, 1, 1});
  anari::commitParameters(d, s.volume);
  transmission("invalid albedo", 1);
  anari::unsetParameter(d, s.volume, "scattering");
  anari::commitParameters(d, s.volume);
  transmission("restored volume", .367879f);
  anari::unsetParameter(d, s.volume, "density.field");
  anari::commitParameters(d, s.volume);
  transmission("missing field", 1);
  anari::setParameter(d, s.volume, "density.field", s.field);
  scale(0);
  transmission("zero scale", 1);
  auto checkValidity = [&](const char *label, bool expected) {
    bool valid = false;
    const bool ok = anari::getProperty(d, s.volume, "valid", valid, ANARI_WAIT)
        && valid == expected;
    printf("%s: valid=%d %s\n", label, int(valid), ok ? "ok" : "FAILED");
    failures += !ok;
  };
  // The largest finite scale can produce subnormal (or zero under GPU FTZ)
  // free-flight steps. Diagnose that unsupported regime, not a valid vacuum.
  scale(std::numeric_limits<float>::max());
  checkValidity("unrepresentable free flight", false);
  scale(.5f);

  auto data = anari::newArray3D(d, ANARI_FLOAT32, 33, 33, 33);
  const ObjectOwner dataOwner(d, data);
  anari::setParameter(d, s.field, "data", data);
  anari::setParameter(d, s.field, "filter", "nearest");
  anari::commitParameters(d, s.field);
  for (float value : {-1.f, 0.f, std::numeric_limits<float>::infinity()}) {
    {
      const ArrayMapping<float> map(d, data);
      std::fill_n(map.data(), 33 * 33 * 33, value);
    }
    transmission("vacuum density edit", 1.f);
    checkValidity("vacuum is not a failed majorant", true);
  }
  {
    const ArrayMapping<float> map(d, data);
    // Alternate along the ray: every macrocell has finite density 1 and
    // nonfinite probes. Nearest filtering makes exactly half the ROI vacuum.
    for (int z = 0; z < 33; ++z)
      std::fill_n(map.data() + z * 33 * 33,
          33 * 33,
          z % 2 ? std::numeric_limits<float>::infinity() : 1.f);
  }
  // Scale .5 * world length 4 * finite fraction .5: T = exp(-1).
  transmission("mixed finite/+inf density", .367879f);
  checkValidity("mixed samples have a finite majorant", true);
  {
    const ArrayMapping<float> map(d, data);
    std::fill_n(map.data(), 33 * 33 * 33, 1.f);
  }
  transmission("finite density restored", .135335f);
  checkValidity("restored finite samples", true);
  // Unit maximum field value: the scale is the tracking rate itself.
  constexpr float limit = 0x1p102f;
  scale(std::nextafter(limit, std::numeric_limits<float>::max()));
  checkValidity("just above tracking limit", false);
  scale(limit);
  checkValidity("inclusive tracking limit", true);
  scale(.5f);

  // Same sampler and data format family as a sparse Disney cloud; the ROI
  // lies entirely in the unit-density interior for an analytic reference.
  auto grid = nanovdb::tools::createFogVolumeBox<nanovdb::Fp16>(
      4., 4., 4., nanovdb::Vec3d(0, 0, 2.5), 1. / 16);
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner fieldOwner(d, field);
  anari::setParameterArray1D(d,
      field,
      "data",
      static_cast<const uint8_t *>(grid.data()),
      grid.bufferSize());
  constexpr Box3 roi{Vec3{-1, -1, 2}, Vec3{1, 1, 3}};
  anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
  anari::commitParameters(d, field);
  anari::setParameter(d, s.volume, "density.field", field);
  anari::commitParameters(d, s.volume);
  transmission("NanoVDB interior", .367879f);
  // Nonuniform axis: index-space bins do not line up with physical cells.
  // The filled upper half of the nodes starts at z=2.125, not z=2.5.
  auto rect = anari::newObject<anari::SpatialField>(d, "structuredRectilinear");
  const ObjectOwner rectOwner(d, rect);
  const std::array<float, 2> xy{-1, 1};
  std::array<float, 33> z{};
  std::array<float, 2 * 2 * 33> values{};
  for (int i = 0; i < 33; ++i) {
    z[i] = 2.f + (i <= 16 ? .125f * i / 16 : .125f + .875f * (i - 16) / 16);
    std::fill_n(values.data() + 4 * i, 4, i >= 16 ? 1.f : 0.f);
  }
  anari::setParameterArray3D(d, rect, "data", values.data(), 2, 2, 33);
  anari::setParameterArray1D(d, rect, "coordsX", xy.data(), 2);
  anari::setParameterArray1D(d, rect, "coordsY", xy.data(), 2);
  anari::setParameterArray1D(d, rect, "coordsZ", z.data(), 33);
  anari::commitParameters(d, rect);
  anari::setParameter(d, s.volume, "density.field", rect);
  anari::commitParameters(d, s.volume);
  // tau = density .5 * world scale 2 * (.875 + .125/32).
  transmission("rectilinear density ramp", .41524f);
  // The volume caches this field's global maximum. Editing only the field
  // must refresh the maximum: reusing 1 would undercount real collisions.
  for (float &v : values)
    v *= 2.f;
  anari::setParameterArray3D(d, rect, "data", values.data(), 2, 2, 33);
  anari::commitParameters(d, rect);
  transmission("rectilinear global bound edit", .17242f);
  return failures;
}

void bias(Scene &s, float g)
{
  anari::setParameter(s.d, s.volume, "anisotropy", g);
  anari::commitParameters(s.d, s.volume);
}

int testDirectPhase(anari::Device d, const char *renderer)
{
  Scene s(d, renderer, {64, 64}, "principled");
  anari::setParameter(d, s.renderer, "maxRayDepth", 1);
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, s.renderer, "pixelSamples", 64);
  anari::commitParameters(d, s.renderer);
  anari::setParameter(d, s.volume, "density", .5f);
  bias(s, .5f);
  auto light = anari::newObject<anari::Light>(d, "directional");
  const ObjectOwner owner(d, light);
  anari::setParameter(d, light, "irradiance", 12.566371f);
  anari::setParameter(d, light, "direction", Vec3{0, 0, -1});
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, s.world, "light", &light, 1);
  anari::commitParameters(d, s.world);
  // Optical thickness one. Backlit: T_camera*T_shadow = exp(-1)
  // everywhere; 4*pi*HG(.5,1) = 6. Frontlit: integrate exp(-2*x).
  auto slab = [&](const char *label, float L) {
    return check(s, label, {L, L, L, .632121f});
  };
  int failures = slab("forward HG", 2.207277f);
  bias(s, 0.f);
  failures += slab("isotropic", .367879f);
  bias(s, 1.5f);
  failures += slab("invalid bias keeps isotropic medium", .367879f);
  bias(s, .5f);
  anari::setParameter(d, light, "direction", Vec3{0, 0, 1});
  anari::commitParameters(d, light);
  failures += slab("backward HG", .096074f);
  return failures;
}

int testContinuation(anari::Device d)
{
  Scene s(d, "quality", {64, 64}, "principled");
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, s.renderer, "pixelSamples", 4);
  anari::setParameter(d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(d, s.renderer);
  VolumeInstance back(d);
  back.fieldBounds({Vec3{-2, -2, -2}, Vec3{2, 2, -1}}, nullptr);
  anari::setParameter(d, back.volume, "color", Vec3{1, 0, 0});
  anari::setParameter(d, back.volume, "opacity", 1.f);
  anari::commitParameters(d, back.volume);
  constexpr Mat4 wide{100, 0, 0, 0, 0, 100, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  anariSetParameter(
      d, back.instance, "transform", ANARI_FLOAT32_MAT4, wide.data());
  anari::commitParameters(d, back.instance);
  const std::array<anari::Instance, 2> instances{s.instance, back.instance};
  anari::setParameterArray1D(d, s.world, "instance", instances.data(), 2);
  anari::commitParameters(d, s.world);
  // No lights. Only a backwards continuation can reach the red TF slab.
  auto red = [&](float g) {
    bias(s, g);
    const auto image = s.render();
    double mean = 0.;
    for (auto p : image.color) {
      if (p[1] != 0 || p[2] != 0)
        return -1.;
      mean += p[0] / image.color.size();
    }
    return mean;
  };
  const double iso = red(0.f), forward = red(.65f), backScatter = red(-.65f);
  printf("continuation to rear TF slab: forward=%g iso=%g backward=%g\n",
      forward,
      iso,
      backScatter);
  return !(forward > 0. && iso > 2. * forward && backScatter > 2. * iso);
}

int testPreview(anari::Device d)
{
  Scene s(d, "interactive", {32, 32}, "principled");
  anari::setParameter(d, s.renderer, "pixelSamples", 2);
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, s.renderer, "background", Vec4{0, 0, 1, 1});
  anari::commitParameters(d, s.renderer);
  return check(
      s, "unlit preview attenuates without self-lighting", {0, 0, .135335f, 1});
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner deviceOwner(d, d);
  int failures = testDiscovery(d);
  failures += testTransport(d);
  failures += testDirectPhase(d, "quality");
  failures += testContinuation(d);
  failures += testPreview(d);
  failures += testDirectPhase(d, "interactive");
  return failures ? 1 : 0;
}
