// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <nanovdb/tools/CreatePrimitives.h>
#include <fstream>
#include <iterator>
#include <tuple>
#include "MdlVolumeTestScene.h"
namespace {
void source(Scene &s, const std::string &expr)
{
  const std::string code =
      "mdl 1.8; import ::scene::*; import ::state::*; export material main() = material(volume:material_volume(absorption_coefficient:color("
      + expr + ")));";
  anari::setParameter(s.d, s.material, "sourceType", "code");
  anari::setParameter(s.d, s.material, "source", code.c_str());
  anari::commitParameters(s.d, s.material);
}
void check(Scene &s, float opticalDepth)
{
  const auto result = s.image(s.mdl);
  require(std::abs(result[0] - std::exp(-opticalDepth)) < .01f,
      "field lookup optical depth");
}
void checkBackend(Scene &s, anari::SpatialField field)
{
  anari::setParameter(s.d, s.mdl, "value", field);
  anari::commitParameters(s.d, s.mdl);
  for (const char *mode : {"interactive", "quality"}) {
    s.mode(mode);
    const float tolerance = std::string(mode) == "quality" ? .04f : .02f;
    const auto initial = s.image(s.mdl);
    require(std::abs(initial[0] - .60653066f) < tolerance,
        "field backend without TF opacity bounds");
    anari::setParameter(s.d, s.tf, "value", field);
    for (float opacity : {0.f, .8f}) {
      anari::setParameter(s.d, s.tf, "opacity", opacity);
      anari::commitParameters(s.d, s.tf);
      const auto shared = s.image(s.mdl);
      require(std::abs(shared[0] - .60653066f) < tolerance,
          "MDL classification independent of shared TF bounds");
    }
  }
}
template <typename T>
void nanoBackend(Scene &s)
{
  auto grid = nanovdb::tools::createFogVolumeBox<T>(
      4., 4., 4., nanovdb::Vec3d(0, 0, 2.5), 1. / 32);
  auto field = anari::newObject<anari::SpatialField>(s.d, "nanovdb");
  anari::setParameterArray1D(s.d,
      field,
      "data",
      static_cast<const uint8_t *>(grid.data()),
      grid.bufferSize());
  const std::array<V3, 2> roi{V3{-.5f, -.5f, 2}, V3{.5f, .5f, 3}};
  anariSetParameter(s.d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
  anari::commitParameters(s.d, field);
  checkBackend(s, field);

  // The primary is still a regular grid; NanoVDB supplies only the named
  // auxiliary value, through the shared point-sampling callable.
  source(s, R"(0.5*scene::data_lookup_float("fuel",0.0))");
  anari::setParameter(s.d, s.mdl, "value", s.field);
  anari::setParameter(s.d, s.mdl, "sceneData.fuel", field);
  anari::commitParameters(s.d, s.mdl);
  s.mode("interactive");
  const auto auxiliary = s.image(s.mdl);
  require(std::abs(auxiliary[0] - .60653066f) < .02f,
      "NanoVDB auxiliary field optical depth");
  anari::unsetParameter(s.d, s.mdl, "sceneData.fuel");
  anari::commitParameters(s.d, s.mdl);
  check(s, 0.f);
  source(s, "0.5*scene::data_lookup_float(\"density\",1.5)");
  anari::release(s.d, field);
}
void backendFixtures()
{
  Scene s;
  source(s, "0.5*scene::data_lookup_float(\"density\",1.5)");
  const std::array<float, 2 * 2 * 257> ones = [] {
    std::array<float, 2 * 2 * 257> a;
    a.fill(1.f);
    return a;
  }();
  auto regular =
      anari::newObject<anari::SpatialField>(s.d, "structuredRegular");
  anari::setParameterArray3D(s.d, regular, "data", ones.data(), 2, 2, 257);
  anari::setParameter(s.d, regular, "origin", V3{-1, -1, 2});
  anari::setParameter(s.d, regular, "spacing", V3{2, 2, 1.f / 256});
  anari::commitParameters(s.d, regular);
  checkBackend(s, regular);
  anari::release(s.d, regular);
  auto field =
      anari::newObject<anari::SpatialField>(s.d, "structuredRectilinear");
  const std::array<float, 2> xy{-1, 1};
  std::array<float, 17> z;
  for (unsigned i = 0; i < 17; ++i) {
    const float u = float(i) / 16;
    z[i] = 2 + .5f * u + .5f * u * u;
  }
  std::array<float, 2 * 2 * 17> values;
  values.fill(1.f);
  anari::setParameterArray3D(s.d, field, "data", values.data(), 2, 2, 17);
  anari::setParameterArray1D(s.d, field, "coordsX", xy.data(), 2);
  anari::setParameterArray1D(s.d, field, "coordsY", xy.data(), 2);
  anari::setParameterArray1D(s.d, field, "coordsZ", z.data(), z.size());
  anari::commitParameters(s.d, field);
  checkBackend(s, field);
  anari::release(s.d, field);
  nanoBackend<float>(s);
  nanoBackend<nanovdb::Fp16>(s);
}

void namedAuxiliaryFields()
{
  Scene s;
  auto setRegular = [&](anari::SpatialField field, float value) {
    std::array<float, 2 * 2 * 257> values;
    values.fill(value);
    anari::setParameterArray3D(s.d, field, "data", values.data(), 2, 2, 257);
    anari::setParameter(s.d, field, "origin", V3{-1, -1, 2});
    anari::setParameter(s.d, field, "spacing", V3{2, 2, 1.f / 256});
    anari::commitParameters(s.d, field);
  };
  const auto temperature =
      anari::newObject<anari::SpatialField>(s.d, "structuredRegular");
  const auto fuel =
      anari::newObject<anari::SpatialField>(s.d, "structuredRectilinear");
  setRegular(s.field, .5f);
  setRegular(temperature, .25f);
  const std::array<float, 2> xy{-1, 1};
  const std::array<float, 3> z{2, 2.25f, 3};
  std::array<float, 12> fuelValues;
  fuelValues.fill(.125f);
  anari::setParameterArray1D(s.d, fuel, "coordsX", xy.data(), xy.size());
  anari::setParameterArray1D(s.d, fuel, "coordsY", xy.data(), xy.size());
  anari::setParameterArray1D(s.d, fuel, "coordsZ", z.data(), z.size());
  anari::setParameterArray3D(s.d, fuel, "data", fuelValues.data(), 2, 2, 3);
  anari::commitParameters(s.d, fuel);
  const char *sum = R"(scene::data_lookup_float("density",0.0)
      + 2*scene::data_lookup_float("temperature",0.0)
      + 4*scene::data_lookup_float("fuel",0.0))";
  source(s, sum);
  anari::setParameter(s.d, s.mdl, "sceneData.temperature", temperature);
  anari::setParameter(s.d, s.mdl, "sceneData.fuel", fuel);
  anari::commitParameters(s.d, s.mdl);
  s.select(s.mdl);
  auto checkTransmission = [&](float tau, float tolerance, const char *why) {
    const auto t = s.renderImage()[0];
    if (std::abs(t - std::exp(-tau)) >= tolerance)
      fprintf(stderr, "%s: got %.6f, expected %.6f\n", why, t, std::exp(-tau));
    require(std::abs(t - std::exp(-tau)) < tolerance, why);
    printf("%s: pass\n", why);
  };
  // Stage a removal without committing it: the deferred commit and all
  // lookups must still use the last committed binding snapshot.
  anari::unsetParameter(s.d, s.mdl, "sceneData.temperature");
  for (const char *mode : {"interactive", "quality"}) {
    s.mode(mode);
    checkTransmission(1.5f, .04f, "two named auxiliary fields on different grids");
  }
  anari::setParameter(s.d, s.mdl, "sceneData.temperature", temperature);
  s.mode("interactive");
  const std::array<V3, 2> half{V3{-1, -1, 2}, V3{1, 1, 2.5f}};
  anariSetParameter(s.d, temperature, "roi", ANARI_FLOAT32_BOX3, half.data());
  anari::commitParameters(s.d, temperature);
  checkTransmission(1.25f, .02f, "auxiliary ROI does not clip primary domain");
  anari::unsetParameter(s.d, temperature, "roi");
  setRegular(temperature, std::numeric_limits<float>::quiet_NaN());
  source(s, std::string(sum) + R"(+ (scene::data_isvalid("temperature") ? 0.5 : 0.0))");
  checkTransmission(1.f, .02f, "nonfinite auxiliary is invalid and falls back");
  anari::unsetParameter(s.d, s.mdl, "sceneData.temperature");
  anari::commitParameters(s.d, s.mdl);
  checkTransmission(1.f, .02f, "removed binding is unavailable");
  anari::setParameter(s.d, s.mdl, "sceneData.temperature", fuel);
  anari::commitParameters(s.d, s.mdl);
  source(s, R"(scene::data_lookup_float("unbound",0.25)
      + 2*scene::data_lookup_float("temperature",0.0)
      + scene::data_lookup_uniform_float("fuel",0.25)
      + scene::data_lookup_float2("temperature",float2(0.25)).x)");
  checkTransmission(1.f, .02f, "source replacement, rebind, and lookup types");
  setRegular(temperature, .25f);
  anari::setParameter(s.d, s.mdl, "sceneData.temperature", temperature);
  anari::commitParameters(s.d, s.mdl);
  source(s, sum);
  const auto group = anari::newObject<anari::Group>(s.d);
  const auto instance = anari::newObject<anari::Instance>(s.d, "transform");
  anari::setParameterArray1D(s.d, group, "volume", &s.mdl, 1);
  anari::commitParameters(s.d, group);
  anari::setParameter(s.d, instance, "group", group);
  anari::unsetParameter(s.d, s.world, "volume");
  anari::setParameterArray1D(s.d, s.world, "instance", &instance, 1);
  anari::commitParameters(s.d, s.world);
  for (float x : {3.f, 5.f}) {
    const std::array<float, 16> m{
        2, 0, 0, 0, 0, 1.5f, 0, 0, 0, 0, .5f, 0, x, 0, 2, 1};
    anariSetParameter(s.d, instance, "transform", ANARI_FLOAT32_MAT4, m.data());
    anari::commitParameters(s.d, instance);
    anari::setParameter(s.d, s.camera, "position", V3{x, 0, 0});
    anari::commitParameters(s.d, s.camera);
    checkTransmission(.75f, .02f, "all fields follow the scaled volume instance");
  }
  auto expectInvalid = [&](const char *key) {
    s.errors = 0;
    anari::commitParameters(s.d, s.mdl);
    anari::render(s.d, s.frame);
    anari::wait(s.d, s.frame);
    require(s.errors > 0 && s.message.find("sceneData.") != std::string::npos,
        "invalid auxiliary binding is diagnosed");
    anari::unsetParameter(s.d, s.mdl, key);
  };
  anari::setParameter(s.d, s.mdl, "sceneData.density", fuel);
  expectInvalid("sceneData.density");
  anari::setParameter(s.d, s.mdl, "sceneData.bad", 1.f);
  expectInvalid("sceneData.bad");
  anari::setParameter(s.d, s.mdl, "sceneData.", fuel);
  expectInvalid("sceneData.");
  anari::unsetParameter(s.d, s.mdl, "value");
  const std::array<V3, 2> extent{V3{-1, -1, 2}, V3{1, 1, 3}};
  anariSetParameter(s.d, s.mdl, "extent", ANARI_FLOAT32_BOX3, extent.data());
  expectInvalid("sceneData.fuel");
  anari::release(s.d, instance);
  anari::release(s.d, group);
  anari::release(s.d, fuel);
  anari::release(s.d, temperature);
}

unsigned uploadWarnings = 0;
void uploadStatus(const void *user,
    ANARIDevice d,
    ANARIObject o,
    ANARIDataType type,
    ANARIStatusSeverity severity,
    ANARIStatusCode code,
    const char *message)
{
  if (severity == ANARI_SEVERITY_WARNING
      && std::strstr(message, "uploading MDL volume auxiliary fields"))
    ++uploadWarnings;
  Scene::status(user, d, o, type, severity, code, message);
}

void auxiliaryUploadFailure()
{
  Scene s(uploadStatus);
  s.mode("interactive");
  std::array<float, 2 * 2 * 257> density;
  density.fill(.5f);
  anari::setParameterArray3D(s.d, s.field, "data", density.data(), 2, 2, 257);
  anari::commitParameters(s.d, s.field);
  const auto auxiliary =
      anari::newObject<anari::SpatialField>(s.d, "structuredRegular");
  const std::array<float, 8> values{.25f, .25f, .25f, .25f, .25f, .25f, .25f, .25f};
  anari::setParameterArray3D(s.d, auxiliary, "data", values.data(), 2, 2, 2);
  anari::setParameter(s.d, auxiliary, "origin", V3{-1, -1, 2});
  anari::setParameter(s.d, auxiliary, "spacing", V3{2, 2, 1});
  anari::commitParameters(s.d, auxiliary);
  source(s, R"(scene::data_lookup_float("density",0.0)
      +scene::data_lookup_float("extra",0.125))");
  anari::setAndReleaseParameter(s.d, s.mdl, "sceneData.extra", auxiliary);
  s.select(s.mdl);
  for (const auto &[failure, tau, warnings] :
      std::array<std::tuple<unsigned, float, unsigned>, 4>{{
          {1u, .625f, 1u}, {0u, .75f, 1u}, {2u, .625f, 2u}, {0u, .75f, 2u}}}) {
    anari::setParameter(s.d, s.mdl, "visrtx.test.auxiliaryUploadFailure", failure);
    anari::commitParameters(s.d, s.mdl);
    const float actual = s.renderImage()[0];
    if (std::abs(actual - std::exp(-tau)) >= .01f)
      fprintf(stderr, "auxiliary upload mode %u: got %g expected %g\n",
          failure, actual, std::exp(-tau));
    require(std::abs(actual - std::exp(-tau)) < .01f,
        "failed upload must publish no auxiliary entries and allow recovery");
    require(uploadWarnings == warnings, "auxiliary upload diagnosed exactly once");
  }
}
} // namespace
int main(int argc, char **argv)
{
  try {
    if (argc == 2 && std::strcmp(argv[1], "--auxiliary-upload-failure") == 0) {
      auxiliaryUploadFailure();
      return 0;
    }
    namedAuxiliaryFields();
    backendFixtures();
    Scene s;
    s.mode("interactive");
    source(s, "scene::data_lookup_float(\"density\",1.5)");
    check(s, 0.f);
    std::vector<float> values(2 * 2 * 257, .5f);
    anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 257);
    anari::commitParameters(s.d, s.field);
    check(s, .5f);
    // Names and values are owned by the Volume, not the shared Material.
    anari::setParameter(s.d, s.mdl, "fieldName", "other");
    anari::commitParameters(s.d, s.mdl);
    check(s, 1.5f); // Unbound lookups use their authored fallback.
    anari::setParameter(s.d, s.mdl, "fieldName", "density");
    anari::commitParameters(s.d, s.mdl);
    s.errors = 0;
    check(s, .5f);
    for (const char *bad : {"scene::data_lookup_uniform_float(\"density\",1.5)",
             "scene::data_lookup_float2(\"density\",float2(1.5)).x"}) {
      source(s, bad);
      check(s, 1.5f);
    }
    s.errors = 0;
    source(s,
        "scene::data_isvalid(\"density\") ? scene::data_lookup_float(\"density\",1.5) : 0.0");
    check(s, .5f);
    source(s,
        "scene::data_isvalid(\"unbound\") ? scene::data_lookup_float(\"unbound\",1.0) : 0.5");
    check(s, .5f);
    source(s, "0.5");
    values[0] = std::numeric_limits<float>::quiet_NaN();
    std::fill(values.begin(), values.end(), values[0]);
    anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 257);
    anari::commitParameters(s.d, s.field);
    check(s, 0.f); // Missing probes contribute no medium, even if MDL ignores the field.
    std::fill(values.begin(), values.end(), .25f);
    anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 257);
    anari::commitParameters(s.d, s.field);
    s.errors = 0;
    source(s, "scene::data_lookup_float(\"density\",1.5)");
    check(s, .25f);
    const std::array<V3, 2> roi{V3{-1, -1, 2}, V3{1, 1, 2.5f}};
    anariSetParameter(s.d, s.field, "roi", ANARI_FLOAT32_BOX3, roi.data());
    anari::commitParameters(s.d, s.field);
    check(s, .125f);
    anari::unsetParameter(s.d, s.field, "roi");
    for (unsigned z = 0; z < 257; ++z)
      for (unsigned xy = 0; xy < 4; ++xy)
        values[4 * z + xy] = float(z) / 256.f;
    anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 257);
    anari::commitParameters(s.d, s.field);
    anari::setParameter(s.d, s.frame, "channel.normal", ANARI_FLOAT32_VEC3);
    anari::setParameter(s.d, s.frame, "channel.depth", ANARI_FLOAT32);
    anari::setParameter(s.d, s.frame, "channel.objectId", ANARI_UINT32);
    anari::commitParameters(s.d, s.frame);
    check(s, .5f);
    auto normals = anari::map<V3>(s.d, s.frame, "channel.normal");
    require(normals.data && normals.data[128][2] < -.9f,
        "field gradient supplies world-space normal");
    anari::unmap(s.d, s.frame, "channel.normal");
    auto ids = anari::map<unsigned>(s.d, s.frame, "channel.objectId");
    require(ids.data && ids.data[128] == 17, "MDL volume first-hit object ID");
    anari::unmap(s.d, s.frame, "channel.objectId");
    auto depths = anari::map<float>(s.d, s.frame, "channel.depth");
    require(depths.data && depths.data[128] > 2.f && depths.data[128] < 3.f,
        "MDL volume first-hit depth");
    anari::unmap(s.d, s.frame, "channel.depth");
    std::ifstream example(VISRTX_VOLUME_EXAMPLE_PATH);
    require(bool(example), "MDL transfer-function example readable");
    const std::string code((std::istreambuf_iterator<char>(example)), {});
    anari::setParameter(s.d, s.material, "source", code.c_str());
    anari::setParameter(
        s.d, s.material, "materialName", "volume_transfer_function");
    anari::commitParameters(s.d, s.material);
    // Keep environment illumination but hide the white backdrop. A missing
    // volume cannot pass by returning the background instead of scattered light.
    anari::setParameter(s.d, s.env, "visible", false);
    anari::commitParameters(s.d, s.env);
    const auto exampleImage = s.image(s.mdl);
    require(std::abs(exampleImage[3] - (1.f - std::exp(-.5f))) < .015f
            && exampleImage[0] > .01f && exampleImage[2] > exampleImage[0],
        "MDL transfer function maps the ramp to extinction and colored scattering");
    // At saturation the example promises that the scale itself is a majorant.
    // 1.5 is intentional: rounding 1.5 * 0.8 and 1.5 * (1 - 0.8)
    // separately can make their exact sum exceed 1.5.
    std::fill(values.begin(), values.end(), 2.f);
    anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 257);
    anari::commitParameters(s.d, s.field);
    anari::setParameter(s.d, s.material, "extinction_scale", 1.5f);
    anari::commitParameters(s.d, s.material);
    anari::setParameter(s.d, s.mdl, "extinctionMajorant", 1.5f);
    anari::commitParameters(s.d, s.mdl);
    anari::unsetParameter(s.d, s.world, "light");
    anari::commitParameters(s.d, s.world);
    for (const char *mode : {"interactive", "quality"}) {
      s.mode(mode);
      const auto saturated = s.image(s.mdl);
      require(std::abs(saturated[3] - -std::expm1(-1.5f)) < .02f,
          "saturated example retains extinction when majorant equals scale");
    }
    puts("MDL field binding, ROI, AOVs, example and updates: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
