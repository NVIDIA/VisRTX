// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"

namespace {
constexpr double pi = 3.14159265358979323846;
// Double-precision midpoint quadrature over world distance. No renderer
// sampling, phase or marching code participates in this reference.
template <typename F>
double integrate(F integrand, int n = 16384)
{
  double sum = 0.;
  for (int i = 0; i < n; ++i)
    sum += integrand((i + .5) / n);
  return sum / n;
}

void near(
    const char *label, double observed, double reference, double tolerance)
{
  printf("%s: %.7g (reference %.7g, tolerance %.3g)\n",
      label,
      observed,
      reference,
      tolerance);
  require(std::abs(observed - reference) <= tolerance, label);
}

void setBox(Scene &s, anari::Volume v, float xmax, float z)
{
  const float box[6] = {-1, -1, z, xmax, 1, z + 1};
  anariSetParameter(s.d, v, "extent", ANARI_FLOAT32_BOX3, box);
  anari::setParameter(s.d, v, "stepSize", .0625f);
  anari::commitParameters(s.d, v);
}

void lights(Scene &s, anari::Light l)
{
  anari::commitParameters(s.d, l);
  anari::setParameterArray1D(s.d, s.world, "light", &l, 1);
  anari::commitParameters(s.d, s.world);
}

void rate(Scene &s, float r)
{
  anari::setParameter(s.d, s.renderer, "volumeSamplingRate", r);
  anari::setParameter(s.d, s.renderer, "volumeSamplingRateShadows", r);
  anari::commitParameters(s.d, s.renderer);
}

void slab(Scene &s)
{
  s.mode("interactive");
  anari::setParameter(s.d, s.renderer, "pixelSamples", 16);
  anari::commitParameters(s.d, s.renderer);
  anari::unsetParameter(s.d, s.mdl, "value");
  anari::unsetParameter(s.d, s.mdl, "fieldName");
  setBox(s, s.mdl, 1, 2);
  anari::setParameter(s.d, s.camera, "height", .0001f);
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::df::*;
export material main(uniform float bias=.5, uniform color j=color(0)) = material(volume:material_volume(
  absorption_coefficient:color(0,1,0), scattering_coefficient:color(1,0,1),
  scattering:df::anisotropic_vdf(bias), emission_intensity:j));)mdl");
  anari::commitParameters(s.d, s.material);
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  near("no albedo glow", s.image(s.mdl)[0], 0, 0);
  anari::setParameter(s.d, s.env, "visible", false);
  lights(s, s.env);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 512);
  anari::commitParameters(s.d, s.renderer);
  const auto hdri = s.renderImage();
  require(hdri[0] > .1f, "hidden HDRI lights scattering channel");
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.renderer, "ambientRadiance", 1.f);
  anari::commitParameters(s.d, s.renderer);
  // Only green emits; it absorbs but cannot scatter ambient radiance.
  anari::setParameter(s.d, s.material, "j", V3{0, 1, 0});
  anari::commitParameters(s.d, s.material);
  const auto ambient = s.renderImage();
  near("ambient in scattering channel", ambient[0], hdri[0], .012);
  near("unaffected integrated emission", ambient[1], -std::expm1(-1.), .002);
  near("unaffected coverage", ambient[3], hdri[3], .002);
  anari::setParameter(s.d, s.material, "j", V3{});
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 16);
  anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
  anari::commitParameters(s.d, s.renderer);
  auto l = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, l, "irradiance", float(4 * pi));
  anari::setParameter(s.d, l, "direction", V3{0, 0, -1});
  lights(s, l);
  const double forward = integrate(
      [](double x) { return std::exp(-x) * 6. * std::exp(-(1. - x)); });
  near("backlit HG slab", s.renderImage()[0], forward, .015);
  // Keep this M4 reference free of secondary illumination from j: only
  // green emits, and its extinction is entirely absorption. Red still
  // scatters the directional light with the original unit coefficient.
  anari::setParameter(s.d, s.renderer, "pixelSamples", 2048);
  anari::commitParameters(s.d, s.renderer);
  anari::setParameter(s.d, s.material, "j", V3{0, 1, 0});
  anari::commitParameters(s.d, s.material);
  const auto combined = s.renderImage();
  near("emission and scattering add",
      combined[0] + combined[1],
      forward - std::expm1(-1.),
      .015);
  // The uniform part of the instance proposal makes the inverse-pick
  // weight vary even for two co-directional lights. Keep the same analytic
  // tolerance, but average enough draws for the joint light/position PDF.
  anari::setParameter(s.d, s.renderer, "pixelSamples", 512);
  anari::commitParameters(s.d, s.renderer);
  anari::setParameter(s.d, s.material, "j", V3{});
  anari::commitParameters(s.d, s.material);
  auto brighter = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, brighter, "irradiance", float(12 * pi));
  anari::setParameter(s.d, brighter, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, brighter);
  const anari::Light pair[] = {l, brighter};
  anari::setParameterArray1D(s.d, s.world, "light", pair, 2);
  anari::commitParameters(s.d, s.world);
  near("one power-weighted pick integrates both lights",
      s.renderImage()[0],
      4 * forward,
      .03);
  anari::release(s.d, brighter);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 16);
  anari::commitParameters(s.d, s.renderer);
  anari::setParameter(s.d, l, "direction", V3{0, 0, 1});
  lights(s, l);
  const double back = integrate(
      [](double x) { return std::exp(-x) * (2. / 9.) * std::exp(-x); });
  near("frontlit HG slab", s.renderImage()[0], back, .004);
  anari::release(s.d, l);

  // Point inside the slab, displaced from the pencil beam: full inverse
  // square falloff, but no singularity. Only medium before the point counts.
  anari::setParameter(s.d, s.material, "bias", 0.f);
  anari::commitParameters(s.d, s.material);
  l = anari::newObject<anari::Light>(s.d, "point");
  anari::setParameter(s.d, l, "position", V3{.5f, 0, 2.5f});
  anari::setParameter(s.d, l, "intensity", float(4 * pi));
  lights(s, l);
  const double point = integrate([](double x) {
    const double r = std::hypot(.5, x - .5);
    return std::exp(-x - r) / (r * r);
  });
  near("point in medium", s.renderImage()[0], point, .025);
  setBox(s, s.mdl, 8, 2);
  near("medium beyond point is irrelevant", s.renderImage()[0], point, .025);
  // A 0.5 x 0.5 quad wholly inside the slab. The independent integral
  // converts area to solid angle at each sampled endpoint (cos / r^2).
  auto quad = anari::newObject<anari::Light>(s.d, "quad");
  anari::setParameter(s.d, quad, "position", V3{.5f, -.25f, 2.25f});
  anari::setParameter(s.d, quad, "edge1", V3{0, .5f, 0});
  anari::setParameter(s.d, quad, "edge2", V3{0, 0, .5f});
  anari::setParameter(s.d, quad, "intensity", float(16 * pi));
  lights(s, quad);
  const double area = integrate(
      [](double x) {
        return integrate(
            [&](double u) {
              return integrate(
                  [&](double v) {
                    const double r =
                        std::hypot(.5, .5 * u - .25, .25 + .5 * v - x);
                    return std::exp(-x - r) * .5 / (r * r * r);
                  },
                  32);
            },
            32);
      },
      128);
  near("shadow stops at sampled quad point", s.renderImage()[0], area, .025);
  anari::release(s.d, quad);
  lights(s, l);
  auto geom = anari::newObject<anari::Geometry>(s.d, "quad");
  auto mat = anari::newObject<anari::Material>(s.d, "matte");
  auto surf = anari::newObject<anari::Surface>(s.d);
  const V3 vertices[] = {
      {.25f, -1, 1}, {.25f, -1, 4}, {.25f, 1, 4}, {.25f, 1, 1}};
  anari::setParameterArray1D(s.d, geom, "vertex.position", vertices, 4);
  anari::commitParameters(s.d, geom);
  anari::commitParameters(s.d, mat);
  anari::setParameter(s.d, surf, "geometry", geom);
  anari::setParameter(s.d, surf, "material", mat);
  anari::commitParameters(s.d, surf);
  anari::setParameterArray1D(s.d, s.world, "surface", &surf, 1);
  anari::commitParameters(s.d, s.world);
  near("opaque off-camera blocker", s.renderImage()[0], 0., 0.);
  anari::unsetParameter(s.d, s.world, "surface");
  anari::commitParameters(s.d, s.world);
  for (auto o : {anari::Object(geom),
           anari::Object(mat),
           anari::Object(surf),
           anari::Object(l)})
    anari::release(s.d, o);
}
// With backlighting both transmissions multiply to exp(-2), even when
// camera far hides the second slab: it still shadows the first. Each run
// in the budget probe uses exactly one camera sample per pixel.
void disjointIntervals(bool probe = false, bool sparse = false)
{
  Scene s;
  s.mode("interactive");
  const int spp = probe ? 1 : 64;
  anari::setParameter(s.d, s.renderer, "pixelSamples", spp);
  anari::unsetParameter(s.d, s.mdl, "value");
  anari::unsetParameter(s.d, s.mdl, "fieldName");
  setBox(s, s.mdl, 1, 2);
  auto second = anari::newObject<anari::Volume>(s.d, "mdl");
  anari::setParameter(s.d, second, "material", s.material);
  anari::setParameter(s.d, second, "extinctionMajorant", 1.f);
  setBox(s, second, 1, 4);
  if (sparse) {
    // The first interval is entirely vacuum. Only the middle quarter of
    // the second can make a connection, even if the march missed it.
    anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::state::*;
export material main() = material(volume:material_volume(
 scattering_coefficient:color(state::position().z >= 4.25 && state::position().z < 4.5 ? 1.0 : 0.0)));)mdl");
    anari::commitParameters(s.d, s.material);
  }
  const anari::Volume volumes[] = {s.mdl, second};
  anari::setParameterArray1D(s.d, s.world, "volume", volumes, 2);
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, light, "direction", V3{0, 0, -1});
  anari::setParameter(s.d, light, "irradiance", float(4 * pi));
  lights(s, light);
  for (float r : {.03125f, 2.f}) {
    rate(s, r);
    for (float far : {6.f, 3.5f, 2.5f, 2.f, 1.f}) {
      if (sparse && far != 6.f)
        continue;
      printf("interval case rate=%g far=%g\n", r, far);
      fflush(stdout);
      anari::setParameter(s.d, s.camera, "far", far);
      anari::commitParameters(s.d, s.camera);
      const auto mean = s.renderImage()[0];
      if (sparse)
        continue; // trace checker tests budget and support, not the mean
      const float visibleLength =
          far > 5.f ? 2.f : std::clamp(far - 2.f, 0.f, 1.f);
      // The integrand is constant; its inverse position PDF no longer is.
      // At optical depth <= 1, relative SD <= .254 for this mixture. Five
      // standard errors over 16*16 independent pixel streams (zero in vacuum).
      const double target = visibleLength * std::exp(-2.);
      near("clipped disjoint slabs",
          mean,
          target,
          target * 1.3 / std::sqrt(256. * spp));
    }
  }
  anari::release(s.d, second);
  anari::release(s.d, light);
}

struct FrameStats
{
  double mean, rmse;
  float milliseconds;
};

FrameStats measure(Scene &s, double reference, int expectedSamples)
{
  anari::render(s.d, s.frame);
  anari::wait(s.d, s.frame);
  require(s.errors == 0, s.message.c_str());
  int samples = 0;
  require(anari::getProperty(s.d, s.frame, "numSamples", samples),
      "frame sample count");
  if (samples != expectedSamples) {
    fprintf(stderr,
        "expected %d accumulated samples, got %d\n",
        expectedSamples,
        samples);
    throw std::runtime_error(
        "static samples advance; camera edits restart accumulation");
  }
  float duration = 0.f;
  require(anari::getProperty(s.d, s.frame, "duration", duration),
      "GPU frame duration");
  auto pixels = anari::map<float>(s.d, s.frame, "channel.color");
  require(pixels.data && pixels.width == 128 && pixels.height == 128,
      "valid benchmark image");
  const auto n = pixels.width * pixels.height;
  double sum = 0., mse = 0.;
  for (unsigned i = 0; i < n; ++i) {
    const double value = pixels.data[4 * i];
    sum += value;
    mse += (value - reference) * (value - reference);
  }
  anari::unmap(s.d, s.frame, "channel.color");
  return {sum / n, std::sqrt(mse / n), 1000.f * duration};
}

// A half-turn around the centered beam exchanges the two columns without
// changing transport. The angular mean of each such radiance pair is white,
// including the linearly filtered shoulders inside the black texel.
void filteredEnvironment()
{
  Scene s;
  s.mode("interactive");
  anari::setParameter(s.d, s.renderer, "pixelSamples", 64);
  anari::commitParameters(s.d, s.renderer);
  anari::unsetParameter(s.d, s.mdl, "value");
  anari::unsetParameter(s.d, s.mdl, "fieldName");
  setBox(s, s.mdl, 1, 2);
  anari::setParameter(s.d, s.env, "visible", false);
  anari::commitParameters(s.d, s.env);
  const double white = s.image(s.mdl)[0];
  require(white > .1, "hidden white HDRI illuminates the slab");
  const V3 map[] = {V3{}, V3{2, 2, 2}};
  anari::setParameterArray2D(s.d, s.env, "radiance", map, 2, 1);
  anari::commitParameters(s.d, s.env);
  near("filtered environment has full angular support",
      s.renderImage()[0],
      white,
      .016);
}

void marchResolution()
{
  Scene s;
  s.mode("interactive");
  anari::setParameter(s.d, s.renderer, "pixelSamples", 1);
  anari::unsetParameter(s.d, s.mdl, "value");
  anari::unsetParameter(s.d, s.mdl, "fieldName");
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 5.f);
  setBox(s, s.mdl, 1, 2);
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::state::*;
export material main() = material(volume:material_volume(
  absorption_coefficient:color(4.0*(state::position().z-2.0)),
  scattering_coefficient:color(1.0)));)mdl");
  anari::commitParameters(s.d, s.material);
  s.select(s.mdl);
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d, light, "direction", V3{0, 0, 1});
  anari::setParameter(s.d, light, "irradiance", float(4 * pi));
  lights(s, light);

  // Warm the pipeline and consume the initial frame reset before measuring
  // a sequence starting with a renderer edit (the normal version latch).
  anari::setParameter(s.d, s.frame, "size", std::array<unsigned, 2>{128, 128});
  anari::commitParameters(s.d, s.frame);
  anari::render(s.d, s.frame);
  anari::wait(s.d, s.frame);

  // sigma_t(x)=1+4x. At the coarse rate one camera step samples the
  // entire slab; one independent shadow step samples [0,x]. Integrate out
  // both uniform jitters analytically, then integrate the connection point.
  auto avgExp = [](double k) { return -std::expm1(-k) / k; };
  const double coarse = integrate([&](double x) {
    return std::exp(-2 * x) * avgExp(4 * x) * avgExp(4 * x * x);
  });
  const double continuous =
      integrate([](double x) { return std::exp(-2 * x - 4 * x * x); });
  for (float r : {.03125f, 2.f}) {
    rate(s, r);
    const double reference = r < 1.f ? coarse : continuous;
    FrameStats first{}, last{};
    double staticTime = 0.;
    for (int i = 1; i <= 64; ++i) {
      last = measure(s, reference, i);
      if (i == 1)
        first = last;
      else
        staticTime += last.milliseconds;
    }
    near("progressive mean", last.mean, reference, .008);
    require(last.rmse < first.rmse * .3,
        "static accumulation reduces spatial noise");
    double movingTime = 0., movingError = 0.;
    for (int i = 0; i < 16; ++i) {
      // Translation parallel to the slab preserves the analytic reference.
      anari::setParameter(s.d, s.camera, "position", V3{.01f * (i + 1), 0, 0});
      anari::commitParameters(s.d, s.camera);
      const auto moving = measure(s, reference, 1);
      movingTime += moving.milliseconds;
      movingError += moving.rmse;
    }
    printf(
        "rate=%g reference=%g static: 1/64 spp RMSE=%g/%g, %.4g ms/frame; moving: 1 spp RMSE=%g, %.4g ms/frame\n",
        r,
        reference,
        first.rmse,
        last.rmse,
        staticTime / 63,
        movingError / 16,
        movingTime / 16);
  }
  anari::release(s.d, light);
}
} // namespace
int main(int argc, char **argv)
{
  try {
    if (argc == 2 && (std::string(argv[1]) == "--intervals"
                         || std::string(argv[1]) == "--sparse-intervals")) {
      disjointIntervals(true, std::string(argv[1]) == "--sparse-intervals");
      return 0;
    }
    Scene s;
    slab(s);
    filteredEnvironment();
    disjointIntervals();
    marchResolution();
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
