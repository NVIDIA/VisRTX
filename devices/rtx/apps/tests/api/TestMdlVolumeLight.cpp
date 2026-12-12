// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeLightScene.h"

namespace {
double phaseTarget(double g = 0.)
{
  constexpr int n = 32;
  double sum = 0.;
  for (int t = 0; t < n; ++t) {
    const double z0 = 2.95 + .1 * (t + .5) / n;
    sum += integrateBox([&](double x, double y, double z) {
      const double dz = z0 - z, r2 = x * x + y * y + dz * dz, r = std::sqrt(r2);
      // Light ray exits either the side or the front of the thin receiver.
      const double distance =
          z0 - 2.95 + std::min(.01 * r / x, (z0 - 2.95) * r / dz);
      const double hg = (1 - g * g) / std::pow(1 + g * g + 2 * g * dz / r, 1.5);
      return 128 * .8 * std::exp(-8 * distance) * hg / (4. * pi * r2);
    });
  }
  return sum / n;
}
// A small off-camera source subtends very little solid angle. At one spp a
// continuation-only receiver would leave almost every covered pixel dark.
void nativeReceiver()
{
  LightScene s;
  s.surfaces({});
  const std::array<float, 8> density{1, 1, 1, 1, 1, 1, 1, 1};
  anari::setParameterArray3D(s.d, s.field, "data", density.data(), 2, 2, 2);
  anari::setParameter(s.d, s.field, "origin", V3{-.01f, -.25f, 2.95f});
  anari::setParameter(s.d, s.field, "spacing", V3{.02f, .5f, .1f});
  anari::commitParameters(s.d, s.field);
  auto v = s.own(anari::newObject<anari::Volume>(s.d, "principled"));
  anari::setParameter(s.d, v, "density.field", s.field);
  anari::setParameter(s.d, v, "density", 8.f);
  anari::setParameter(s.d, v, "anisotropy", .5f);
  anari::commitParameters(s.d, v);
  s.volumes({v, s.emitter});
  for (const char *mode : {"interactive", "quality"}) {
    s.settings(mode, 1);
    s.renderImage();
    auto pixels = anari::map<V4>(s.d, s.frame, "channel.color");
    require(pixels.data && pixels.width == 16 && pixels.height == 16,
        "valid one-spp receiver image");
    unsigned lit = 0, covered = 0;
    for (unsigned i = 0; i < 256; ++i) {
      lit += pixels.data[i][0] > 0.f;
      covered += pixels.data[i][3] > 0.f;
    }
    anari::unmap(s.d, s.frame, "channel.color");
    require(covered > 80 && lit > covered / 2,
        "native collisions and marched intervals directly sample the emitter");
    s.membership(1); // native volume is not a source
    s.settings(mode, 512);
    const auto mean = s.renderImage();
    near("native phase receiver with single ownership",
        mean[0], phaseTarget(.5), .003);
    near("native receiver extinction coverage", mean[3], -std::expm1(-.8), .01);
  }
}

void families(bool probe)
{
  LightScene s;
  s.phaseReceiver();
  s.settings("interactive", probe ? 1 : 256);
  auto light = s.own(anari::newObject<anari::Light>(s.d, "directional"));
  anari::setParameter(s.d, light, "direction", V3{0, 0, -1});
  anari::setParameter(s.d, light, "irradiance", float(4 * pi));
  anari::commitParameters(s.d, light);
  for (float rate : {.03125f, 2.f}) {
    anari::setParameter(s.d, s.renderer, "volumeSamplingRate", rate);
    anari::setParameter(s.d, s.renderer, "volumeSamplingRateShadows", rate);
    anari::commitParameters(s.d, s.renderer);
    // An equal hidden HDRI measures the ambient term including extinction
    // through the receiver, without the physical or box sources present.
    double sky = 0.;
    if (!probe) {
      s.volumes({s.mdl});
      anari::setParameter(s.d, s.env, "visible", false);
      anari::commitParameters(s.d, s.env);
      s.list<anari::Light>("light", {s.env});
      anari::setParameter(s.d, s.renderer, "ambientRadiance", 0.f);
      anari::commitParameters(s.d, s.renderer);
      sky = s.renderImage()[0];
      require(sky > .1, "hidden sky reference");
    }
    for (int mask = 0; mask < 8; ++mask) {
      anari::setParameter(
          s.d, s.renderer, "ambientRadiance", (mask & 4) ? 1.f : 0.f);
      anari::commitParameters(s.d, s.renderer);
      if (mask & 1)
        s.list<anari::Light>("light", {light});
      else
        s.list<anari::Light>("light", {});
      if (mask & 2)
        s.volumes({s.mdl, s.emitter});
      else
        s.volumes({s.mdl});
      printf("families rate=%g mask=%d\n", rate, mask);
      fflush(stdout);
      const auto value = s.renderImage()[0];
      if (!probe) {
        const double expected = ((mask & 1) ? .8 * std::exp(-.8) : 0.)
            + ((mask & 2) ? phaseTarget() : 0.) + ((mask & 4) ? sky : 0.);
        near("one proposal with full family mass", value, expected, .01);
      }
    }
  }
  if (!probe) {
    s.list<anari::Light>("light", {});
    s.code(s.material,
        R"mdl(mdl 1.10; import ::df::*; export material main()=material(volume:material_volume(
 scattering_coefficient:color(8), scattering:df::anisotropic_vdf(0.5)));)mdl");
    for (const char *mode : {"quality", "interactive"}) {
      s.settings(mode, 256);
      near("directional phase to off-camera emitter",
          s.renderImage()[0],
          phaseTarget(.5),
          .003);
    }
  }
}
void measure(bool medium, bool reference, bool equalTime)
{
  LightScene s;
  if (medium)
    s.phaseReceiver();
  const double target = medium ? phaseTarget() : diffuseTarget();
  for (auto mode : {"quality", "interactive"}) {
    const bool quality = std::string(mode) == "quality";
    if (reference && !quality)
      continue;
    constexpr int batches = 16, frames = 4, side = 64;
    const int spp = reference  ? 256
        : equalTime && quality ? (medium ? 128 : 160)
                               : 8;
    s.settings(mode, spp);
    anari::setParameter(
        s.d, s.frame, "size", std::array<unsigned, 2>{side, side});
    anari::commitParameters(s.d, s.frame);
    auto frame = [&] {
      anari::render(s.d, s.frame);
      anari::wait(s.d, s.frame);
      require(s.errors == 0, s.message.c_str());
    };
    auto samples = [&] {
      int n = 0;
      require(anari::getProperty(s.d, s.frame, "numSamples", n),
          "frame sample count");
      return n;
    };
    // An independent batch is 256 distinct pixel streams / Sobol scrambles,
    // not two consecutive ordinal ranges of the same scrambled sequence.
    // Interlace each batch over the entire pencil image. Use the same groups
    // for paired traversal vs direct comparisons. Duration covers the whole
    // image; one batch costs 1/16 of the aggregate elapsed GPU time.
    auto tileMeans = [&] {
      std::array<double, batches> groups{};
      const auto pixels = anari::map<float>(s.d, s.frame, "channel.color");
      require(pixels.data && pixels.width == side && pixels.height == side,
          "valid radiance pixels");
      for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x)
          groups[(x % 4) + 4 * (y % 4)] +=
              pixels.data[4 * (x + y * side)] / 256.;
      anari::unmap(s.d, s.frame, "channel.color");
      return groups;
    };
    frame();
    // Verify the loaded library's proposal, not just the executable's flags.
    s.membership(reference ? 0 : 1);
    // Resolve the initial pipeline/accumulation version change. Warm frames
    // are removed from both group estimates and measured time below.
    frame();
    frame();
    const int warm = samples();
    const auto initial = tileMeans();
    double ms = 0.;
    for (int k = 1; k <= frames; ++k) {
      frame();
      const auto actual = samples();
      if (actual != warm + k * spp)
        fprintf(stderr,
            "samples=%d expected=%d warm=%d\n",
            actual,
            warm + k * spp,
            warm);
      require(actual == warm + k * spp, "distinct frame/pixel RNG batches");
      float duration = 0;
      require(anari::getProperty(s.d, s.frame, "duration", duration),
          "GPU duration");
      printf("frame %s %s id=%d spp=%d ms=%.6g\n",
          mode,
          medium ? "phase" : "diffuse",
          actual - spp,
          spp,
          1000. * duration);
      ms += 1000. * duration;
    }
    auto groups = tileMeans();
    double sum = 0., squares = 0.;
    for (int b = 0; b < batches; ++b) {
      const double value =
          ((warm + frames * spp) * groups[b] - warm * initial[b])
          / (frames * spp);
      sum += value;
      squares += value * value;
      printf("batch %s %s %d %.10g\n",
          mode,
          medium ? "phase" : "diffuse",
          b,
          value);
    }
    const double mean = sum / batches,
                 var = (squares - sum * mean) / (batches - 1);
    const double half = 2.131 * std::sqrt(var / batches);
    printf(
        "%s %s batches=%d spp=%d mean=%.8f analytic=%.8f half95=%.8f variance=%.10g ms=%.4f costVariance=%.10g\n",
        mode,
        medium ? "phase" : "diffuse",
        batches,
        spp * frames,
        mean,
        target,
        half,
        var,
        ms / batches,
        var * ms / batches);
    fflush(stdout);
    require(std::abs(mean - target) + half < std::max(.01, .05 * target),
        "receiver confidence interval");
    if (!reference && quality) {
      anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
      anari::commitParameters(s.d, s.renderer);
      frame();
      near("terminal receiver does not own emission", tileMeans()[0], 0., 0.);
    }
  }
}
} // namespace
int main(int argc, char **argv)
{
  try {
    // The reference invocation runs against a traversal-only device library;
    // these arguments change sample count only, never the renderer.
    const bool ref =
        argc == 2 && std::string(argv[1]) == "--traversal-reference";
    const bool time = argc == 2 && std::string(argv[1]) == "--matched-time";
    if (argc == 2 && std::string(argv[1]) == "--connections") {
#ifdef VISRTX_TRACE_VOLUME_CONNECTIONS
      families(true);
      return 0;
#else
      throw std::runtime_error(
          "--connections requires VISRTX_TEST_VOLUME_LIGHT_MODE=probes");
#endif
    }
    require(argc == 1 || ref || time, "unknown measurement mode");
    if (ref)
      puts(
          "--traversal-reference requires VISRTX_TEST_VOLUME_LIGHT_MODE=reference");
    if (!ref && !time)
      nativeReceiver();
    measure(false, ref, time);
    measure(true, ref, time);
    if (!ref && !time)
      families(false);
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
