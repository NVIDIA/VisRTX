// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeLightScene.h"

namespace {
void visibility(const char *mode)
{
  LightScene s;
  s.settings(mode, 512);
  // Green is observable only from the farther source. Red makes the nearer
  // absorber a registered emitter as well: both intervals on a continuation
  // must be filtered, not just the first or the randomly selected pair.
  s.code(s.source,
      R"mdl(mdl 1.10; export material main()=material(volume:material_volume(
 emission_intensity:color(0,128,0),absorption_coefficient:color(3)));)mdl");
  anari::setParameter(s.d, s.emitter, "extinctionMajorant", 3.f);
  anari::commitParameters(s.d, s.emitter);
  s.code(s.material,
      R"mdl(mdl 1.10; export material main()=material(volume:material_volume(
 emission_intensity:color(1,0,0),absorption_coefficient:color(6)));)mdl");
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 6.f);
  s.domain(s.mdl, {.2f, -1, 1, .25f, 1, 4});
  s.volumes({s.mdl, s.emitter});
  const double target = integrateBox([](double x, double y, double z) {
    const double h = 3 - z, r2 = x * x + y * y + h * h, r = std::sqrt(r2);
    const double self = std::min((x - .45) * r / x, (2.625 - z) * r / h);
    return 128 * h / (pi * r2 * r) * std::exp(-3 * self - 6 * .05 * r / x);
  });
  near("other source and endpoint attenuation",
      s.renderImage()[1],
      target,
      .012);
  s.membership(2);
  auto filter =
      s.own(anari::newObject<anari::Material>(s.d, "physicallyBased"));
  anari::setParameter(s.d, filter, "alphaMode", "blend");
  anari::setParameter(s.d, filter, "opacity", .5f);
  // A real BSDF transmission event isn't geometric coverage; at depth two
  // there is no path budget for it to reach the green source.
  anari::setParameter(s.d, filter, "transmission", 1.f);
  anari::commitParameters(s.d, filter);
  const auto wall =
      s.quad(filter, {{{.3f, -1, 1}, {.3f, -1, 4}, {.3f, 1, 4}, {.3f, 1, 1}}});
  s.surfaces({s.receiver, wall});
  near("cutout transmits uncovered fraction only",
      s.renderImage()[1],
      .5 * target,
      .009);
  anari::setParameter(s.d, s.diffuse, "opacity", .5f);
  anari::setParameter(s.d, s.diffuse, "alphaMode", "blend");
  anari::commitParameters(s.d, s.diffuse);
  near("receiver opacity counted once", s.renderImage()[1], .25 * target, .007);
  if (std::string(mode) == "quality") {
    anari::setParameter(s.d, s.renderer, "maxTransparencyDepth", 0);
    anari::commitParameters(s.d, s.renderer);
    near("no budget to pass intervening cutout", s.renderImage()[1], 0., 0.);
  }
  anari::setParameter(s.d, filter, "opacity", 1.f);
  anari::commitParameters(s.d, filter);
  near("no shadow-ray emission through opaque coverage",
      s.renderImage()[1],
      0.,
      0.);
}

// Two placements of the same unit slab: the on-axis optical depths are 18
// (one FP32 step with alpha == 1) and 2, and their product transmits exp(-20).
void hdrTransmission()
{
  LightScene s;
  s.settings("interactive", 64);
  s.coefficients(V3{32, 32, 32}, V3{});
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 32.f);
  s.domain(s.mdl, {-1, -1, 0, 1, 1, 1});
  anari::setParameter(s.d, s.mdl, "stepSize", 2.f);
  anari::commitParameters(s.d, s.mdl);
  const auto group = s.own(anari::newObject<anari::Group>(s.d));
  anari::setParameterArray1D(s.d, group, "volume", &s.mdl, 1);
  anari::commitParameters(s.d, group);
  auto slab = [&](float z, float thickness) {
    auto i = s.own(anari::newObject<anari::Instance>(s.d, "transform"));
    std::array<float, 16> m{
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, thickness, 0, 0, 0, z, 1};
    anariSetParameter(s.d, i, "transform", ANARI_FLOAT32_MAT4, m.data());
    anari::setParameter(s.d, i, "group", group);
    anari::commitParameters(s.d, i);
    return i;
  };
  s.list<anari::Instance>("instance", {slab(1, .5625f), slab(2, .0625f)});
  s.domain(s.emitter, {-.02f, -.02f, 3, .02f, .02f, 4});
  anari::setParameter(s.d, s.source, "j", V3{std::exp(20.f), 0, 0});
  anari::commitParameters(s.d, s.source);
  auto black = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, black, "color", V3{});
  anari::setParameter(s.d, black, "opacity", .5f);
  anari::setParameter(s.d, black, "alphaMode", "blend");
  anari::commitParameters(s.d, black);
  const auto cutout = s.quad(
      black, {{{-1, -1, 2.5f}, {-1, 1, 2.5f}, {1, 1, 2.5f}, {1, -1, 2.5f}}});
  s.surfaces({cutout});
  const auto primary = s.renderImage();
  near("primary HDR emission through two slabs and cutout",
      primary[0],
      .5,
      .001);
  near("HDR radiance does not reopen alpha", primary[3], 1, 1e-6);

  auto mirror = s.own(anari::newObject<anari::Material>(s.d, "mdl"));
  s.code(
      mirror, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::specular_bsdf(tint:color(1))));)mdl");
  const auto plane =
      s.quad(mirror, {{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}});
  s.surfaces({plane, cutout});
  anari::setParameter(s.d, s.camera, "position", V3{0, 0, .5f});
  anari::setParameter(s.d, s.camera, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, s.camera);
  near("reflected HDR emission through the same intervals",
      s.renderImage()[0],
      .5,
      .001);

  s.surfaces({plane});
  const V3 sky{0, 0, std::exp(20.f)};
  anari::setParameterArray2D(s.d, s.env, "radiance", &sky, 1, 1);
  anari::commitParameters(s.d, s.env);
  s.list<anari::Light>("light", {s.env});
  const auto reflection = s.renderImage();
  near("reflected volume source", reflection[0], 1., .001);
  near("reflected HDRI attenuated by both slabs", reflection[2], 1., .001);
  s.list<anari::Light>("light", {});
  s.surfaces({plane, cutout});

  auto white = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, white, "color", V3{1, 1, 1});
  anari::commitParameters(s.d, white);
  anari::setParameter(s.d, plane, "material", white);
  anari::commitParameters(s.d, plane);
  // The slender emitter subtends directions within .01 rad of normal. The
  // on-axis integral of 1/z^2 from 3 to 4 is 1/12 (angular error < .2%).
  const double direct = .5 * .04 * .04 / (12 * pi);
  near("bounded connection retains tiny T",
      s.renderImage()[0],
      direct,
      .015 * direct);

  // Replace both slabs with a black, unit-thick transfer function. Its
  // unit-distance alpha, including the opaque endpoint, governs preview T.
  s.list<anari::Instance>("instance", {});
  s.volumes({s.tf, s.emitter});
  anari::setParameter(s.d, s.tf, "color", V3{});
  anari::setParameter(s.d, s.tf, "opacity", .5f);
  anari::setParameter(s.d, s.tf, "unitDistance", std::log(2.f) / 20.f);
  anari::commitParameters(s.d, s.tf);
  near("bounded connection through TF",
      s.renderImage()[0],
      direct,
      .015 * direct);
  anari::setParameter(s.d, s.tf, "opacity", 1.f);
  anari::setParameter(s.d, s.tf, "unitDistance", 100.f);
  anari::commitParameters(s.d, s.tf);
  near("opaque TF is not a finite tracking extinction",
      s.renderImage()[0],
      0,
      0);
}

void tfWithOffAxisEmitter()
{
  LightScene s;
  s.settings("interactive", 1);
  s.surfaces({}); // TF has no direct-light connection to the off-axis emitter.
  anari::setParameter(s.d, s.tf, "color", V3{1, 0, 0});
  bool ok = true;
  for (bool dense : {false, true}) {
    // Unit slab: faint enough not to pick, or deep enough to hit the old
    // preview early-out while still transmitting 1/2048 of a bright sky.
    anari::setParameter(s.d, s.tf, "opacity", dense ? .5f : .004f);
    anari::setParameter(s.d, s.tf, "unitDistance", dense ? 1.f / 11 : 1.f);
    anari::commitParameters(s.d, s.tf);
    const float T = dense ? 1.f / 2048 : .996f;
    const V3 blue{0, 0, dense ? 2048.f : 1.f};
    anari::setParameterArray2D(s.d, s.env, "radiance", &blue, 1, 1);
    anari::setParameter(s.d, s.env, "visible", true);
    anari::commitParameters(s.d, s.env);
    for (bool sky : {false, true}) {
      if (sky)
        s.list<anari::Light>("light", {s.env});
      else
        s.list<anari::Light>("light", {});
      s.volumes({s.tf});
      const auto off = s.renderImage();
      s.membership(0);
      s.volumes({s.tf, s.emitter});
      const auto on = s.renderImage();
      s.membership(1);
      const V4 want{1 - T, 0, sky ? T * blue[2] : 0, sky ? 1 : 1 - T};
      for (int c = 0; c < 4; ++c)
        ok &= std::abs(off[c] - want[c]) < 1e-4f
            && std::abs(on[c] - off[c]) < 1e-6f;
      printf(
          "%s TF %s: red/blue/alpha without emitter (%g %g %g), with (%g %g %g)\n",
          dense ? "dense" : "faint",
          sky ? "over sky" : "in isolation",
          off[0],
          off[2],
          off[3],
          on[0],
          on[2],
          on[3]);
    }
  }
  require(
      ok, "TF transport must be independent of off-axis emitter registration");
}

void attenuatedThinEmitter()
{
  LightScene s;
  s.settings("interactive", 1);
  s.surfaces({});
  s.coefficients(V3{80, 80, 80}, V3{});
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 80.f);
  s.domain(s.mdl, {-1, -1, 1, 1, 1, 2});
  constexpr float width = 1.f / 1024;
  s.domain(s.emitter, {-1, -1, 3, 1, 1, 3 + width});
  anari::setParameter(s.d, s.source, "j", V3{1e38f, 0, 0});
  anari::commitParameters(s.d, s.source);
  s.volumes({s.mdl, s.emitter});
  for (float step : {width, width / 64}) {
    anari::setParameter(s.d, s.emitter, "stepSize", step);
    anari::commitParameters(s.d, s.emitter);
    near("thin HDR emitter behind deep absorption",
        s.renderImage()[0],
        std::exp(-80.) * width * 1e38,
        .001);
  }
}

void unmatched()
{
  LightScene s;
#ifdef VISRTX_TEST_MDL_PBR
  auto wrapper =
      s.own(anari::newObject<anari::Material>(s.d, "physicallyBased"));
  anari::setParameter(s.d, wrapper, "baseColor", V3{1, 1, 1});
  anari::setParameter(s.d, wrapper, "metallic", 0.f);
  anari::commitParameters(s.d, wrapper);
  anari::setParameter(s.d, s.receiver, "material", wrapper);
  anari::commitParameters(s.d, s.receiver);
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 4096);
    near("PBR wrapper fallback", s.renderImage()[0], diffuseTarget(), .018);
  }
#else
  // Sheen is eval-only in native PBR. A black base with sheen has a nonzero
  // evaluated f*cos but NO continuation. Claiming all of evalBsdf for this
  // receiver would create a positive source where traversal is exactly black.
  anari::setParameter(s.d, s.diffuse, "baseColor", V3{});
  anari::setParameter(s.d, s.diffuse, "sheenColor", V3{1, 1, 1});
  anari::commitParameters(s.d, s.diffuse);
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 64);
    near("unmatched sheen", s.renderImage()[0], 0, 0);
  }
#endif
}
void matteDirect()
{
  LightScene s;
  auto matte = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, matte, "color", V3{1, 1, 1});
  anari::setParameter(s.d, matte, "opacity", .5f);
  anari::setParameter(s.d, matte, "alphaMode", "blend");
  anari::commitParameters(s.d, matte);
  anari::setParameter(s.d, s.receiver, "material", matte);
  anari::commitParameters(s.d, s.receiver);

  // Enlarge the full domain to contain the receiver, but emit only in the
  // original off-camera box: the independent diffuseTarget stays unchanged
  // and the point proposal has no near-field singularity in its integrand.
  s.domain(s.emitter, {-.1f, -.125f, 2.375f, .70f, .125f, 3.125f});
  s.code(s.source,
      R"mdl(mdl 1.10; import ::state::*; export material main()=let {
 float3 p=state::position();
 } in material(volume:material_volume(emission_intensity:
 p.x >= .45 && p.z <= 2.625 ? color(128,0,0) : color(0)));)mdl");
  // Behind the matte, unit length of unit green emission is visible only
  // through null coverage. It is not a matte scattering continuation.
  s.code(s.material, brightSource);
  anari::setParameter(s.d, s.material, "j", V3{0, 1, 0});
  anari::commitParameters(s.d, s.material);
  s.domain(s.mdl, {-.1f, -.1f, 3.5f, .1f, .1f, 4.5f});
  s.volumes({s.emitter, s.mdl});
  for (int depth : {1, 2}) {
    s.settings("quality", 1024, depth);
    const auto c = s.renderImage();
    near("matte direct from containing domain",
        c[0],
        .5 * diffuseTarget(),
        .014);
    near("camera emission through matte cutout", c[1], .5, .008);
  }
}
void diffuseModels()
{
  LightScene s;
  auto mdl = s.own(anari::newObject<anari::Material>(s.d, "mdl"));
  s.code(mdl, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::diffuse_reflection_bsdf(tint:color(1))));)mdl");
  auto matte = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, matte, "color", V3{1, 1, 1});
  anari::commitParameters(s.d, matte);
  for (auto material : {s.diffuse, matte, mdl}) {
    anari::setParameter(s.d, s.receiver, "material", material);
    anari::commitParameters(s.d, s.receiver);
    for (const char *mode : {"quality", "interactive"}) {
      s.settings(mode, 1);
      const auto mean = s.renderImage()[0];
      const auto pixels = anari::map<float>(s.d, s.frame, "channel.color");
      unsigned lit = 0;
      for (unsigned i = 0; i < pixels.width * pixels.height; ++i)
        lit += pixels.data[4 * i] > 0.f;
      anari::unmap(s.d, s.frame, "channel.color");
      printf("%s diffuse %s: %u/256 lit at one spp\n",
          mode,
          material == mdl         ? "MDL"
              : material == matte ? "matte"
                                  : "fixture",
          lit);
      require(lit == 256,
          "diffuse direct sampling lights each unoccluded one-spp receiver");
      near("one-spp diffuse point proposal", mean, diffuseTarget(), .05);
    }
  }
  s.code(mdl, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::weighted_layer(0.5,df::specular_bsdf(tint:color(1)),df::diffuse_reflection_bsdf(tint:color(1)))));)mdl");
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 4096);
    near("mixed MDL fallback retains sampled diffuse half",
        s.renderImage()[0],
        .5 * diffuseTarget(),
        .018);
  }
  // Isolate reflected light through the holes from direct lighting of the wall.
  anari::setParameter(s.d, matte, "color", V3{});
  anari::setParameter(s.d, matte, "opacity", .5f);
  anari::setParameter(s.d, matte, "alphaMode", "blend");
  anari::commitParameters(s.d, matte);
  const auto cutout =
      s.quad(matte, {{{.3f, -1, 1}, {.3f, -1, 4}, {.3f, 1, 4}, {.3f, 1, 1}}});
  s.surfaces({s.receiver, cutout});
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 4096);
    near("unmatched reflection through fractional coverage",
        s.renderImage()[0],
        .25 * diffuseTarget(),
        .013);
  }
}
void reflections()
{
  LightScene s;
  auto mirror = s.own(anari::newObject<anari::Material>(s.d, "mdl"));
  s.code(
      mirror, R"mdl(mdl 1.10; import ::df::*; export material main()= material(
 surface:material_surface(scattering:df::specular_bsdf(tint:color(1))));)mdl");
  const auto plane =
      s.quad(mirror, {{{-5, -5, 1}, {5, -5, 1}, {5, 5, 1}, {-5, 5, 1}}});
  s.surfaces({s.receiver, plane});
  anari::setParameter(s.d, s.camera, "position", V3{0, 0, 2});
  anari::commitParameters(s.d, s.camera);
  const double single = diffuseTarget();
  // A virtual image of the box reflected in z=1 supplies an independent
  // two-bounce reference. Diffuse direct light survives, and the delta
  // replaces the previous ownership tag so the virtual image survives too.
  const double virtualSource = integrateBox([](double x, double y, double z) {
    const double h = 3 - (2 - z), r2 = x * x + y * y + h * h;
    return 128 * h / (pi * r2 * std::sqrt(r2));
  });
  s.settings("quality", 4096, 3);
  near("diffuse then delta", s.renderImage()[0], single + virtualSource, .012);
  anari::setParameter(s.d, s.camera, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, s.camera);
  near("delta then diffuse", s.renderImage()[0], single, .012);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(s.d, s.renderer);
  near("delta then terminal diffuse", s.renderImage()[0], 0., 0.);
  s.domain(s.emitter, {-.25f, -.25f, 2.125f, .25f, .25f, 2.375f});
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 16, 2);
    near("mirror sees bounded source", s.renderImage()[0], 32., .015);
  }
  s.code(mirror, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::specular_bsdf(tint:color(1e-9))));)mdl");
  anari::setParameter(s.d, s.source, "j", V3{4e9f, 0, 0});
  anari::commitParameters(s.d, s.source);
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 1, 2);
    near("dim mirror sees HDR volume", s.renderImage()[0], 1., .001);
  }
}

void weightedHdrConnection()
{
  LightScene s;
  constexpr float scale = 4096.f;
  constexpr float opacity = 1e-4f;
  Box box = sourceBox;
  for (float &coord : box)
    coord *= scale;
  s.domain(s.emitter, box);
  auto matte = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, matte, "color", V3{1, 1, 1});
  anari::setParameter(s.d, matte, "alphaMode", "blend");
  anari::setParameter(s.d, matte, "opacity", opacity);
  anari::commitParameters(s.d, matte);
  const auto receiver = s.quad(matte, {{{-scale, -scale, 3 * scale},
      {-scale, scale, 3 * scale}, {scale, scale, 3 * scale},
      {scale, -scale, 3 * scale}}});
  s.surfaces({receiver});
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 256, 1);
    auto render = [&](float source) {
      anari::setParameter(s.d, s.source, "j", V3{source, 0, 0});
      anari::commitParameters(s.d, s.source);
      return s.renderImage()[0];
    };
    const double control = render(1.f);
    require(control > opacity * (std::numeric_limits<float>::max() / 1e38),
        "fixture needs an overflowing unweighted light connection");
    const double expected = control * double(1e38f);
    near("HDR connection attenuated by receiver opacity",
        render(1e38f), expected, .02 * expected);
  }
}

void weightedHdrPreview()
{
  LightScene s;
  s.settings("interactive", 1);
  s.domain(s.emitter, {-.25f, -.25f, 2, .25f, .25f, 6});
  anari::setParameter(s.d, s.source, "j", V3{1e38f, 0, 0});
  anari::commitParameters(s.d, s.source);
  auto black = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, black, "color", V3{});
  anari::setParameter(s.d, black, "opacity", .75f);
  anari::setParameter(s.d, black, "alphaMode", "blend");
  anari::commitParameters(s.d, black);
  const auto cutout = s.quad(
      black, {{{-1, -1, 1}, {-1, 1, 1}, {1, 1, 1}, {1, -1, 1}}});
  s.surfaces({cutout});
  near("HDR camera march attenuated by remaining coverage",
      s.renderImage()[0], 1e38, 2e35);

  auto mirror = s.own(anari::newObject<anari::Material>(s.d, "mdl"));
  s.code(mirror, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::specular_bsdf(tint:color(1))),
 geometry:material_geometry(cutout_opacity:.5));)mdl");
  const auto plane = s.quad(
      mirror, {{{-1, -1, 0}, {1, -1, 0}, {1, 1, 0}, {-1, 1, 0}}});
  s.surfaces({plane});
  anari::setParameter(s.d, s.camera, "position", V3{0, 0, .5f});
  anari::setParameter(s.d, s.camera, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.renderer, "fogMode", "linear");
  anari::setParameter(s.d, s.renderer, "fogStart", 0.f);
  anari::setParameter(s.d, s.renderer, "fogEnd", 1.f);
  anari::setParameter(s.d, s.renderer, "fogColor", V3{});
  anari::setParameter(s.d, s.renderer, "fogColorSource", "constant");
  anari::commitParameters(s.d, s.renderer);
  const auto reflection = s.renderImage();
  near("HDR reflection weighted by surface alpha and fog", reflection[0], 1e38, 2e35);
  near("HDR reflection leaves surface alpha unchanged", reflection[3], .5, .001);
}

void weightedHdrScatter()
{
  LightScene s;
  constexpr float scale = 16384.f;
  constexpr float opacity = .9999f;
  Box box = sourceBox;
  for (float &coord : box)
    coord *= scale;
  s.domain(s.emitter, box);
  s.phaseReceiver();
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 8.f / scale);
  s.coefficients({}, V3{8.f / scale, 8.f / scale, 8.f / scale});
  s.domain(s.mdl, {-.01f * scale, -.25f * scale, 2.95f * scale,
      .01f * scale, .25f * scale, 3.05f * scale});
  anari::setParameter(s.d, s.mdl, "stepSize", .025f * scale);
  anari::commitParameters(s.d, s.mdl);
  auto black = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, black, "color", V3{});
  anari::setParameter(s.d, black, "alphaMode", "blend");
  anari::setParameter(s.d, black, "opacity", opacity);
  anari::commitParameters(s.d, black);
  const auto cutout = s.quad(black,
      {{{-scale, -scale, scale}, {-scale, scale, scale},
          {scale, scale, scale}, {scale, -scale, scale}}});
  s.surfaces({cutout});
  s.settings("interactive", 64);
  auto render = [&](float source) {
    anari::setParameter(s.d, s.source, "j", V3{source, 0, 0});
    anari::commitParameters(s.d, s.source);
    return s.renderImage()[0];
  };
  const double control = render(1.f);
  require(control > (1.f - opacity) * (std::numeric_limits<float>::max() / 1e38),
      "fixture needs an overflowing unweighted scatter connection");
  const double expected = control * double(1e38f);
  near("HDR single scatter weighted by camera coverage", render(1e38f),
      expected, .03 * expected);
}

void reflectedTransferFunction()
{
  LightScene s;
  auto mirror = s.own(anari::newObject<anari::Material>(s.d, "mdl"));
  s.code(mirror, R"mdl(mdl 1.10; import ::df::*; export material main()=material(
 surface:material_surface(scattering:df::specular_bsdf(tint:color(1))));)mdl");
  const auto plane =
      s.quad(mirror, {{{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}}});
  anari::setParameter(s.d, s.camera, "position", V3{0, 0, 1.5f});
  anari::setParameter(s.d, s.camera, "direction", V3{0, 0, -1});
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.tf, "opacity", 1.f);
  anari::setParameter(s.d, s.tf, "color", V3{1, 0, 0});
  anari::commitParameters(s.d, s.tf);
  s.volumes({s.tf});
  s.surfaces({plane});
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, 1);
    near("reflected opaque red TF", s.renderImage()[0], 1., .001);
  }
  auto black = s.own(anari::newObject<anari::Material>(s.d, "matte"));
  anari::setParameter(s.d, black, "color", V3{});
  anari::setParameter(s.d, black, "opacity", .5f);
  anari::setParameter(s.d, black, "alphaMode", "blend");
  anari::commitParameters(s.d, black);
  const auto cutout = s.quad(black,
      {{{-1, -1, 1.75f}, {-1, 1, 1.75f}, {1, 1, 1.75f}, {1, -1, 1.75f}}});
  s.surfaces({plane, cutout});
  near("reflected TF beyond cutout", s.renderImage()[0], .5, .001);
}
void containing()
{
  LightScene s;
  anari::setParameter(s.d, s.source, "j", V3{1, 1, 1});
  anari::commitParameters(s.d, s.source);
  // Full cube, a receiver at the center of the top face, and then strictly
  // inside. A cosine sample's chord ends on the first of the three faces.
  double indirect = 0.;
  constexpr int n = 128;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const double mu = std::sqrt((i + .5) / n), phi = 2 * pi * (j + .5) / n,
                   sine = std::sqrt(1 - mu * mu);
      indirect += .5
          / std::max({mu,
              sine * std::abs(std::cos(phi)),
              sine * std::abs(std::sin(phi))})
          / (n * n);
    }
  for (float upper : {3.f, 3.125f}) {
    s.domain(s.emitter, {-.5f, -.5f, 2.5f, .5f, .5f, upper});
    s.settings("quality", 256);
    near("closed containing box is traversal-owned",
        s.renderImage()[0],
        .5 + indirect,
        .006);
  }
  s.settings("interactive", 128);
  const float value = s.renderImage()[0];
  require(std::isfinite(value) && value > .7f,
      "preview cannot drop containing source without a complementary traversal");
}
} // namespace
int main(int argc, char **argv)
{
  try {
    const std::string group = argc == 2 ? argv[1] : "";
    require(argc == 1
            || (argc == 2
                && (group == "visibility" || group == "transmission"
                    || group == "diffuse" || group == "reflection")),
        "usage: TestMdlVolumeLightPaths [visibility|transmission|diffuse|reflection]");
    if (group.empty() || group == "transmission") {
      tfWithOffAxisEmitter();
      attenuatedThinEmitter();
      hdrTransmission();
    }
    if (group.empty() || group == "visibility") {
      visibility("quality");
      visibility("interactive");
      containing();
    }
    if (group.empty() || group == "diffuse") {
      weightedHdrConnection();
      weightedHdrScatter();
      matteDirect();
      unmatched();
      diffuseModels();
    }
    if (group.empty() || group == "reflection") {
      weightedHdrPreview();
      reflectedTransferFunction();
      reflections();
    }
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
