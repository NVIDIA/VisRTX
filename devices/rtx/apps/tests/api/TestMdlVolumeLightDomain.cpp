// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeLightScene.h"

namespace {
void instances()
{
  LightScene s;
  const double single = diffuseTarget();
  s.settings("quality", 256);
  s.domain(s.emitter, {-.25f, -.5f, -1, .25f, .5f, 1});
  auto group = s.own(anari::newObject<anari::Group>(s.d));
  anari::setParameterArray1D(s.d, group, "volume", &s.emitter, 1);
  anari::commitParameters(s.d, group);
  // Same registry entries and *user IDs* in both records. The two transformed
  // boxes are congruent, at symmetric locations, with negative determinant.
  auto place = [&](float x) {
    auto i = anari::newObject<anari::Instance>(s.d, "transform");
    std::array<float, 16> m{
        -.5f, 0, 0, 0, 0, .25f, 0, 0, 0, 0, .125f, 0, x, 0, 2.5f, 1};
    anariSetParameter(s.d, i, "transform", ANARI_FLOAT32_MAT4, m.data());
    anari::setParameter(s.d, i, "group", group);
    anari::setParameter(s.d, i, "id", 17u);
    anari::commitParameters(s.d, i);
    return i;
  };
  auto a = place(.575f), b = place(-.575f);
  s.volumes({});
  s.list<anari::Instance>("instance", {a, b});
  near("two reflected instances", s.renderImage()[0], 2 * single, .015);
  s.membership(2);
  std::array<float, 16> singular{
      0, 0, 0, 0, 0, .25f, 0, 0, 0, 0, .125f, 0, .575f, 0, 2.5f, 1};
  anariSetParameter(s.d, a, "transform", ANARI_FLOAT32_MAT4, singular.data());
  anari::commitParameters(s.d, a);
  near("singular placement excluded before normalization",
      s.renderImage()[0],
      single,
      .01);
  s.membership(1);
  s.list<anari::Instance>("instance", {b});
  anari::release(s.d, a);
  near("instance removed and released", s.renderImage()[0], single, .01);
  s.membership(1);
  anari::setParameter(s.d, s.emitter, "visible", false);
  anari::commitParameters(s.d, s.emitter);
  near("hidden emitter", s.renderImage()[0], 0, 0);
  s.membership(0);
  anari::setParameter(s.d, s.emitter, "visible", true);
  anari::commitParameters(s.d, s.emitter);
  anari::setParameter(s.d, s.source, "j", V3{});
  anari::commitParameters(s.d, s.source);
  near("black bound argument", s.renderImage()[0], 0, 0);
  s.membership(0);
  anari::setParameter(s.d, s.source, "j", V3{128, 0, 0});
  anari::commitParameters(s.d, s.source);
  near("re-enabled bound argument", s.renderImage()[0], single, .01);
  s.membership(1);
  // Reuse a vacated slot, without a user ID or material-identity distinction.
  auto c = place(.575f);
  s.list<anari::Instance>("instance", {b, c});
  near("slot reused", s.renderImage()[0], 2 * single, .015);
  s.membership(2);
  s.code(s.source,
      R"mdl(mdl 1.10; import ::state::*; import ::math::*; export material main()=let {
 float3 p=state::position();
 float3 local=state::transform_point(state::coordinate_internal,state::coordinate_object,p);
 } in material(volume:material_volume(emission_intensity: math::abs(local.z)>1.01 ? color(0) : p.x>0 ? color(128,0,0) : color(0,128,0)));)mdl");
  const auto colored = s.renderImage();
  near("right transformed point state", colored[0], single, .013);
  near("left transformed point state", colored[1], single, .013);
  s.code(s.source,
      R"mdl(mdl 1.10; export material main(uniform float value=0.)=material(volume:material_volume(emission_intensity:color(value)));)mdl");
  near("black scalar-to-color argument", s.renderImage()[0], 0, 0);
  s.membership(0);
  anari::setParameter(s.d, s.source, "value", 128.f);
  anari::commitParameters(s.d, s.source);
  near("live scalar-to-color argument", s.renderImage()[0], 2 * single, .015);
  s.membership(2);
  s.list<anari::Instance>("instance", {});
  anari::release(s.d, b);
  anari::release(s.d, c);
  s.volumes({s.tf});
  s.renderImage();
  s.membership(0);
  s.volumes({s.mdl});
  s.renderImage();
  s.membership(0);
}

void fieldResources()
{
  LightScene s;
  s.settings("interactive", 256);
  // All source factors are evaluated by the sampled-point callable. Unknown
  // varying IR must stay in the proposal even when the entire image is zero.
  s.code(s.source,
      R"mdl(mdl 1.10; import ::tex::*; import ::scene::*; import ::state::*;
export material main(uniform texture_2d image=texture_2d())=material(volume:material_volume(
 emission_intensity:128*state::animation_time()*scene::data_lookup_float("scale",0.25)
     *scene::data_lookup_float("fuel",1.0)*tex::lookup_color(image,float2(0.5))));)mdl");
  auto image = s.own(anari::newArray2D(s.d, ANARI_FLOAT32_VEC3, 1, 1));
  auto texel = [&](float v) {
    *static_cast<V3 *>(anariMapArray(s.d, image)) = V3{v, v, v};
    anariUnmapArray(s.d, image);
  };
  texel(1);
  auto sampler = s.own(anari::newObject<anari::Sampler>(s.d, "image2D"));
  anari::setParameter(s.d, sampler, "image", image);
  anari::commitParameters(s.d, sampler);
  anari::setParameter(s.d, s.source, "image", sampler);
  anari::commitParameters(s.d, s.source);
  std::array<float, 8> values;
  values.fill(1.f);
  anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 2);
  anari::setParameter(s.d, s.field, "origin", V3{.45f, -.125f, 2.375f});
  anari::setParameter(s.d, s.field, "spacing", V3{.25f, .25f, .25f});
  anari::commitParameters(s.d, s.field);
  anari::unsetParameter(s.d, s.emitter, "extent");
  anari::unsetParameter(s.d, s.emitter, "stepSize");
  anari::setParameter(s.d, s.emitter, "value", s.field);
  anari::setParameter(s.d, s.emitter, "fieldName", "scale");
  anari::commitParameters(s.d, s.emitter);
  const double single = diffuseTarget();
  near("zero-time varying source", s.renderImage()[0], 0, 0);
  s.membership(1);
  anari::setParameter(s.d, s.frame, "mdl.animationTime", 1.f);
  anari::commitParameters(s.d, s.frame);
  near("live time and bound scalar", s.renderImage()[0], single, .01);
  auto fuel = s.own(anari::newObject<anari::SpatialField>(s.d, "structuredRegular"));
  std::array<float, 8> fuelValues;
  fuelValues.fill(.5f);
  anari::setParameterArray3D(s.d, fuel, "data", fuelValues.data(), 2, 2, 2);
  anari::setParameter(s.d, fuel, "origin", V3{.45f, -.125f, 2.375f});
  anari::setParameter(s.d, fuel, "spacing", V3{.25f, .25f, .25f});
  anari::commitParameters(s.d, fuel);
  anari::setParameter(s.d, s.emitter, "sceneData.fuel", fuel);
  anari::commitParameters(s.d, s.emitter);
  near("auxiliary field changes sampled-point lighting", s.renderImage()[0],
      .5 * single, .01);
  s.membership(1);
  anari::unsetParameter(s.d, s.emitter, "sceneData.fuel");
  anari::commitParameters(s.d, s.emitter);
  near("removed auxiliary defaults again", s.renderImage()[0], single, .01);
  texel(.5f);
  near("texture array edit", s.renderImage()[0], .5 * single, .01);
  Box roi = sourceBox;
  roi[4] = 0.f;
  anariSetParameter(s.d, s.field, "roi", ANARI_FLOAT32_BOX3, roi.data());
  anari::commitParameters(s.d, s.field);
  near("half box ROI: no redraw", s.renderImage()[0], .25 * single, .01);
  roi[1] = 2.f;
  roi[4] = 3.f;
  anariSetParameter(s.d, s.field, "roi", ANARI_FLOAT32_BOX3, roi.data());
  anari::commitParameters(s.d, s.field);
  near("disjoint ROI", s.renderImage()[0], 0, 0);
  s.membership(1);
  anari::unsetParameter(s.d, s.field, "roi");
  values.fill(.5f);
  anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 2);
  anari::commitParameters(s.d, s.field);
  near("edited field", s.renderImage()[0], .25 * single, .01);
  values.fill(std::numeric_limits<float>::quiet_NaN());
  anari::setParameterArray3D(s.d, s.field, "data", values.data(), 2, 2, 2);
  anari::commitParameters(s.d, s.field);
  near("missing sample has no source", s.renderImage()[0], 0., 0.);
  anari::unsetParameter(s.d, s.emitter, "value");
  s.domain(s.emitter, sourceBox);
  near("extent-only lookup fallback", s.renderImage()[0], .125 * single, .01);
}
// The probes configuration also runs this with a truncated proposal. The
// two sources share a material implementation and user ID, but not a local
// domain index. Green must survive on traversal if its slot isn't registered.
void partition(bool partial)
{
  LightScene s;
  s.code(s.material, brightSource);
  anari::setParameter(s.d, s.material, "j", V3{0, 128, 0});
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.source, "j", V3{128, 0, 0});
  anari::commitParameters(s.d, s.source);
  anari::setParameter(s.d, s.emitter, "id", 17u);
  anari::commitParameters(s.d, s.emitter);
  auto left = sourceBox;
  left[0] = -sourceBox[3];
  left[3] = -sourceBox[0];
  s.domain(s.mdl, left);
  s.volumes({s.emitter, s.mdl});
  for (const char *mode : {"quality", "interactive"}) {
    s.settings(mode, partial ? 4096 : 128);
    const auto c = s.renderImage();
    s.membership(partial ? 1 : 2);
    near("registered source", c[0], diffuseTarget(), .014);
    near("second domain retains its own support", c[1], diffuseTarget(), .018);
  }
}
} // namespace
int main(int argc, char **argv)
{
  try {
    if (argc == 2 && std::string(argv[1]) == "--partial-snapshot") {
      puts("--partial-snapshot requires VISRTX_TEST_VOLUME_LIGHT_MODE=probes");
      partition(true);
      return 0;
    }
    require(argc == 1, "unknown domain test mode");
    partition(false);
    instances();
    fieldResources();
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
