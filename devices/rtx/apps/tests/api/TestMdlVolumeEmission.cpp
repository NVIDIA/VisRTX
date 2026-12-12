// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MdlVolumeTestScene.h"

namespace {
constexpr V3 J{.4f, .25f, .1f};
constexpr V4 BACKGROUND{.15f, .3f, .2f, 1.f};

void extent(Scene &s, float z, float length)
{
  const float box[6] = {-1, -1, z, 1, 1, z + length};
  anari::unsetParameter(s.d, s.mdl, "value");
  anari::unsetParameter(s.d, s.mdl, "fieldName");
  anariSetParameter(s.d, s.mdl, "extent", ANARI_FLOAT32_BOX3, box);
  // Deliberately not a divisor of the slab length.
  anari::setParameter(s.d, s.mdl, "stepSize", .37f);
  anari::commitParameters(s.d, s.mdl);
}

void check(const char *label, V4 actual, V4 expected, float tol)
{
  for (int c = 0; c < 4; ++c) {
    if (!(std::abs(actual[c] - expected[c]) < tol)) {
      fprintf(stderr,
          "%s channel %d: got %g, expected %g +/- %g\n",
          label,
          c,
          actual[c],
          expected[c],
          tol);
      throw std::runtime_error(label);
    }
  }
}

void noFirstHit(Scene &s)
{
  auto depth = anari::map<float>(s.d, s.frame, "channel.depth");
  auto id = anari::map<unsigned>(s.d, s.frame, "channel.objectId");
  auto normal = anari::map<V3>(s.d, s.frame, "channel.normal");
  require(depth.data && id.data && normal.data, "valid first-hit channels");
  for (unsigned i = 0; i < 256; ++i)
    require(
        depth.data[i] == 12.f && id.data[i] == ~0u && normal.data[i] == V3{},
        "clear emission must not create a first hit");
  anari::unmap(s.d, s.frame, "channel.normal");
  anari::unmap(s.d, s.frame, "channel.objectId");
  anari::unmap(s.d, s.frame, "channel.depth");
}

void homogeneous(Scene &s, float length, float tol)
{
  for (float sigma : {0.f, 1e-8f, .8f}) {
    s.coefficients({sigma, sigma, sigma}, {});
    anari::setParameter(s.d, s.mdl, "extinctionMajorant", sigma);
    anari::commitParameters(s.d, s.mdl);
    const float T = std::exp(-sigma * length);
    const float integral =
        sigma ? -std::expm1(-sigma * length) / sigma : length;
    for (float alpha : {0.f, 1.f}) {
      V4 bg = BACKGROUND;
      bg[3] = alpha;
      anari::setParameter(s.d, s.renderer, "background", bg);
      anari::commitParameters(s.d, s.renderer);
      V4 want = {0, 0, 0, 1.f - T * (1.f - alpha)};
      for (int c = 0; c < 3; ++c)
        want[c] = T * bg[c] + J[c] * integral;
      check("slab radiance and coverage", s.image(s.mdl), want, tol);
      if (sigma == 0.f)
        noFirstHit(s);
    }
  }
}

void indirect(Scene &s)
{
  // This emitter lies behind the camera, reached only by the mirror ray.
  extent(s, -3, 1);
  auto quad = anari::newObject<anari::Geometry>(s.d, "quad");
  auto material = anari::newObject<anari::Material>(s.d, "physicallyBased");
  auto surface = anari::newObject<anari::Surface>(s.d);
  const V3 vertices[] = {{-2, -2, 1}, {-2, 2, 1}, {2, 2, 1}, {2, -2, 1}};
  anari::setParameterArray1D(s.d, quad, "vertex.position", vertices, 4);
  anari::commitParameters(s.d, quad);
  anari::setParameter(s.d, material, "baseColor", V3{.75f, .75f, .75f});
  anari::setParameter(s.d, material, "metallic", 1.f);
  anari::setParameter(s.d, material, "roughness", 0.f);
  anari::commitParameters(s.d, material);
  anari::setParameter(s.d, surface, "geometry", quad);
  anari::setParameter(s.d, surface, "material", material);
  anari::commitParameters(s.d, surface);
  anari::setParameterArray1D(s.d, s.world, "surface", &surface, 1);
  anari::commitParameters(s.d, s.world);
  check("emitter in mirror", s.image(s.mdl), {.3f, .1875f, .075f, 1.f}, .04f);
  anari::unsetParameter(s.d, s.world, "surface");
  anari::commitParameters(s.d, s.world);
  anari::release(s.d, surface);
  anari::release(s.d, material);
  anari::release(s.d, quad);

  // At depth one only the primary free flight contributes. With another
  // bounce a conservative scatterer sees the source again, with no lights.
  extent(s, 2, 1);
  s.coefficients({}, {1, 1, 1});
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 1.f);
  anari::commitParameters(s.d, s.mdl);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 1);
  anari::commitParameters(s.d, s.renderer);
  const auto primary = s.image(s.mdl);
  const float a = 1.f - std::exp(-1.f);
  check("emission before scatter",
      primary,
      {J[0] * a, J[1] * a, J[2] * a, a},
      .04f);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 2);
  anari::commitParameters(s.d, s.renderer);
  const auto bounced = s.image(s.mdl);
  for (int c = 0; c < 3; ++c)
    require(bounced[c] > primary[c] + .1f * J[c], "post-scatter emission");
}

void hdrMirror(const char *mode)
{
  Scene s;
  s.mode(mode);
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.renderer, "maxRayDepth", 2);
  anari::setParameter(s.d, s.renderer, "pixelSamples", 1);
  anari::commitParameters(s.d, s.renderer);
  extent(s, -6.f, 4.f);
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
export material main(uniform color j=color(0))=material(
 volume:material_volume(emission_intensity:j));)mdl");
  anari::setParameter(s.d, s.material, "j", V3{1e38f, 0, 0});
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 0.f);
  anari::commitParameters(s.d, s.mdl);
  auto mirror = anari::newObject<anari::Material>(s.d, "mdl");
  anari::setParameter(s.d, mirror, "sourceType", "code");
  anari::setParameter(s.d, mirror, "source", R"mdl(mdl 1.10;
import ::df::*;
export material main()=material(surface:material_surface(
 scattering:df::specular_bsdf(tint:color(1e-30))));)mdl");
  anari::commitParameters(s.d, mirror);
  auto quad = anari::newObject<anari::Geometry>(s.d, "quad");
  const V3 vertices[] = {{-2, -2, 1}, {-2, 2, 1}, {2, 2, 1}, {2, -2, 1}};
  anari::setParameterArray1D(s.d, quad, "vertex.position", vertices, 4);
  anari::commitParameters(s.d, quad);
  auto surface = anari::newObject<anari::Surface>(s.d);
  anari::setAndReleaseParameter(s.d, surface, "geometry", quad);
  anari::setAndReleaseParameter(s.d, surface, "material", mirror);
  anari::commitParameters(s.d, surface);
  anari::setParameterArray1D(s.d, s.world, "surface", &surface, 1);
  anari::release(s.d, surface);
  anari::commitParameters(s.d, s.world);
  const auto color = s.image(s.mdl);
  printf("%s weighted HDR mirror: %g (expected 4e8)\n", mode, color[0]);
  require(std::isfinite(color[0]) && std::abs(color[0] / 4e8f - 1.f) < .002f,
      "unweighted emission overflow must not damage finite reflected radiance");
  require(color[1] == 0.f && color[2] == 0.f && color[3] > .999f,
      "HDR reflection does not leak other lanes or change primary coverage");
}

void run(const char *mode)
{
  Scene s;
  s.mode(mode);
  const bool quality = std::string(mode) == "quality";
  const float tol = quality ? .04f : .015f;
  anari::setParameter(s.d, s.renderer, "pixelSamples", quality ? 128 : 8);
  anari::commitParameters(s.d, s.renderer);
  anari::unsetParameter(s.d, s.world, "light");
  anari::commitParameters(s.d, s.world);
  anari::setParameter(s.d, s.camera, "far", 12.f);
  anari::commitParameters(s.d, s.camera);
  anari::setParameter(s.d, s.frame, "channel.normal", ANARI_FLOAT32_VEC3);
  anari::setParameter(s.d, s.frame, "channel.depth", ANARI_FLOAT32);
  anari::setParameter(s.d, s.frame, "channel.objectId", ANARI_UINT32);
  anari::commitParameters(s.d, s.frame);
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::state::*;
export material main(uniform color absorption=color(0), uniform color scattering=color(0),
    uniform color j=color(0), uniform float slope=0.0) = material(volume:material_volume(
    absorption_coefficient:absorption, scattering_coefficient:scattering,
    emission_intensity:state::position().z >= 3.5 ? j*(1.0+slope) : j));)mdl");
  anari::setParameter(s.d, s.material, "j", J);
  anari::commitParameters(s.d, s.material);
  homogeneous(s, 1, tol); // field-backed
  extent(s, 2, 2);
  homogeneous(s, 2, tol);
  s.coefficients({}, {});
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 0.f);
  anari::commitParameters(s.d, s.mdl);
  anari::setParameter(s.d, s.renderer, "background", V4{});
  anari::commitParameters(s.d, s.renderer);
  anari::setParameter(s.d, s.material, "slope", 2.f);
  anari::commitParameters(s.d, s.material);
  // Only the final half unit emits at 3*j. A midpoint or collision-only
  // probe misses it in vacuum. With extinction it is behind 1.5 units of fog.
  check("varying source", s.image(s.mdl), {1.2f, .75f, .3f, 0}, tol);
  s.coefficients({1, 1, 1}, {});
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", 1.f);
  anari::commitParameters(s.d, s.mdl);
  const float alpha = 1.f - std::exp(-2.f);
  const float integral = alpha + 2.f * (std::exp(-1.5f) - std::exp(-2.f));
  check("attenuated varying source",
      s.image(s.mdl),
      {J[0] * integral, J[1] * integral, J[2] * integral, alpha},
      tol);
  s.coefficients({}, {});
  anari::setParameter(s.d, s.material, "j", V3{});
  anari::commitParameters(s.d, s.material);
  check("emission disabled", s.image(s.mdl), {}, .001f);
  // A bad runtime channel stops the segment, not just that color channel.
  anari::setParameter(s.d, s.material, "j", V3{1.f, -1.f, .5f});
  anari::commitParameters(s.d, s.material);
  check("invalid emission", s.image(s.mdl), {}, .001f);
  if (quality) {
    anari::setParameter(s.d, s.material, "j", J);
    anari::setParameter(s.d, s.material, "slope", 0.f);
    anari::commitParameters(s.d, s.material);
    indirect(s);
    // At this translation most real flights are shorter than one ULP of
    // the absolute depth. Their lengths must still contribute to the source.
    extent(s, 65536.f, 1.f);
    anari::setParameter(s.d, s.camera, "far", 65540.f);
    anari::commitParameters(s.d, s.camera);
    anari::setParameter(s.d, s.mdl, "extinctionMajorant", 1024.f);
    anari::commitParameters(s.d, s.mdl);
    anari::setParameter(s.d, s.material, "j", V3{1024, 512, 256});
    s.coefficients({1024, 1024, 1024}, {});
    check("short flight at large entry depth",
        s.image(s.mdl),
        {1.f, .5f, .25f, 1.f},
        tol);
  }
}
} // namespace

int main()
{
  try {
    hdrMirror("quality");
    hdrMirror("interactive");
    run("interactive");
    run("quality");
    puts("MDL volume segment emission: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
