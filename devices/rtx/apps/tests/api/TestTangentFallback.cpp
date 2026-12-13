// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <anari/anari_cpp.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "DeviceTestArray.h"

using vec2 = std::array<float, 2>;
using vec3 = std::array<float, 3>;
using vec4 = std::array<float, 4>;
using mat4 = std::array<float, 16>;
using uvec2 = std::array<unsigned int, 2>;

static bool deviceInputs = false;
static constexpr vec3 TILT_U{0.6f, 0.f, 0.8f};
static constexpr vec3 TILT_V{0.f, 0.6f, 0.8f};
static constexpr vec3 TILT_NEG_U{-0.6f, 0.f, 0.8f};
static constexpr vec3 TILT_NEG_V{0.f, -0.6f, 0.8f};
static constexpr vec3 FLAT{0.f, 0.f, 1.f};
static constexpr mat4 SWAP_UV{0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
// +90 degrees around Z, maps (0.5,0.5) to (1,1.5).
static constexpr mat4 ROTATE_INSTANCE{
    0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1.5f, 1, 0, 1};
static constexpr mat4 MIRROR_INSTANCE{
    -2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1};

static void statusFunc(const void *,
    ANARIDevice,
    ANARIObject,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *message)
{
  if (severity <= ANARI_SEVERITY_ERROR) {
    fprintf(stderr, "%s\n", message);
    std::exit(1);
  }
}

struct GeometryCase
{
  bool quad{false};
  bool authored{false};
  bool bilinearUV{false};
  const mat4 *instance{nullptr};
  bool distortedChart{false};
  bool backFace{false};
  bool trapezoid{false};
};

static anari::Geometry makeGeometry(ANARIDevice d, const GeometryCase &c)
{
  // A unit XY patch. attribute0 is a decoy for the native normal samplers;
  // attribute1 follows XY and attribute2 has +U along +Y and +V along -X.
  const std::vector<vec3> p{
      {0, 0, 0}, {c.trapezoid ? 2.f : 1.f, 0, 0}, {1, 1, 0}, {0, 1, 0}};
  const std::vector<vec2> xy{
      {0, 0}, {1, 0}, {1, 1}, c.distortedChart ? vec2{-1, 0.25f} : vec2{0, 1}};
  const std::vector<vec2> yNegX{{0, 0}, {0, -1}, {1, -1}, {1, 0}};
  const std::vector<vec2> negYX{{0, 0}, {0, 1}, {-1, 1}, {-1, 0}};
  auto g = anari::newObject<anari::Geometry>(d, c.quad ? "quad" : "triangle");
  setTestArray(d, g, "vertex.position", p, deviceInputs, 1);
  setTestArray(
      d, g, "vertex.attribute0", c.bilinearUV ? xy : negYX, deviceInputs);
  // For triangles the vertex chart intentionally disagrees with its
  // face-varying override; use the same precedence as the sampler.
  if (c.quad) {
    setTestArray(d,
        g,
        "vertex.attribute1",
        c.bilinearUV ? std::vector<vec2>{{0, 0}, {1, 0}, {1, 2}, {0, 1}} : xy,
        deviceInputs);
  } else {
    const std::vector<std::array<unsigned int, 3>> indices{
        {0, 1, 2}, {0, 2, 3}};
    const std::vector<vec2> corners{xy[0], xy[1], xy[2], xy[0], xy[2], xy[3]};
    setTestArray(d, g, "primitive.index", indices, deviceInputs);
    setTestArray(d, g, "vertex.attribute1", negYX, deviceInputs);
    setTestArray(d, g, "faceVarying.attribute1", corners, deviceInputs);
    if (c.distortedChart)
      setTestArray(
          d, g, "vertex.normal", std::vector<vec3>(4, FLAT), deviceInputs);
  }
  setTestArray(d, g, "vertex.attribute2", yNegX, deviceInputs);
  setTestArray(
      d, g, "vertex.attribute3", std::vector<vec2>(4, {0, 0}), deviceInputs);
  if (c.authored) {
    std::vector<vec4> tangents(
        c.quad ? 4 : 6, {1, 0, 0, c.backFace ? -1.f : 1.f});
    if (c.distortedChart) {
      // A separate, analytic frame for each face of the distorted chart.
      const vec4 otherFace{0.31622777f, -0.9486833f, 0.f, 1.f};
      tangents = {tangents[0],
          tangents[1],
          tangents[2],
          otherFace,
          otherFace,
          otherFace};
    }
    setTestArray(d,
        g,
        c.quad ? "vertex.tangent" : "faceVarying.tangent",
        tangents,
        deviceInputs);
  }
  anari::commitParameters(d, g);
  return g;
}

static void setMap(ANARIDevice d,
    anari::Material m,
    const char *name,
    const char *attribute,
    const vec3 &sample,
    const mat4 *inTransform = nullptr)
{
  auto s = anari::newObject<anari::Sampler>(d, "image2D");
  anari::setParameter(d, s, "inAttribute", attribute);
  if (inTransform)
    anari::setParameter(
        d, s, "inTransform", ANARI_FLOAT32_MAT4, inTransform->data());
  anari::setParameterArray2D(d, s, "image", &sample, 1, 1);
  anari::commitParameters(d, s);
  anari::setAndReleaseParameter(d, m, name, s);
}

static anari::Surface makeSurface(
    ANARIDevice d, anari::Geometry geometry, anari::Material material)
{
  auto surface = anari::newObject<anari::Surface>(d);
  anari::setParameter(d, surface, "geometry", geometry);
  anari::setParameter(d, surface, "material", material);
  anari::commitParameters(d, surface);
  return surface;
}

static anari::Instance makeInstance(
    ANARIDevice d, anari::Surface surface, const mat4 &transform)
{
  auto group = anari::newObject<anari::Group>(d);
  anari::setParameterArray1D(d, group, "surface", &surface, 1);
  anari::commitParameters(d, group);
  auto instance = anari::newObject<anari::Instance>(d, "transform");
  anari::setAndReleaseParameter(d, instance, "group", group);
  anari::setParameter(
      d, instance, "transform", ANARI_FLOAT32_MAT4, transform.data());
  anari::commitParameters(d, instance);
  return instance;
}

static anari::Frame makeFrame(ANARIDevice d,
    anari::World world,
    vec2 point,
    float height,
    bool backFace = false,
    const char *debugMethod = nullptr)
{
  const float side = backFace ? -1.f : 1.f;
  auto light = anari::newObject<anari::Light>(d, "directional");
  anari::setParameter(d, light, "direction", vec3{-0.2f, -0.7f, -0.7f * side});
  anari::setParameter(d, light, "irradiance", 2.f);
  anari::commitParameters(d, light);
  anari::setParameterArray1D(d, world, "light", &light, 1);
  anari::release(d, light);
  anari::commitParameters(d, world);
  auto camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(
      d, camera, "position", vec3{point[0], point[1], 2.f * side});
  anari::setParameter(d, camera, "direction", vec3{0.f, 0.f, -side});
  anari::setParameter(d, camera, "height", height);
  anari::commitParameters(d, camera);
  auto renderer =
      anari::newObject<anari::Renderer>(d, debugMethod ? "debug" : "quality");
  if (debugMethod)
    anari::setParameter(d, renderer, "method", debugMethod);
  else {
    anari::setParameter(d, renderer, "ambientRadiance", 0.f);
    anari::setParameter(d, renderer, "pixelSamples", 16);
    anari::setParameter(d, renderer, "fireflyFilterMode", "none");
  }
  anari::commitParameters(d, renderer);
  auto frame = anari::newObject<anari::Frame>(d);
  anari::setParameter(d, frame, "size", uvec2{16, 16});
  anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setAndReleaseParameter(d, frame, "world", world);
  anari::setAndReleaseParameter(d, frame, "camera", camera);
  anari::setAndReleaseParameter(d, frame, "renderer", renderer);
  anari::commitParameters(d, frame);
  return frame;
}

static vec3 meanRGB(
    ANARIDevice d, anari::Frame frame, unsigned start = 0, unsigned end = 16)
{
  auto fb = anari::map<vec4>(d, frame, "channel.color");
  vec3 result{};
  // Interior of a wide test frame, or the entire narrowly framed patch.
  const unsigned bottom = start == 0 && end == 16 ? 0 : 7;
  const unsigned top = bottom == 0 ? fb.height : 9;
  for (unsigned y = bottom; y < top; ++y)
    for (unsigned x = start; x < end; ++x)
      for (int j = 0; j < 3; ++j)
        result[j] += fb.data[y * fb.width + x][j]
            / float((end - start) * (top - bottom));
  anari::unmap(d, frame, "channel.color");
  return result;
}

static void launch(ANARIDevice d, anari::Frame frame)
{
  anari::render(d, frame);
  anari::wait(d, frame);
}

static vec3 render(ANARIDevice d,
    GeometryCase c,
    anari::Material material,
    vec2 point = {0.5f, 0.5f},
    const char *debugMethod = nullptr)
{
  auto geometry = makeGeometry(d, c);
  auto surface = makeSurface(d, geometry, material);
  anari::release(d, geometry);
  auto world = anari::newObject<anari::World>(d);
  if (c.instance) {
    auto instance = makeInstance(d, surface, *c.instance);
    anari::setParameterArray1D(d, world, "instance", &instance, 1);
    anari::release(d, instance);
  } else {
    anari::setParameterArray1D(d, world, "surface", &surface, 1);
  }
  anari::release(d, surface);
  auto frame = makeFrame(d, world, point, 0.02f, c.backFace, debugMethod);
  launch(d, frame);
  const auto result = meanRGB(d, frame);
  anari::release(d, frame);
  return result;
}

static float difference(vec3 a, vec3 b)
{
  float result = 0.f;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
      return INFINITY;
    result = std::max(result, std::abs(a[i] - b[i]));
  }
  return result;
}

static bool expect(
    const char *label, vec3 actual, vec3 expected, float tolerance)
{
  const float error = difference(actual, expected);
  printf("%s: got (%g, %g, %g), expected (%g, %g, %g), max error %g%s\n",
      label,
      actual[0],
      actual[1],
      actual[2],
      expected[0],
      expected[1],
      expected[2],
      error,
      error <= tolerance ? "" : " (FAIL)");
  return error <= tolerance;
}

#ifndef VISRTX_TEST_PHYSICALLY_BASED_IS_MDL
static vec3 pbr(ANARIDevice d,
    GeometryCase geometry,
    const char *baseUV,
    const char *coatUV,
    vec3 baseNormal,
    vec3 coatNormal,
    float coat = 1.f,
    const mat4 *mapTransform = nullptr,
    vec2 point = {0.5f, 0.5f})
{
  auto m = anari::newObject<anari::Material>(d, "physicallyBased");
  anari::setParameter(d, m, "baseColor", vec3{0.3f, 0.4f, 0.5f});
  anari::setParameter(d, m, "roughness", 0.7f);
  anari::setParameter(d, m, "clearcoat", coat);
  anari::setParameter(d, m, "clearcoatRoughness", 0.37f);
  setMap(d, m, "normal", baseUV, baseNormal, mapTransform);
  if (coat > 0.f)
    setMap(d, m, "clearcoatNormal", coatUV, coatNormal);
  anari::commitParameters(d, m);
  const auto result =
      render(d, geometry, m, geometry.instance ? vec2{1, 1.5f} : point);
  anari::release(d, m);
  return result;
}

static bool checkDebugBaseTangent(ANARIDevice d)
{
  auto material = anari::newObject<anari::Material>(d, "physicallyBased");
  setMap(d, material, "normal", "attribute2", TILT_U);
  setMap(d, material, "clearcoatNormal", "attribute1", TILT_V);
  anari::commitParameters(d, material);
  constexpr vec2 point{0.5f, 0.5f};
  constexpr vec3 x{1.f, 0.5f, 0.5f}, y{0.5f, 1.f, 0.5f};
  bool ok = expect("tU follows the base UV chart, not clearcoat",
      render(d, {}, material, point, "tU"),
      y,
      0.001f);
  ok &= expect("tV shows the base chart's glTF bitangent",
      render(d, {}, material, point, "tV"),
      x,
      0.001f);
  const auto handedness = render(d, {}, material, point, "tU.handedness");
  if (!std::isfinite(handedness[1]) || handedness[1] < 0.99f) {
    fprintf(stderr,
        "FAIL: tU.handedness did not show the resolved negative orientation\n");
    ok = false;
  }
  ok &= expect("tU honors authored tangents",
      render(d, {false, true}, material, point, "tU"),
      x,
      0.001f);
  ok &= expect("tV honors authored tangents",
      render(d, {false, true}, material, point, "tV"),
      y,
      0.001f);
  setMap(d, material, "normal", "attribute1", TILT_U, &SWAP_UV);
  anari::commitParameters(d, material);
  ok &= expect("tU follows the sampler input transform",
      render(d, {}, material, point, "tU"),
      y,
      0.001f);
  ok &= expect("tV follows the sampler input transform",
      render(d, {}, material, point, "tV"),
      {0.f, 0.5f, 0.5f},
      0.001f);
  anari::unsetParameter(d, material, "normal");
  anari::commitParameters(d, material);
  for (const char *method : {"tU", "tV", "tU.handedness"})
    ok &= expect("resolved view is black for clearcoat-only normal mapping",
        render(d, {}, material, point, method),
        {0.f, 0.f, 0.f},
        0.001f);
  anari::release(d, material);
  return ok;
}

static bool checkFaceLocalChart(ANARIDevice d)
{
  const GeometryCase derived{false, false, false, nullptr, true};
  const GeometryCase authored{false, true, false, nullptr, true};
  bool ok = true;
  for (const vec2 point : {vec2{0.52f, 0.48f}, vec2{0.48f, 0.52f}}) {
    for (const vec3 tilt : {TILT_U, TILT_V}) {
      const auto authoredTilt = tilt == TILT_V ? TILT_NEG_V : tilt;
      ok &= expect("continuous UV chart: frame comes from the hit face only",
          pbr(d,
              derived,
              "attribute1",
              nullptr,
              tilt,
              FLAT,
              0.f,
              nullptr,
              point),
          pbr(d,
              authored,
              "attribute1",
              nullptr,
              authoredTilt,
              FLAT,
              0.f,
              nullptr,
              point),
          0.0015f);
    }
  }
  return ok;
}

static bool checkSharedCharts(ANARIDevice d)
{
  constexpr mat4 LEFT{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -0.65f, 0, 0, 1};
  constexpr mat4 RIGHT{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.65f, 0, 0, 1};
  auto geometry = makeGeometry(d, {});
  const auto makeBoundSurface = [&](const char *attribute) {
    auto m = anari::newObject<anari::Material>(d, "physicallyBased");
    anari::setParameter(d, m, "baseColor", vec3{0.3f, 0.4f, 0.5f});
    anari::setParameter(d, m, "roughness", 0.7f);
    setMap(d, m, "normal", attribute, TILT_U);
    anari::commitParameters(d, m);
    const auto s = makeSurface(d, geometry, m);
    anari::release(d, m);
    return s;
  };
  auto first = makeBoundSurface("attribute1");
  auto second = makeBoundSurface("attribute2");
  const std::array<anari::Instance, 2> instances{
      makeInstance(d, first, LEFT), makeInstance(d, second, RIGHT)};
  auto w = anari::newObject<anari::World>(d);
  anari::setParameterArray1D(
      d, w, "instance", instances.data(), instances.size());
  auto other = anari::newObject<anari::World>(d);
  anari::setParameterArray1D(d, other, "surface", &first, 1);
  for (auto instance : instances)
    anari::release(d, instance);
  anari::release(d, first);
  anari::release(d, second);
  const auto both = makeFrame(d, w, {0.5f, 0.5f}, 2.6f);
  const auto single = makeFrame(d, other, {0.5f, 0.5f}, 0.02f);
  launch(d, both);
  bool ok = true;
  const GeometryCase authored{false, true};
  const auto x = pbr(d, authored, "attribute1", nullptr, TILT_U, FLAT, 0.f);
  const auto y = pbr(d, authored, "attribute1", nullptr, TILT_V, FLAT, 0.f);
  // The wide view samples only four pixels per patch and can also expose
  // each patch to the other in indirect rays. Allow more variation than in
  // the narrow authored controls, but much less than the >0.1 chart contrast.
  constexpr float wideTolerance = 0.01f;
  const auto rightBefore = meanRGB(d, both, 11, 13);
  ok &= expect(
      "shared geometry: chart 1", meanRGB(d, both, 3, 5), x, wideTolerance);
  ok &= expect("shared geometry: chart 2", rightBefore, y, wideTolerance);
  launch(d, single);
  ok &= expect(
      "other world initially shares chart 1", meanRGB(d, single), x, 0.002f);

  // Change chart 1 to read +Y like chart 2, but refresh it in the world
  // that contains only the first surface before tracing either chart again.
  const std::vector<vec2> uv{{0, 0}, {0, -1}, {1, -1}, {0, 0}, {1, -1}, {1, 0}};
  setTestArray(d, geometry, "faceVarying.attribute1", uv, deviceInputs);
  anari::commitParameters(d, geometry);
  launch(d, single);
  ok &= expect("other world: updated chart 1", meanRGB(d, single), y, 0.002f);
  launch(d, both);
  ok &= expect("first world: updated chart 1",
      meanRGB(d, both, 3, 5),
      rightBefore,
      wideTolerance);
  ok &= expect("first world: chart 2 kept",
      meanRGB(d, both, 11, 13),
      rightBefore,
      0.002f);
  anari::release(d, both);
  anari::release(d, single);
  anari::release(d, geometry);
  return ok;
}

static bool checkTrapezoid(ANARIDevice d)
{
  bool ok = true;
  GeometryCase fallback{true, false, true};
  fallback.trapezoid = true;
  auto authored = fallback;
  authored.authored = true;
  // Use chart coordinates s and t measured from the lower-left corner.
  // The UV map is (s, t*(1+s)). Along +U at fixed V, dt/ds=-t/(1+s).
  // The first hit triangle maps (s,t) to (2*s,t); the second to (1+s-t,t).
  // Thus at these two points dP/dU is parallel to (4,-1) or (9,-2).
  const std::array<vec2, 2> points{{{0.5f, 0.625f}, {1.25f, 0.5f}}};
  const std::array<vec2, 2> directions{{{4.f, -1.f}, {9.f, -2.f}}};
  for (size_t i = 0; i < points.size(); ++i) {
    const vec2 dir = directions[i];
    const float scale = 0.6f / std::hypot(dir[0], dir[1]);
    const vec3 uTilt{scale * dir[0], scale * dir[1], 0.8f};
    // glTF +Y points along -V. The reference frame is the authored XY
    // basis, so these two samples directly encode the expected world tilts.
    const vec3 vTilt{scale * dir[1], -scale * dir[0], 0.8f};
    for (bool checkV : {false, true}) {
      ok &= expect(i == 0 ? "trapezoid: first hit triangle"
                          : "trapezoid: second hit triangle",
          pbr(d,
              fallback,
              "attribute1",
              nullptr,
              checkV ? TILT_V : TILT_U,
              FLAT,
              0.f,
              nullptr,
              points[i]),
          pbr(d,
              authored,
              "attribute1",
              nullptr,
              checkV ? vTilt : uTilt,
              FLAT,
              0.f,
              nullptr,
              points[i]),
          0.0015f);
    }
  }
  return ok;
}

static bool checkBackFace(ANARIDevice d)
{
  GeometryCase derived{};
  derived.backFace = true;
  auto authored = derived;
  authored.authored = true;
  const auto expected =
      pbr(d, authored, "attribute1", nullptr, TILT_NEG_V, FLAT, 0.f);
  const auto flipped =
      pbr(d, authored, "attribute1", nullptr, TILT_V, FLAT, 0.f);
  if (difference(expected, flipped) < 0.01f) {
    fprintf(stderr, "FAIL: backface lighting cannot discriminate glTF Y\n");
    return false;
  }
  return expect("backface: local bitangent follows decreasing V",
      pbr(d, derived, "attribute1", nullptr, TILT_V, FLAT, 0.f),
      expected,
      0.0015f);
}

static bool checkPBR(ANARIDevice d)
{
  bool ok = true;
  for (bool quad : {false, true}) {
    const GeometryCase fallback{quad, false};
    const GeometryCase authored{quad, true};
    const auto expected =
        pbr(d, authored, "attribute1", "attribute2", TILT_U, TILT_U);
    // On attribute2, increasing V points along -X. A positive coat Y tilt
    // must therefore point toward +X, matching an authored positive X tilt.
    const auto wrongCoat =
        pbr(d, authored, "attribute1", "attribute1", TILT_U, TILT_NEG_U);
    const auto wrongBase =
        pbr(d, authored, "attribute1", "attribute2", FLAT, TILT_U);
    if (difference(expected, wrongCoat) < 0.002f
        || difference(expected, wrongBase) < 0.01f) {
      fprintf(stderr, "FAIL: test lighting does not distinguish both lobes\n");
      ok = false;
    }
    ok &= expect(quad ? "quad: independent base/coat UVs"
                      : "triangle: independent base/coat UVs",
        pbr(d, fallback, "attribute1", "attribute2", TILT_U, TILT_V),
        expected,
        0.0015f);
    ok &= expect(quad ? "quad: glTF Y points toward decreasing V"
                      : "triangle: glTF Y points toward decreasing V",
        pbr(d, fallback, "attribute1", nullptr, TILT_V, FLAT, 0.f),
        pbr(d, authored, "attribute1", nullptr, TILT_NEG_V, FLAT, 0.f),
        0.0015f);
    ok &= expect("authored tangents override both UV sets",
        pbr(d, authored, "attribute2", "attribute2", TILT_U, TILT_U),
        expected,
        0.0015f);
  }
  const GeometryCase fallback{};
  const GeometryCase authored{false, true};
  const auto xTilt = pbr(d, authored, "attribute1", nullptr, TILT_U, FLAT, 0.f);
  const auto yTilt = pbr(d, authored, "attribute1", nullptr, TILT_V, FLAT, 0.f);
  ok &= expect("sampler UV swap rotates a derived frame",
      pbr(d, fallback, "attribute1", nullptr, TILT_U, FLAT, 0.f, &SWAP_UV),
      yTilt,
      0.0015f);
  ok &= expect("mirrored sampler chart preserves glTF Y",
      pbr(d, fallback, "attribute1", nullptr, TILT_V, FLAT, 0.f, &SWAP_UV),
      pbr(d, authored, "attribute1", nullptr, TILT_NEG_U, FLAT, 0.f),
      0.0015f);
  ok &= expect("sampler UV swap leaves authored frame alone",
      pbr(d, authored, "attribute1", nullptr, TILT_U, FLAT, 0.f, &SWAP_UV),
      xTilt,
      0.0015f);
  ok &= expect("missing chart keeps the normal-only basis Y",
      pbr(d, fallback, "color", nullptr, TILT_V, FLAT, 0.f),
      yTilt,
      0.0015f);
  ok &= expect("collapsed chart keeps the normal-only basis Y",
      pbr(d, fallback, "attribute3", nullptr, TILT_V, FLAT, 0.f),
      yTilt,
      0.0015f);
  for (bool quad : {false, true}) {
    const GeometryCase rotated{quad, false, false, &ROTATE_INSTANCE};
    ok &= expect("rotated instance maps increasing U to world +Y",
        pbr(d, rotated, "attribute1", nullptr, TILT_U, FLAT, 0.f),
        yTilt,
        0.0015f);
    ok &= expect("rotated instance maps decreasing V to world +X",
        pbr(d, rotated, "attribute1", nullptr, TILT_V, FLAT, 0.f),
        xTilt,
        0.0015f);
  }
  ok &= expect("reflected instance preserves glTF Y",
      pbr(d,
          {false, false, false, &MIRROR_INSTANCE},
          "attribute1",
          nullptr,
          TILT_V,
          FLAT,
          0.f),
      pbr(d, authored, "attribute1", nullptr, TILT_NEG_V, FLAT, 0.f),
      0.0015f);
  ok &= expect("mirrored nonuniform instance",
      pbr(d,
          {false, false, false, &MIRROR_INSTANCE},
          "attribute1",
          nullptr,
          TILT_U,
          FLAT,
          0.f),
      pbr(d,
          {false, true, false, &MIRROR_INSTANCE},
          "attribute1",
          nullptr,
          TILT_U,
          FLAT,
          0.f),
      0.0015f);
  return ok;
}
#endif

#ifdef VISRTX_TEST_MDL_TANGENT_SPACES
static bool checkMDL(ANARIDevice d)
{
  // Slot 3 has constant UVs and must retain the base XY frame. Encode the
  // axes as RGB so a single MDL material and launch probe multiple slots.
  const char *source = R"mdl(mdl 1.7;
import ::df::*;
import ::state::*;
export material main(uniform bool inspect_bitangent = false,
    uniform bool world_x = false) = let {
  float3 t0 = state::texture_tangent_u(0);
  float3 t1 = state::texture_tangent_u(1);
  float3 b1 = state::texture_tangent_v(1);
  float3 b3 = state::texture_tangent_v(3);
  color rgb = color(0.5 + 0.25*(inspect_bitangent ? (world_x ? b1.x : b1.y) : t0.y),
      0.5 + 0.25*t1.y, 0.5 + 0.25*b3.y);
} in material(surface: material_surface(
  scattering: df::diffuse_reflection_bsdf(tint: color(0)),
  emission: material_emission(emission: df::diffuse_edf(),
      intensity: rgb * 3.14159265)));
)mdl";
  auto m = anari::newObject<anari::Material>(d, "mdl");
  anari::setParameter(d, m, "sourceType", "code");
  anari::setParameter(d, m, "source", source);
  anari::setParameter(d, m, "materialName", "main");
  anari::commitParameters(d, m);
  bool ok = expect("MDL resolves separate texture spaces",
      render(d, {}, m),
      {0.25f, 0.5f, 0.75f},
      0.004f);
  ok &= expect("MDL authored tangent takes precedence",
      render(d, {false, true}, m),
      {0.5f, 0.5f, 0.75f},
      0.004f);
  for (const vec2 point : {vec2{0.2f, 0.65f}, vec2{0.8f, 0.55f}}) {
    const float slope = -point[1] / (1.f + point[0]);
    const float ty = slope / std::sqrt(1.f + slope * slope);
    ok &= expect("quad: bilinear chart derivative",
        render(d, {true, false, true}, m, point),
        {0.5f, 0.5f + 0.25f * ty, 0.75f},
        0.004f);
  }
  GeometryCase trapezoid{true, false, true};
  trapezoid.trapezoid = true;
  ok &= expect("MDL trapezoid: first hit triangle",
      render(d, trapezoid, m, {0.5f, 0.625f}),
      {0.5f, 0.5f - 0.25f / std::sqrt(17.f), 0.75f},
      0.004f);
  ok &= expect("MDL trapezoid: second hit triangle",
      render(d, trapezoid, m, {1.25f, 0.5f}),
      {0.5f, 0.5f - 0.5f / std::sqrt(85.f), 0.75f},
      0.004f);
  anari::setParameter(d, m, "inspect_bitangent", true);
  anari::commitParameters(d, m);
  for (bool quad : {false, true}) {
    ok &= expect(quad ? "MDL quad: glTF Y points toward decreasing V"
                      : "MDL triangle: glTF Y points toward decreasing V",
        render(d, {quad, false}, m),
        {0.25f, 0.5f, 0.75f},
        0.004f);
    ok &= expect("MDL leaves the authored bitangent alone",
        render(d, {quad, true}, m),
        {0.75f, 0.5f, 0.75f},
        0.004f);
  }
  anari::setParameter(d, m, "world_x", true);
  anari::commitParameters(d, m);
  ok &= expect("MDL rotated instance maps decreasing V to world +X",
      render(d, {false, false, false, &ROTATE_INSTANCE}, m, {1.f, 1.5f}),
      {0.75f, 0.75f, 0.75f},
      0.004f);
  for (const char *method : {"tU", "tV", "tU.handedness"})
    ok &= expect("resolved native tangent view is black on MDL",
        render(d, {}, m, {0.5f, 0.5f}, method),
        {0.f, 0.f, 0.f},
        0.004f);
  anari::release(d, m);
  return ok;
}
#endif

int main(int argc, char **)
{
  deviceInputs = argc > 1;
  const auto d = makeVisRTXDevice(statusFunc);
  bool ok = true;
#ifndef VISRTX_TEST_PHYSICALLY_BASED_IS_MDL
  ok &= checkPBR(d);
  ok &= checkDebugBaseTangent(d);
  ok &= checkFaceLocalChart(d);
  ok &= checkTrapezoid(d);
  ok &= checkSharedCharts(d);
  ok &= checkBackFace(d);
#endif
#ifdef VISRTX_TEST_MDL_TANGENT_SPACES
  ok &= checkMDL(d);
#endif
  anari::release(d, d);
  return ok ? 0 : 1;
}
