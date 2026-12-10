// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <nanovdb/math/SampleFromVoxels.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include "VolumeIntervalTestScene.h"
#include "volume/Volume.h"

namespace {
using namespace visrtx::volumetest;

// Non-divisible dimensions and mixed-sign offsets. The thin layer moves
// several macrocells on edit. Corner pins determine the active domain only.
template <typename Storage = float>
auto layer(bool shear, int edit, float background = 0.f, bool reflect = false)
{
  nanovdb::tools::build::Grid<float> grid(background);
  const double s = .125, h = shear ? .165 : 0.;
  const double sx = reflect ? -s : s;
  const double map[3][3] = {{sx, 0, h}, {0, s, 0}, {0, 0, s}};
  const double inv[3][3] = {{1 / sx, 0, -h / (sx * s)}, {0, 8, 0}, {0, 0, 8}};
  grid.mMap.set(map, inv, nanovdb::Vec3d(.175, -2.75, 4.125), 1.);
  {
    auto acc = grid.getWriteAccessor();
    acc.setValue({-19, 9, -17}, .125f);
    acc.setValue({21, 35, 29}, .25f);
    for (int x = -19; x <= 21; ++x)
      for (int y = 9; y <= 35; ++y)
        acc.setValue({x, y, edit ? 21 : -10}, edit ? 8.f : 4.f);
  }
  return nanovdb::tools::createNanoGrid<decltype(grid), Storage>(grid);
}

// Inspect what the integrator actually receives after the completed frame.
bool publishedGuide(
    Scene &s, visrtx::VolumeGPUData &vol, visrtx::SpatialFieldGPUData &field)
{
  auto *v = reinterpret_cast<visrtx::Volume *>(s.volume);
  auto *state = static_cast<visrtx::DeviceGlobalState *>(
      v->helium::BaseObject::deviceState());
  if (cudaMemcpy(&vol,
          state->registry.volumes.devicePtr() + v->index(),
          sizeof(vol),
          cudaMemcpyDeviceToHost)
      != cudaSuccess)
    return false;
  return cudaMemcpy(&field,
             state->registry.fields.devicePtr() + vol.field,
             sizeof(field),
             cudaMemcpyDeviceToHost)
      == cudaSuccess;
}

template <typename Storage>
bool checkGuide(Scene &s,
    const nanovdb::NanoGrid<Storage> &grid,
    bool cell,
    bool nearest,
    bool shear)
{
  visrtx::VolumeGPUData vol{};
  visrtx::SpatialFieldGPUData field;
  if (!publishedGuide(s, vol, field))
    return false;
  const auto &guide = field.grid;
  const auto d = guide.dims;
  if (!guide.valueRanges || d.x < 1 || d.y < 1 || d.z < 1)
    return false;
  const size_t count = size_t(d.x) * d.y * d.z;
  std::vector<visrtx::box1> ranges(count + (guide.nvdbUnionCell != 0));
  if (cudaMemcpy(ranges.data(),
          guide.valueRanges,
          ranges.size() * sizeof(ranges[0]),
          cudaMemcpyDeviceToHost)
      != cudaSuccess)
    return false;
  auto acc = grid.getAccessor();
  auto linear = nanovdb::math::createSampler<1>(acc);
  auto point = nanovdb::math::createSampler<0>(acc);
  const auto bb = grid.indexBBox();
  const auto bounds = guide.objectBounds;
  unsigned misses = 0, empty = 0;
  for (size_t i = 0; i < count; ++i) {
    auto r = ranges[i];
    empty += r.upper == 0.f;
    const visrtx::ivec3 id(i % d.x, i / d.x % d.y, i / (size_t(d.x) * d.y));
    // Include exact shared faces, edges and corners as well as the interiors.
    for (int z = 0; z <= 16; ++z)
      for (int y = 0; y <= 4; ++y)
        for (int x = 0; x <= 4; ++x) {
          const auto n =
              (visrtx::vec3(id) + visrtx::vec3(x / 4.f, y / 4.f, z / 16.f))
              / visrtx::vec3(d);
          const auto p = bounds.lower + n * (bounds.upper - bounds.lower);
          auto idx = grid.worldToIndexF(nanovdb::Vec3f(p.x, p.y, p.z));
          for (int a = 0; a < 3; ++a) {
            float lo = bb.min()[a], hi = bb.max()[a];
            idx[a] = cell ? idx[a] - .5f
                          : lo + (idx[a] - lo) * (hi - lo) / (hi - lo + 1.f);
            idx[a] = std::clamp(idx[a], lo, hi);
          }
          const float v = nearest ? point(idx) : linear(idx);
          misses += !(r.lower <= v && v <= r.upper);
        }
  }
  const float global = vol.data.principled.globalDensityMax;
  printf("cells=%zu empty=%u global=%g misbounded=%u\n",
      count,
      empty,
      global,
      misses);
  const bool hasBackground = grid.tree().background() != 0.f;
  return !misses
      && (shear ? (global >= ranges.front().upper && count == 1)
                : (global < 0.f && guide.nvdbUnionCell == count
                      && (hasBackground || empty > 0)
                      && std::all_of(
                          ranges.begin(),
                          ranges.end(),
                          [&](auto r) {
                            return r.lower >= ranges.back().lower
                                && r.upper <= ranges.back().upper;
                          })));
}

double meanRed(Scene &s)
{
  const auto image = s.render();
  double sum = 0.;
  for (const auto &p : image.color)
    sum += p[0];
  return sum / image.color.size();
}

bool run(anari::Device d, const char *renderer)
{
  Scene s(d, renderer, {32, 32}, "principled");
  anari::setParameter(d, s.renderer, "pixelSamples", 64);
  anari::setParameter(d, s.renderer, "volumeSamplingRate", 4.f);
  anari::setParameter(d, s.renderer, "background", Vec4{1, 1, 1, 1});
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::commitParameters(d, s.renderer);
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner owner(d, field);
  anari::setParameter(d, s.volume, "density.field", field);
  anari::setParameter(d, s.volume, "scattering", Vec3{0, 0, 0});
  anari::commitParameters(d, s.volume);
  bool ok = true;
  for (bool shear : {false, true})
    for (bool cell : {true, false})
      for (bool nearest : {false, true}) {
        int edit = int(cell == nearest);
        auto handle = layer(shear, edit);
        anari::setParameterArray1D(d,
            field,
            "data",
            static_cast<const uint8_t *>(handle.data()),
            handle.bufferSize());
        anari::setParameter(d, field, "filter", nearest ? "nearest" : "linear");
        anari::setParameter(d, field, "dataCentering", cell ? "cell" : "node");
        anari::commitParameters(d, field);
        const double mean = meanRed(s);
        const double expected =
            std::exp(-.125 * (edit ? 8. : 4.) * (cell ? 1. : 47. / 46.));
        printf("%s shear=%d cell=%d nearest=%d transmission=%g expected=%g ",
            renderer,
            shear,
            cell,
            nearest,
            mean,
            expected);
        // Nearest node preview integrates jittered finite steps, not the exact
        // continuous slab. Allow its small deterministic quadrature bias.
        ok &= std::abs(mean - expected) < .018;
        ok &= checkGuide(s, *handle.grid<float>(), cell, nearest, shear);
        if (!shear && cell && nearest && std::string(renderer) == "quality") {
          // Here one float ULP of absolute depth exceeds a macrocell. A
          // float DDA cannot advance its boundary times reliably, even though
          // the field transform and the interval-local free flight are fine.
          anari::setParameter(d, s.camera, "position", Vec3{0, 0, -0x1p24f});
          anari::commitParameters(d, s.camera);
          const double farMean = meanRed(s);
          printf("distant quality transmission=%g expected=%g\n",
              farMean,
              expected);
          ok &= std::abs(farMean - expected) < .018;
          anari::setParameter(d, s.camera, "position", Vec3{0, 0, 0});
          anari::commitParameters(d, s.camera);
        }
      }
  // All supported quantized formats: include positive background and the
  // decoded leaf values, not merely the active-value extents in metadata.
  auto quantized = [&](auto storage) {
    auto handle = layer<decltype(storage)>(false, 1, .0625f);
    anari::setParameterArray1D(d,
        field,
        "data",
        static_cast<const uint8_t *>(handle.data()),
        handle.bufferSize());
    anari::setParameter(d, field, "filter", "linear");
    anari::setParameter(d, field, "dataCentering", "cell");
    anari::commitParameters(d, field);
    const double mean = meanRed(s);
    const double expected = std::exp(-.125 * (46. * .0625 + 8.));
    printf(
        "%s quantized transmission=%g expected=%g ", renderer, mean, expected);
    ok &= std::abs(mean - expected) < .018;
    ok &= checkGuide(
        s, *handle.template grid<decltype(storage)>(), true, false, false);
  };
  quantized(nanovdb::Fp4{});
  quantized(nanovdb::Fp8{});
  quantized(nanovdb::Fp16{});
  quantized(nanovdb::FpN{});

  // Reflected maps can have *signed* NanoVDB voxelSize metadata. They
  // still have a positive physical step length and a valid global guide.
  auto reflected = layer(false, 1, 0.f, true);
  anari::setParameterArray1D(d,
      field,
      "data",
      static_cast<const uint8_t *>(reflected.data()),
      reflected.bufferSize());
  anari::commitParameters(d, field);
  const double reflectedMean = meanRed(s);
  printf("%s reflected transmission=%g expected=%g\n",
      renderer,
      reflectedMean,
      std::exp(-1.));
  ok &= std::abs(reflectedMean - std::exp(-1.)) < .018;

  // A failed field rebuild must not leave the last good guide reachable.
  const uint8_t shortHeader[8]{};
  anari::setParameterArray1D(
      d, field, "data", shortHeader, sizeof(shortHeader));
  anari::commitParameters(d, field);
  bool valid = true;
  ok &= anari::getProperty(d, s.volume, "valid", valid, ANARI_WAIT) && !valid;
  return ok;
}
// The fallback's range is shared with the TF opacity bake. An oblique thin
// layer with unitDistance equal to its width must have its authored opacity.
bool tfLayer(anari::Device d, const char *renderer)
{
  Scene s(d, renderer, {32, 32});
  anari::setParameter(d, s.renderer, "pixelSamples", 64);
  anari::setParameter(d, s.renderer, "volumeSamplingRate", 4.f);
  anari::commitParameters(d, s.renderer);
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner owner(d, field);
  auto handle = layer(true, 1);
  anari::setParameterArray1D(d,
      field,
      "data",
      static_cast<const uint8_t *>(handle.data()),
      handle.bufferSize());
  anari::setParameter(d, field, "filter", "nearest");
  anari::commitParameters(d, field);
  anari::setParameter(d, s.volume, "value", field);
  anari::setParameter(d, s.volume, "color", Vec3{1, 1, 1});
  const float opacity[] = {0.f, .5f};
  anari::setParameterArray1D(d, s.volume, "opacity", opacity, 2);
  anari::setParameter(d, s.volume, "unitDistance", .125f);
  anari::commitParameters(d, s.volume);
  const double mean = meanRed(s);
  printf("%s oblique TF brightness=%g expected=.5\n", renderer, mean);
  bool ok = std::abs(mean - .5) < .018;
  // Unlike the oblique map, this field publishes a local partition. Force
  // a per-ray fallback: TF must use the classified union, not cell zero.
  auto aligned = layer(false, 1);
  anari::setParameterArray1D(d,
      field,
      "data",
      static_cast<const uint8_t *>(aligned.data()),
      aligned.bufferSize());
  anari::commitParameters(d, field);
  anari::setParameter(d, s.camera, "position", Vec3{0, 0, -0x1p24f});
  anari::commitParameters(d, s.camera);
  const double distant = meanRed(s);
  printf("%s distant TF brightness=%g expected=.5\n", renderer, distant);
  return ok && std::abs(distant - .5) < .018;
}
auto sheet(int n)
{
  nanovdb::tools::build::Grid<float> grid(0.f);
  {
    auto acc = grid.getWriteAccessor();
    acc.setValue({0, 0, 0}, .01f);
    acc.setValue({23, 23, n - 1}, .01f);
    for (int x = 4; x < 20; ++x)
      for (int y = 4; y < 20; ++y)
        acc.setValue({x, y, n - 7}, 1.f);
  }
  return nanovdb::tools::createNanoGrid(grid);
}

bool longSheet(anari::Device d, const char *renderer)
{
  Scene s(d, renderer, {96, 96}, "principled");
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner owner(d, field);
  anari::setParameter(d, s.volume, "density.field", field);
  anari::setParameter(d, s.volume, "scattering", Vec3{});
  anari::commitParameters(d, s.volume);
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
  anari::setParameter(d, s.renderer, "background", Vec4{1, 1, 1, 1});
  anari::setParameter(d, s.renderer, "ambientRadiance", 0.f);
  anari::setParameter(d, s.renderer, "volumeSamplingRate", 4.f);
  anari::commitParameters(d, s.renderer);
  anari::setParameter(d, s.camera, "height", 1.f);
  bool ok = true;
  for (int n : {3968, 3969, 4097}) {
    auto handle = sheet(n);
    anari::setParameterArray1D(d,
        field,
        "data",
        static_cast<const uint8_t *>(handle.data()),
        handle.bufferSize());
    for (bool cell : {true, false}) {
      anari::setParameter(d, field, "dataCentering", cell ? "cell" : "node");
      anari::setParameter(d, field, "filter", "linear");
      // Crop the upper y half of the sheet.
      const Box3 roi{Vec3{0, 0, 0}, Vec3{24, 16, float(n)}};
      anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
      anari::commitParameters(d, field);
      for (float setback : {2.f, 2048.f}) {
        anari::setParameter(d, s.camera, "direction", Vec3{0, 0, 1});
        anari::setParameter(d, s.camera, "position", Vec3{12, 12, -setback});
        anari::commitParameters(d, s.camera);
        const auto image = s.render();
        double transmission = 0.;
        for (const auto &c : image.color)
          transmission += c[0];
        transmission /= image.color.size();
        const double expected = std::exp(-(cell ? 1. : double(n) / (n - 1)));
        if (std::string(renderer) == "quality") {
          // One fixed first-frame sample per pixel. A real collision owns
          // the volume ID, even though its zero albedo yields black. The
          // 5-sigma binomial tolerance is at most .027 for 9216 paths.
          const auto hits =
              std::count(image.object.begin(), image.object.end(), 71u);
          const double p = 1. - expected;
          const double rate = double(hits) / image.object.size();
          printf("accepted Quality hits %zu/%zu expected p=%g\n",
              size_t(hits),
              image.object.size(),
              p);
          ok &= std::abs(rate - p)
              < 5. * std::sqrt(p * (1. - p) / image.object.size());
        }
        visrtx::VolumeGPUData vol{};
        visrtx::SpatialFieldGPUData f;
        if (!publishedGuide(s, vol, f))
          return false;
        printf("%s n=%d cell=%d setback=%g bins=%d T=%g expected=%g\n",
            renderer,
            n,
            cell,
            setback,
            f.grid.dims.z,
            transmission,
            expected);
        ok &= f.grid.dims.z == (n + 7) / 8
            && vol.data.principled.globalDensityMax < 0.f
            && std::abs(transmission - expected) < .03;
      }
    }
  }
  return ok;
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(visrtx::fogtest::exitOnErrorStatus);
  const visrtx::fogtest::ObjectOwner owner(d, d);
  bool ok = run(d, "quality");
  ok &= run(d, "interactive");
  ok &= tfLayer(d, "quality");
  ok &= tfLayer(d, "interactive");
  ok &= longSheet(d, "quality");
  ok &= longSheet(d, "interactive");
  return ok ? 0 : 1;
}
