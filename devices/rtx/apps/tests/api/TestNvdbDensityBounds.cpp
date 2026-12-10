// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include <nanovdb/math/SampleFromVoxels.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include "VolumeIntervalTestScene.h"
#include "volume/Volume.h"
#include <atomic>
#include <cstring>

namespace {
using namespace visrtx::volumetest;

std::atomic<unsigned> gridCopyWarnings{0};

void status(const void *user,
    ANARIDevice device,
    ANARIObject source,
    ANARIDataType type,
    ANARIStatusSeverity severity,
    ANARIStatusCode code,
    const char *message)
{
  if (severity == ANARI_SEVERITY_PERFORMANCE_WARNING
      && type == ANARI_SPATIAL_FIELD && std::strstr(message, "NanoVDB"))
    ++gridCopyWarnings;
  visrtx::fogtest::exitOnErrorStatus(
      user, device, source, type, severity, code, message);
}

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
        if (!shear && cell && !nearest && std::string(renderer) == "quality") {
          for (uint64_t offset : {NANOVDB_DATA_ALIGNMENT, 1}) {
            const bool aligned = offset == NANOVDB_DATA_ALIGNMENT;
            const auto warningsBefore = gridCopyWarnings.load();
            const auto bytes = handle.bufferSize();
            uint8_t *allocation = nullptr;
            if (cudaMalloc(&allocation, offset + bytes) != cudaSuccess)
              return false;
            auto array = anariNewArray1D(
                d,
                allocation,
                [](const void *, const void *p) {
                  cudaFree(const_cast<void *>(p));
                },
                nullptr,
                ANARI_UINT8,
                offset + bytes);
            const ObjectOwner arrayOwner(d, array);
            if (cudaMemcpy(allocation + offset,
                    handle.data(),
                    bytes,
                    cudaMemcpyHostToDevice)
                != cudaSuccess)
              return false;
            anari::setParameter(d, array, "begin", offset);
            anari::commitParameters(d, array);
            anari::setParameter(d, field, "data", array);
            anari::commitParameters(d, field);
            const double deviceMean = meanRed(s);
            visrtx::VolumeGPUData vol{};
            visrtx::SpatialFieldGPUData gpuField;
            const auto warnings = gridCopyWarnings.load() - warningsBefore;
            if (warnings != (aligned ? 0u : 1u)) {
              fprintf(stderr, "NanoVDB CUDA input at offset %llu emitted %u copy warnings\n",
                  static_cast<unsigned long long>(offset), warnings);
              return false;
            }
            if (std::abs(deviceMean - expected) >= .018
                || !publishedGuide(s, vol, gpuField)
                || (gpuField.data.nvdbRegular.gridData == allocation + offset)
                    != aligned
                || !checkGuide(s, *handle.grid<float>(), cell, nearest, shear))
              return false;
          }
        }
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

void setSheetIsosurface(Scene &s, anari::SpatialField field, float zScale = 1.f)
{
  auto d = s.d;
  auto g = anari::newObject<anari::Geometry>(d, "isosurface");
  anari::setParameter(d, g, "field", field);
  anari::setParameter(d, g, "isovalue", .45f);
  anari::commitParameters(d, g);
  auto m = anari::newObject<anari::Material>(d, "matte");
  anari::commitParameters(d, m);
  auto surface = anari::newObject<anari::Surface>(d);
  anari::setAndReleaseParameter(d, surface, "geometry", g);
  anari::setAndReleaseParameter(d, surface, "material", m);
  anari::commitParameters(d, surface);
  if (zScale == 1.f) {
    anari::unsetParameter(d, s.world, "instance");
    anari::setParameterArray1D(d, s.world, "surface", &surface, 1);
  } else {
    auto group = anari::newObject<anari::Group>(d);
    anari::setParameterArray1D(d, group, "surface", &surface, 1);
    anari::commitParameters(d, group);
    anari::setAndReleaseParameter(d, s.instance, "group", group);
    const float xfm[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, zScale, 0, 0, 0, 0, 1};
    anari::setParameter(d, s.instance, "transform", ANARI_FLOAT32_MAT4, xfm);
    anari::commitParameters(d, s.instance);
  }
  anari::release(d, surface);
  anari::commitParameters(d, s.world);
}

// Two 8-voxel macrocells in one brick. The only crossing is the nearest
// transition from voxel 7 to 8; both cells' ranges bracket the isovalue.
// With |dz| = .8f, the entry-relative face time 8 / |dz| rounds to 10.f.
// Reconstructing the entry at 10.f puts it just beyond the voxel plane.
bool roundedNearestFace(anari::Device d)
{
  nanovdb::tools::build::Grid<float> grid(0.f);
  {
    auto acc = grid.getWriteAccessor();
    acc.setValue({0, 0, 0}, 0.f);
    for (int x = 0; x < 16; ++x)
      for (int y = 0; y < 16; ++y)
        for (int z = 8; z < 16; ++z)
          acc.setValue({x, y, z}, 1.f);
  }
  auto handle = nanovdb::tools::createNanoGrid(grid);
  Scene s(d, "interactive", {1, 1});
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner owner(d, field);
  anari::setParameterArray1D(d,
      field,
      "data",
      static_cast<const uint8_t *>(handle.data()),
      handle.bufferSize());
  anari::setParameter(d, field, "dataCentering", "cell");
  anari::setParameter(d, field, "filter", "nearest");
  anari::commitParameters(d, field);
  setSheetIsosurface(s, field);
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
  anari::commitParameters(d, s.renderer);
  anari::setParameter(d, s.camera, "height", 1.e-7f);
  bool ok = true;
  for (bool reverse : {false, true}) {
    const float sign = reverse ? -1.f : 1.f;
    anari::setParameter(d,
        s.camera,
        "position",
        Vec3{reverse ? 15.f : 1.f, 8.f, reverse ? 18.f : -2.f});
    anari::setParameter(
        d, s.camera, "direction", Vec3{sign * .6f, 0, sign * .8f});
    anari::commitParameters(d, s.camera);
    // Full brick, then clips immediately before and after the transition.
    for (float clip : {reverse ? 16.f : 0.f,
             std::nextafter(8.f, reverse ? 16.f : 0.f),
             std::nextafter(8.f, reverse ? 0.f : 16.f)}) {
      Box3 roi{Vec3{0, 0, 0}, Vec3{16, 16, 16}};
      roi[reverse ? 1 : 0][2] = clip;
      anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
      anari::commitParameters(d, field);
      const auto image = s.render();
      const bool expectHit = sign * (8.f - clip) > 0.f;
      // Camera-to-face distance is 10 / .8 in both directions.
      const float depth = image.depth[0], nz = image.normal[0][2];
      printf("nearest face reverse=%d clip=%a expected=%d depth=%g nz=%g\n",
          reverse,
          clip,
          expectHit,
          depth,
          nz);
      ok &= expectHit ? std::abs(depth - 12.5f) < 1.e-4f && sign * nz < -.99f
                      : depth > 1.e10f;
    }
  }
  return ok;
}

bool shearedSheetNormal(anari::Device d)
{
  Scene s(d, "interactive", {1, 1});
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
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
  setSheetIsosurface(s, field);

  // The layer's x tangent is (.125, 0, .165). Both z faces are normal
  // to that tangent and to the y axis, and face the incident ray.
  const float len = std::hypot(.125f, .165f);
  for (float sign : {1.f, -1.f}) {
    anari::setParameter(d, s.camera, "direction", Vec3{0, 0, sign});
    anari::setParameter(
        d, s.camera, "position", Vec3{0, 0, sign > 0 ? 0.f : 16.f});
    anari::commitParameters(d, s.camera);
    const auto image = s.render();
    const auto &n = image.normal[0];
    if (!(image.depth[0] < 16.f && std::abs(n[0] - sign * .165f / len) < .001f
            && std::abs(n[1]) < .001f
            && std::abs(n[2] + sign * .125f / len) < .001f)) {
      printf("sheared sheet direction=%g depth=%g normal=(%g,%g,%g)\n",
          sign,
          image.depth[0],
          n[0],
          n[1],
          n[2]);
      return false;
    }
  }
  return true;
}

bool checkSheetHits(Scene &s,
    int n,
    bool cell,
    float setback,
    bool reverse,
    bool nearest = false)
{
  const auto image = s.render();
  int bad = 0;
  // Column through x=12. On the low y edge the sheet amplitude grows from
  // zero to one across one voxel. Bound subpixel jitter by both row limits;
  // omit only threshold-straddling rows. y=16 is the ROI's upper boundary.
  for (int row = 0; row < 96; ++row) {
    auto amplitude = [&](double y) {
      const double i = cell ? y - .5 : y * 23. / 24.;
      const double a = nearest ? double(i >= 3.5) : std::clamp(i - 3., 0., 1.);
      return y >= 16. ? 0. : a;
    };
    const double a = amplitude(row * .25),
                 b = amplitude(std::nextafter((row + 1) * .25, 0.));
    const double depth = image.depth[96 * row + 48];
    if (std::max(a, b) < .45) {
      bad += !(depth > 1.e10);
    } else if (std::min(a, b) > .45) {
      auto firstHit = [&](double amp) {
        const double halfWidth = nearest ? .5 : 1. - .45 / amp;
        const double index = (n - 7) + (reverse ? halfWidth : -halfWidth);
        const double z = cell ? index + .5 : index * n / (n - 1);
        return setback + (reverse ? n - z : z);
      };
      bad += !(firstHit(b) - .012 <= depth && depth <= firstHit(a) + .012);
    }
  }
  printf("iso n=%d cell=%d setback=%g reverse=%d bad rows=%d center=%g\n",
      n,
      cell,
      setback,
      reverse,
      bad,
      image.depth[96 * 48 + 48]);
  return bad == 0;
}

bool longSheet(anari::Device d, const char *renderer, bool iso)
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
  anari::setParameter(d, s.camera, "height", iso ? 24.f : 1.f);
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
      // Crop the upper y half of the sheet. The ROI plane is exactly a row
      // boundary; neither a skipped cell nor an iso brick may extend it.
      const Box3 roi{Vec3{0, 0, 0}, Vec3{24, 16, float(n)}};
      anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
      anari::commitParameters(d, field);
      if (iso)
        setSheetIsosurface(s, field);
      for (float setback : {2.f, 2048.f}) {
        anari::setParameter(d, s.camera, "direction", Vec3{0, 0, 1});
        anari::setParameter(d, s.camera, "position", Vec3{12, 12, -setback});
        anari::commitParameters(d, s.camera);
        if (!iso) {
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
        } else {
          ok &= checkSheetHits(s, n, cell, setback, false);
          anari::setParameter(d, s.camera, "direction", Vec3{0, 0, -1});
          anari::setParameter(
              d, s.camera, "position", Vec3{12, 12, n + setback});
          anari::commitParameters(d, s.camera);
          ok &= checkSheetHits(s, n, cell, setback, true);
        }
      }
      if (iso && n == 4097) {
        anari::setParameter(d, field, "filter", "nearest");
        anari::commitParameters(d, field);
        ok &= checkSheetHits(s, n, cell, 2048.f, true, true);
        anari::setParameter(d, s.camera, "direction", Vec3{0, 0, 1});
        anari::setParameter(d, s.camera, "position", Vec3{12, 12, -2048});
        anari::commitParameters(d, s.camera);
        ok &= checkSheetHits(s, n, cell, 2048.f, false, true);
        // Start *inside* the plateau, one eighth voxel past its front.
        // A backstep across the ROI would invent a hit at the clip plane.
        Box3 inside = roi;
        const double width = cell ? 1. : double(n) / (n - 1);
        const double front = cell ? n - 7. : (n - 7.5) * width;
        inside[0][2] = float(front + .125 * width);
        anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, inside.data());
        anari::commitParameters(d, field);
        const double depth = s.render().depth[96 * 48 + 48];
        ok &= std::abs(depth - (2048. + front + width)) < .012;
      }
    }
  }
  return ok;
}
bool nearestMacrocellFace(anari::Device d)
{
  Scene s(d, "interactive");
  auto field = anari::newObject<anari::SpatialField>(d, "nanovdb");
  const ObjectOwner owner(d, field);
  anari::setParameter(d, field, "filter", "nearest");
  anari::setParameter(d, field, "dataCentering", "cell");
  anari::setParameter(d, s.renderer, "pixelSamples", 1);
  anari::commitParameters(d, s.renderer);

  auto check = [&](const char *label, float expected) {
    const float depth = s.render().depth[4 * 8 + 4];
    printf("nearest %s depth=%g expected=%g\n", label, depth, expected);
    return std::abs(depth - expected) < 1.e-4f;
  };

  bool ok = true;
  for (const int n : {16, 64}) {
    for (const bool reverse : {false, true}) {
      nanovdb::tools::build::Grid<float> grid(0.f);
      const int zMin = n == 16 ? -8 : 0;
      const int zMax = zMin + n;
      const int face = zMin + n / 2;
      {
        auto acc = grid.getWriteAccessor();
        acc.setValue({0, 0, zMin}, .01f);
        acc.setValue({7, 7, zMax - 1}, .01f);
        for (int x = 2; x < 6; ++x)
          for (int y = 2; y < 6; ++y)
            acc.setValue({x, y, face - int(reverse)}, 1.f);
      }
      auto handle = nanovdb::tools::createNanoGrid(grid);
      anari::setParameterArray1D(d,
          field,
          "data",
          static_cast<const uint8_t *>(handle.data()),
          handle.bufferSize());
      anari::unsetParameter(d, field, "roi");
      anari::commitParameters(d, field);
      // World z = 1.25 * local z, so the local direction is +/-0.8f.
      setSheetIsosurface(s, field, 1.25f);
      const float cameraZ = reverse ? 1.25f * zMax + 1.f : 1.25f * zMin - 1.f;
      anari::setParameter(d, s.camera, "position", Vec3{4.f, 4.f, cameraZ});
      anari::setParameter(
          d, s.camera, "direction", Vec3{0.f, 0.f, reverse ? -1.f : 1.f});
      anari::commitParameters(d, s.camera);
      const float expected = n == 16 ? 11.f : 41.f;
      ok &= check(reverse ? "reverse face" : "forward face", expected);
      if (!reverse) {
        const Box3 roi{
            Vec3{0.f, 0.f, face + .125f}, Vec3{8.f, 8.f, float(zMax)}};
        anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
        anari::commitParameters(d, field);
        ok &= check("ROI inside plateau", expected + 1.25f);
      }
      if (n == 16) {
        // At z=0, the face and the exit just beyond it both narrow to the
        // same float depth. Only the exit on the far side owns a crossing.
        for (bool expectHit : {true, false}) {
          const float outside = expectHit ? 0x1p-25f : -0x1p-25f;
          Box3 roi{Vec3{0.f, 0.f, float(zMin)}, Vec3{8.f, 8.f, float(zMax)}};
          roi[reverse ? 0 : 1][2] = reverse ? -outside : outside;
          anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi.data());
          anari::commitParameters(d, field);
          const float depth = s.render().depth[4 * 8 + 4];
          printf("nearest thin ROI exit reverse=%d hit=%d depth=%g\n",
              reverse,
              expectHit,
              depth);
          ok &=
              expectHit ? std::abs(depth - expected) < 1.e-4f : depth > 1.e10f;
        }
      }
    }
  }
  return ok;
}
} // namespace

int main()
{
  auto d = makeVisRTXDevice(status);
  const visrtx::fogtest::ObjectOwner owner(d, d);
  bool ok = roundedNearestFace(d);
  ok &= run(d, "quality");
  ok &= run(d, "interactive");
  ok &= tfLayer(d, "quality");
  ok &= tfLayer(d, "interactive");
  ok &= longSheet(d, "quality", false);
  ok &= longSheet(d, "interactive", false);
  ok &= longSheet(d, "interactive", true);
  ok &= nearestMacrocellFace(d);
  ok &= shearedSheetNormal(d);
  return ok ? 0 : 1;
}
