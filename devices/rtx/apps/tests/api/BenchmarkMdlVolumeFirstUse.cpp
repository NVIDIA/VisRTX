// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// Developer benchmark, not a timing gate. See docs/mdl-volume-first-use.md.
#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <anari/anari_cpp.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using V3 = std::array<float, 3>;
std::atomic<unsigned> errors{0};

void status(const void *,
    ANARIDevice,
    ANARIObject,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *msg)
{
  if (severity <= ANARI_SEVERITY_ERROR) {
    ++errors;
    std::fprintf(stderr, "%s\n", msg);
  }
}

// Distinct constants in the expression body (not just class defaults) give
// distinct implementations. The batch cases use separate material objects.
std::string source(unsigned index)
{
  return "mdl 1.10; import ::state::*; export material main() = material("
         "volume: material_volume(absorption_coefficient: color("
         "0.05 + 0.05 * float(state::position().z > "
      + std::to_string(index * .1) + "))));";
}

template <typename F>
void timed(const char *label, F &&work)
{
  std::printf("begin %s\n", label);
  std::fflush(stdout); // Also marks the phase in an untimed debugger run.
  const auto start = Clock::now();
  work();
  const double ms =
      std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  std::printf("%s_ms=%.3f\n", label, ms);
}
} // namespace

int main(int argc, char **argv)
{
  const std::string mode = argc == 2 ? argv[1] : "";
  if (mode != "single" && mode != "same" && mode != "distinct") {
    std::fprintf(
        stderr, "usage: BenchmarkMdlVolumeFirstUse single|same|distinct\n");
    return 2;
  }
  const unsigned count = mode == "single" ? 1 : 8;
  const unsigned expected = mode == "distinct" ? count : 1;
  auto d = makeVisRTXDevice(status);
  anari::setParameter(d, d, "forceInit", true);
  anari::commitParameters(d, d);
  uint32_t slots = 0;
  auto flush = [&] {
    if (!anari::getProperty(
            d, d, "numRegisteredMdlMaterials", slots, ANARI_WAIT))
      ++errors;
  };
  flush();
  const auto baseline = slots;
  auto world = anari::newObject<anari::World>(d);
  auto camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, camera, "direction", V3{0, 0, 1});
  anari::setParameter(d, camera, "height", 1.f);
  anari::commitParameters(d, camera);
  auto renderer = anari::newObject<anari::Renderer>(d, "quality");
  anari::setParameter(d, renderer, "pixelSamples", 1);
  anari::setParameter(d, renderer, "sampleLimit", 0);
  anari::commitParameters(d, renderer);
  auto frame = anari::newObject<anari::Frame>(d);
  anari::setParameter(d, frame, "size", std::array<uint32_t, 2>{1, 1});
  anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, frame, "world", world);
  anari::setAndReleaseParameter(d, frame, "camera", camera);
  anari::setAndReleaseParameter(d, frame, "renderer", renderer);
  anari::commitParameters(d, frame);
  flush();

  // Hold the original objects alive throughout the warm pass. Repeating with
  // newly created material and volume instances tests binding reuse, not just
  // the no-op finalize of an already-prepared instance.
  std::vector<anari::Material> materials;
  std::vector<anari::Volume> volumes;
  for (unsigned pass = 0; pass != 2; ++pass) {
    timed(pass ? "warm_materials" : "cold_materials", [&] {
      for (unsigned i = 0; i < count; ++i) {
        auto m = anari::newObject<anari::Material>(d, "mdl");
        anari::setParameter(d, m, "sourceType", "code");
        anari::setParameter(d, m, "source", source(mode == "distinct" ? i : 0));
        anari::commitParameters(d, m);
        materials.push_back(m);
      }
      flush();
    });
    timed(pass ? "warm_volumes" : "cold_volumes", [&] {
      for (unsigned i = 0; i < count; ++i) {
        auto v = anari::newObject<anari::Volume>(d, "mdl");
        const float x = 3.f * i;
        const float box[] = {x - 1, -1, 1, x + 1, 1, 2};
        anariSetParameter(d, v, "extent", ANARI_FLOAT32_BOX3, box);
        anari::setParameter(d, v, "extinctionMajorant", .1f);
        anari::setParameter(d, v, "material", materials[pass * count + i]);
        anari::commitParameters(d, v);
        volumes.push_back(v);
      }
      flush();
    });
    for (unsigned i = 0; i < count; ++i) {
      bool valid = false;
      if (!anari::getProperty(
              d, volumes[pass * count + i], "valid", valid, ANARI_WAIT)
          || !valid) {
        std::fprintf(
            stderr, "invalid prepared volume %u in pass %u\n", i, pass);
        ++errors;
      }
    }
    if (!pass) {
      anari::setParameterArray1D(d, world, "volume", volumes.data(), count);
      anari::commitParameters(d, world);
      flush();
      int previousSamples = 0;
      for (const char *label : {"first_frame", "reuse_frame"}) {
        bool reset = false;
        if (!anari::getProperty(d, frame, "nextFrameReset", reset, ANARI_WAIT))
          ++errors;
        timed(label, [&] {
          anari::render(d, frame);
          anari::wait(d, frame);
        });
        int samples = 0;
        if (!anari::getProperty(d, frame, "numSamples", samples, ANARI_WAIT)
            || samples != (reset ? 0 : previousSamples) + 1) {
          std::fprintf(stderr, "%s did not accumulate a sample\n", label);
          ++errors;
        }
        previousSamples = samples;
      }
    }
  }
  std::printf("case=%s instances=%u implementations=%u expected=%u errors=%u\n",
      argv[1],
      count,
      slots - baseline,
      expected,
      errors.load());
  for (auto v : volumes)
    anari::release(d, v);
  for (auto m : materials)
    anari::release(d, m);
  anari::release(d, frame);
  anari::release(d, world);
  anari::release(d, d);
  return slots == baseline + expected && errors == 0 ? 0 : 1;
}
