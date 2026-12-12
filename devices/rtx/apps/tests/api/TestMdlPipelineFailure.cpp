// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: BSD-3-Clause

#include "../MdlModuleReuseFixture.h"
#include "Object.h"

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>
#include <nonstd/scope.hpp>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace visrtx::mdl {
// Inject on the registry's owning thread; no production failure switch.
struct MaterialRegistryTestAccess
{
  static void swapFirstPtx(MaterialRegistry &registry, std::vector<char> &ptx)
  {
    registry.m_targetCodes.at(0).ptxBlob.swap(ptx);
  }
};
} // namespace visrtx::mdl

namespace {
void require(bool ok, const char *why)
{
  if (!ok)
    throw std::runtime_error(why);
}

struct Diagnostics
{
  // Two distinct tints have identical PTX. Every build containing both emits
  // one reuse message, even when a different live module fails afterwards.
  std::atomic<unsigned> attempts{0}, moduleFailures{0}, errors{0};
};

void status(const void *user,
    ANARIDevice,
    ANARIObject,
    ANARIDataType,
    ANARIStatusSeverity severity,
    ANARIStatusCode,
    const char *message)
{
  auto &log = *static_cast<Diagnostics *>(const_cast<void *>(user));
  if (std::strstr(message, "Reusing MDL OptiX module for slot"))
    ++log.attempts;
  if (severity <= ANARI_SEVERITY_ERROR) {
    if (std::strstr(message, "optixModuleCreate failed for an MDL material"))
      ++log.moduleFailures;
    ++log.errors;
    std::fprintf(stderr, "%s\n", message);
  }
}

template <typename T, typename O>
T property(anari::Device d, O object, const char *name)
{
  T value{};
  require(anari::getProperty(d, object, name, value, ANARI_WAIT), name);
  return value;
}

void run()
{
  Diagnostics log;
  auto d = makeVisRTXDevice(status, &log);
  auto deviceCleanup = nonstd::make_scope_exit([&] { anari::release(d, d); });
  auto makeMaterial = [&](const std::string &source) {
    auto m = anari::newObject<anari::Material>(d, "mdl");
    anari::setParameter(d, m, "sourceType", "code");
    anari::setParameter(d, m, "source", source);
    anari::setParameter(d, m, "materialName", "test");
    anari::commitParameters(d, m);
    return m;
  };
  auto first = makeMaterial("mdl 1.6; export material test()=material();");
  auto materialCleanup =
      nonstd::make_scope_exit([&] { anari::release(d, first); });
  auto camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::commitParameters(d, camera);
  auto world = anari::newObject<anari::World>(d);
  anari::commitParameters(d, world);
  auto sceneCleanup = nonstd::make_scope_exit([&] {
    anari::release(d, world);
    anari::release(d, camera);
  });
  using Color = std::array<float, 4>;
  auto makeFrame = [&] {
    auto renderer = anari::newObject<anari::Renderer>(d, "interactive");
    anari::setParameter(d, renderer, "background", Color{.25f, 0.f, 0.f, 1.f});
    anari::setParameter(d, renderer, "pixelSamples", 1);
    anari::setParameter(d, renderer, "sampleLimit", 0);
    anari::commitParameters(d, renderer);
    auto frame = anari::newObject<anari::Frame>(d);
    anari::setParameter(d, frame, "size", std::array<unsigned, 2>{4, 4});
    anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
    anari::setParameter(d, frame, "camera", camera);
    anari::setParameter(d, frame, "world", world);
    anari::setAndReleaseParameter(d, frame, "renderer", renderer);
    anari::commitParameters(d, frame);
    return frame;
  };
  auto frame = makeFrame();
  auto frameCleanup =
      nonstd::make_scope_exit([&] { anari::release(d, frame); });
  auto draw = [&](anari::Frame f) {
    anari::render(d, f);
    anari::wait(d, f);
  };
  auto samples = [&] { return property<int>(d, frame, "numSamples"); };
  auto duration = [&] { return property<float>(d, frame, "duration"); };
  auto reset = [&] { return property<bool>(d, frame, "nextFrameReset"); };
  draw(frame);
  const int spp = samples();
  draw(frame);
  draw(frame);
  const int accumulated = samples();
  require(spp > 0 && accumulated > spp && duration() > 0.f && !log.errors,
      "baseline accumulation and timing");

  auto a = makeMaterial(moduleReuseSource(0));
  auto b = makeMaterial(moduleReuseSource(1));
  auto tintsCleanup = nonstd::make_scope_exit([&] {
    if (a)
      anari::release(d, a);
    anari::release(d, b);
  });
  anari::setParameter(d, frame, "accumulationVersion", uint64_t(1));
  anari::commitParameters(d, frame);
  require(property<uint32_t>(d, d, "numRegisteredMdlMaterials") == 3,
      "expected three distinct live surface slots");

  std::vector<char> ptx{'!'};
  auto *object = reinterpret_cast<visrtx::Object *>(first);
  auto *state = static_cast<visrtx::DeviceGlobalState *>(
      object->helium::BaseObject::deviceState());
  auto &mdl = *state->mdl;
  auto swapPtx = [&] {
    mdl.coordinator.invokeSerial([&] {
      visrtx::mdl::MaterialRegistryTestAccess::swapFirstPtx(
          mdl.materialRegistry, ptx);
    });
  };
  swapPtx();
  draw(frame);
  const unsigned firstErrors = log.errors;
  require(log.attempts == 1 && log.moduleFailures == 1,
      "first bad live module not rejected");
  require(samples() == accumulated && reset() && duration() == 0.f,
      "first failed frame consumed samples/reset or reported a stale duration");
  draw(frame);
  std::printf(
      "after two bad frames: builds=%u errors=%u (first=%u) samples=%d (was %d) duration=%g reset=%d\n",
      log.attempts.load(),
      log.errors.load(),
      firstErrors,
      samples(),
      accumulated,
      duration(),
      reset());
  require(log.attempts == 1 && log.errors == firstErrors,
      "retried unchanged bad PTX");
  require(samples() == accumulated && reset() && duration() == 0.f,
      "skipped frame consumed samples/reset or reported a stale duration");

  // Repair the bytes without advancing the version. Only a fresh renderer can
  // launch. The failed one must still wait for a real registry change.
  swapPtx();
  auto other = makeFrame();
  draw(other);
  const int otherSamples = property<int>(d, other, "numSamples");
  anari::release(d, other);
  require(otherSamples > 0 && log.attempts == 2,
      "failure leaked to another renderer");
  draw(frame);
  require(log.attempts == 2 && log.errors == firstErrors
          && samples() == accumulated,
      "failed renderer retried without a registry change");

  // Leave a hole; a released module is legal, unlike a live module that failed.
  anari::release(d, a);
  a = nullptr;
  draw(frame);
  const auto pixels = anari::map<Color>(d, frame, "channel.color");
  require(pixels.data != nullptr, "missing recovered framebuffer");
  const auto red = pixels.data[0][0];
  anari::unmap(d, frame, "channel.color");
  std::printf("after retiring a slot: radiance=%g samples=%d duration=%g\n",
      red,
      samples(),
      duration());
  require(std::abs(red - .25f) < .001f && samples() == spp && !reset()
          && duration() > 0.f && log.errors == firstErrors,
      "registry change did not recover and restart accumulation");
}
} // namespace

int main()
{
  try {
    run();
    std::puts("MDL pipeline failure cache and frame recovery passed");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
