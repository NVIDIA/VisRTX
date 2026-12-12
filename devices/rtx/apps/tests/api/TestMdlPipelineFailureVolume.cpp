// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: BSD-3-Clause

#include "../MdlModuleReuseFixture.h"
#include "MdlVolumeTestScene.h"
#include "Object.h"

namespace visrtx::mdl {
// Test executable only. Replace the active medium's real module without
// teaching the device about a fault-injection parameter or environment flag.
struct MaterialRegistryTestAccess
{
  static void swapVolumePtx(MaterialRegistry &registry, std::vector<char> &ptx)
  {
    for (auto &slot : registry.m_targetCodes) {
      if (!slot.volumePtxBlob.empty()) {
        slot.volumePtxBlob.swap(ptx);
        return;
      }
    }
    throw std::runtime_error("no live volume PTX to test");
  }
};
} // namespace visrtx::mdl

namespace {
unsigned attempts = 0;
unsigned moduleFailures = 0;
void status(const void *user,
    ANARIDevice d,
    ANARIObject object,
    ANARIDataType type,
    ANARIStatusSeverity severity,
    ANARIStatusCode code,
    const char *message)
{
  // The two distinct tints share one surface module. Each build of a snapshot
  // containing both therefore emits exactly one reuse diagnostic, even when a
  // different module fails later. Count builds independently of errors.
  if (std::strstr(message, "Reusing MDL OptiX module for slot"))
    ++attempts;
  if (severity == ANARI_SEVERITY_ERROR
      && std::strstr(message, "optixModuleCreate failed for an MDL material"))
    ++moduleFailures;
  Scene::status(user, d, object, type, severity, code, message);
}

template <typename T>
T property(Scene &s, const char *name)
{
  T value{};
  require(anari::getProperty(s.d, s.frame, name, value, ANARI_WAIT), name);
  return value;
}

void run()
{
  Scene s(status);
  s.mode("interactive");
  s.coefficients(V3{.25f, .25f, .25f}, V3{});
  const float expected = std::exp(-.25f);
  require(std::abs(s.image(s.mdl)[0] - expected) < .015f, "baseline medium");
  const int spp = property<int>(s, "numSamples");
  s.renderImage(); // Resolve the initial scene commit's accumulation reset.
  s.renderImage();
  const int accumulated = property<int>(s, "numSamples");
  require(spp > 0 && accumulated > spp && property<float>(s, "duration") > 0.f,
      "baseline accumulation and timing");

  std::array<anari::Material, 2> tints;
  for (int i = 0; i < 2; ++i) {
    tints[i] = anari::newObject<anari::Material>(s.d, "mdl");
    anari::setParameter(s.d, tints[i], "sourceType", "code");
    anari::setParameter(s.d, tints[i], "source", moduleReuseSource(i));
    anari::setParameter(s.d, tints[i], "materialName", "test");
    anari::commitParameters(s.d, tints[i]);
  }
  anari::setParameter(s.d, s.frame, "accumulationVersion", uint64_t(1));
  anari::commitParameters(s.d, s.frame);
  uint32_t slots = 0;
  require(anari::getProperty(
              s.d, s.d, "numRegisteredMdlMaterials", slots, ANARI_WAIT)
          && slots == 3,
      "flush both new surface-only slots");

  std::vector<char> ptx{'!'};
  auto *material = reinterpret_cast<visrtx::Object *>(s.material);
  auto *state = static_cast<visrtx::DeviceGlobalState *>(
      material->helium::BaseObject::deviceState());
  auto &mdl = *state->mdl;
  auto swapPtx = [&] {
    mdl.coordinator.invokeSerial([&] {
      visrtx::mdl::MaterialRegistryTestAccess::swapVolumePtx(
          mdl.materialRegistry, ptx);
    });
  };
  swapPtx();
  auto draw = [&] {
    anari::render(s.d, s.frame);
    anari::wait(s.d, s.frame);
  };
  draw();
  const unsigned firstErrors = s.errors;
  require(
      attempts == 1 && moduleFailures == 1, "first bad live module rejected");
  draw(); // Same bad bytes: no rebuild and no repeated skip diagnostic.
  const float skippedDuration = property<float>(s, "duration");
  printf(
      "after two identical frames: builds=%u errors=%u (first=%u) duration=%g\n",
      attempts,
      s.errors,
      firstErrors,
      skippedDuration);
  require(
      attempts == 1 && s.errors == firstErrors, "retried unchanged bad PTX");
  require(property<int>(s, "numSamples") == accumulated
          && property<bool>(s, "nextFrameReset") && skippedDuration == 0.f,
      "skipped frame consumed samples/reset or reported a stale duration");

  // Repair the test data without notifying the registry. A fresh renderer
  // must build successfully, while the failed renderer must still not launch.
  swapPtx();
  auto other = anari::newObject<anari::Renderer>(s.d, "interactive");
  anari::commitParameters(s.d, other);
  auto frame = anari::newObject<anari::Frame>(s.d);
  anari::setParameter(s.d, frame, "size", std::array<unsigned, 2>{1, 1});
  anari::setParameter(s.d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(s.d, frame, "camera", s.camera);
  anari::setParameter(s.d, frame, "world", s.world);
  anari::setAndReleaseParameter(s.d, frame, "renderer", other);
  anari::commitParameters(s.d, frame);
  anari::render(s.d, frame);
  int samples = 0;
  require(anari::getProperty(s.d, frame, "numSamples", samples, ANARI_WAIT)
          && samples > 0 && attempts == 2,
      "failure leaked to another renderer");
  anari::release(s.d, frame);
  draw();
  require(attempts == 2 && s.errors == firstErrors
          && property<int>(s, "numSamples") == accumulated,
      "failed renderer retried without a registry change");

  // Retiring a slot advances the real registry timestamp (no frame recommit).
  s.errors = 0;
  anari::release(s.d, tints[0]);
  const auto recovered = s.renderImage();
  const int recoveredSamples = property<int>(s, "numSamples");
  const float duration = property<float>(s, "duration");
  printf(
      "after retiring a slot: radiance=%g expected=%g samples=%d (was %d) duration=%g\n",
      recovered[0],
      expected,
      recoveredSamples,
      accumulated,
      duration);
  require(std::abs(recovered[0] - expected) < .015f && recoveredSamples == spp
          && !property<bool>(s, "nextFrameReset") && duration > 0.f,
      "registry change did not recover and restart accumulation");
  anari::release(s.d, tints[1]);
}
} // namespace

int main()
{
  try {
    run();
    puts("MDL pipeline failure cache and frame recovery passed");
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
