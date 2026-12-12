/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include "MDL.h"

#include "gpu/gpu_objects.h"
#include "gpu/sbt.h"
#include "material/EmissionPolicy.h"

#include "libmdl/ArgumentBlockDescriptor.h"
#include "libmdl/ArgumentBlockInstance.h"
#include "libmdl/EmissionFold.h"
#include "libmdl/EmissionIR.h"
#include "libmdl/helpers.h"
#include "libmdl/source_name_utils.h"
#include "material/Material.h"
#include "mdl/MaterialRegistry.h"
#include "optix_visrtx.h"
#include "sampler/Sampler.h"

#include <anari/frontend/anari_enums.h>

#include <anari/frontend/type_utility.h>
#include <helium/utility/IntrusivePtr.h>
#include <mi/base/handle.h>
#include <mi/neuraylib/ivalue.h>

#include <cstdio>
#include <iterator>
#include <nonstd/scope.hpp>

#include <fmt/core.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>

using namespace std::string_view_literals;

namespace visrtx {

namespace {

constexpr auto SCENE_DATA_PREFIX = "sceneData."sv;

// Collect worker failures as empty results so finalize can use the fallback.
mdl::MaterialRegistry::AcquiredMaterial collectAcquire(
    std::future<mdl::MaterialRegistry::AcquiredMaterial> &future)
{
  try {
    return future.get();
  } catch (...) {
    return {};
  }
}

// Value source that folds the emission IR against this material instance's live
// arguments and bound samplers. Keyed by class-compilation argument name, which
// is how the argument block and the sampler descriptors are keyed.
struct MDLValueSource : libmdl::EmissionValueSource
{
  const libmdl::ArgumentBlockInstance *argBlock{nullptr};
  std::map<std::string, Sampler *> samplersByName;

  bool color(const std::string &name, std::array<float, 3> &out) const override
  {
    if (!argBlock)
      return false;
    if (auto v = argBlock->getFloat3Value(name)) {
      out = {(*v)[0], (*v)[1], (*v)[2]};
      return true;
    }
    return false;
  }
  bool boolean(const std::string &, bool &) const override
  {
    return false;
  }
  bool resourceByName(
      const std::string &, libmdl::ResourceStats &) const override
  {
    // A module-default (body-literal) texture resolves under its URL, not a
    // parameter name, so it is not reachable here — leaves the fold Unknown,
    // which is safe (forward-only). Argument-bound textures resolve below.
    return false;
  }
  bool resourceByParam(
      const std::string &name, libmdl::ResourceStats &out) const override
  {
    auto it = samplersByName.find(name);
    if (it == samplersByName.end()) {
      // No sampler bound to this texture argument ⇒ the MDL lookup is invalid
      // and folds to 0 (ADR 0007 A5). An unbound emissive texture emits nothing
      // and is not a Geometry Light.
      out = libmdl::ResourceStats{}; // valid == false
      return true;
    }
    if (!it->second || !it->second->isValid())
      return false; // bound but not yet resolvable ⇒ Unknown (still registers)
    out = it->second->emissionStats();
    return true;
  }
};

} // namespace

MDL::MDL(DeviceGlobalState *d) : Material(d) {}

MDL::~MDL()
{
  discardPendingAcquire();
  if (!m_acquiredSourceKey.empty()) {
    auto &mdl = *deviceState()->mdl;
    mdl.coordinator.invokeSerial(
        [&] { mdl.materialRegistry.releaseMaterial(m_acquiredSourceKey); });
  }
  clearSamplers();
}

// Prefetch acquires a source reference even if finalize never adopts it.
void MDL::discardPendingAcquire()
{
  if (m_pendingAcquire.valid()) {
    auto stale = collectAcquire(m_pendingAcquire);
    if (!stale.sourceKey.empty()) {
      auto &mdl = *deviceState()->mdl;
      mdl.coordinator.invokeSerial(
          [&] { mdl.materialRegistry.releaseMaterial(stale.sourceKey); });
    }
  }
  m_pendingAcquireKey.clear();
}

void MDL::clearSamplers()
{
  auto &samplerRegistry = deviceState()->mdl->samplerRegistry;
  for (auto *samplers : {&m_samplers, &m_volumeSamplers}) {
    for (auto &samplerDesc : *samplers) {
      if (!samplerDesc.sampler)
        continue;
      if (samplerDesc.isFromRegistry)
        samplerRegistry.releaseSampler(samplerDesc.sampler);
      else
        samplerDesc.sampler->refDec(helium::INTERNAL);
    }
    samplers->clear();
  }
}

namespace {
// A collision-free key for a resolved (sourceType, source, materialName) triple
// so finalize can tell whether the prefetch it started still matches.
std::string sourceKey(const std::string &sourceType,
    const std::string &source,
    const std::optional<std::string> &materialName)
{
  return sourceType + '\x1e' + source + '\x1e'
      + materialName.value_or(std::string("\x1f"));
}
} // namespace

void MDL::beginAsyncAcquire()
{
  discardPendingAcquire();

  auto sourceType = getParamString("sourceType", "module");
  auto source = getParamString("source", "::visrtx::default::diffuseWhite");
  std::optional<std::string> materialName;
  if (hasParam("materialName"))
    materialName = getParamString("materialName", "main");
  if (m_sourceHandoff) {
    sourceType = m_sourceHandoff->sourceType;
    source = m_sourceHandoff->source;
    materialName = m_sourceHandoff->materialName;
  }

  // Unchanged source: syncSource() early-outs, so there is nothing to prefetch.
  if (source == m_source && sourceType == m_sourceType
      && materialName == m_materialName)
    return;

  const bool isMdle = libmdl::endsWith(source, ".mdle");
  auto &mdl = *deviceState()->mdl;

  // Only the common code/module paths prefetch. MDLE and error paths submit
  // to the same pool in syncSource(), where the commit thread waits for them.
  if (sourceType == "code" && (hasParam("source") || m_sourceHandoff)) {
    m_pendingAcquire = mdl.materialRegistry.acquireMaterialAsync(
        mdl.coordinator, source, materialName.value_or("main"), true);
    m_pendingAcquireKey = sourceKey(sourceType, source, materialName);
  } else if (sourceType == "module" && !isMdle) {
    std::string moduleName;
    std::string material;
    if (materialName) {
      moduleName = libmdl::normalizeModuleName(source);
      material = *materialName;
    } else {
      std::tie(moduleName, material) =
          libmdl::parseMaterialSourceName(source, &mdl.core);
    }
    if (!moduleName.empty() && !material.empty()) {
      m_pendingAcquire = mdl.materialRegistry.acquireMaterialAsync(
          mdl.coordinator, moduleName, material, false);
      m_pendingAcquireKey = sourceKey(sourceType, source, materialName);
    }
  }
}

void MDL::commitParameters()
{
  m_parameterMap.clear();
  for (auto param = params_begin(); param != params_end(); ++param) {
    m_parameterMap[param->first] = param->second;
  }
  for (const auto &[name, value] : m_parameterOverrides)
    m_parameterMap[name] = value;
  Material::commitParameters();

  // Start compiling now so a whole flush of materials compiles in parallel;
  // finalize() collects the result.
  beginAsyncAcquire();
}

void MDL::finalize()
{
  syncSource();
  syncImplementationIndex();
  validateArgumentNames();
  syncParameters();
  syncVolumeParameters();
  syncSceneData();

  if (m_argumentBlockInstance.has_value()) {
    if (const auto &argBlockData =
            m_argumentBlockInstance->getArgumentBlockData();
        !argBlockData.empty()) {
      m_argBlockBuffer.upload(data(argBlockData), size(argBlockData));
    } else {
      m_argBlockBuffer.reset();
    }
  } else {
    m_argBlockBuffer.reset();
  }

  // Fold the compile-time emission IR (keyed by the uuid syncSource just
  // resolved) against this instance's live arguments and samplers into the
  // emission descriptor. Do it BEFORE Material::finalize(), which uploads
  // gpuData() — a stale sampleability flag there zeroes the hit-side next-event
  // pdf and the deposit double-counts. The light-set refresh follows (not in
  // commitParameters, where the flag would be stale on the commit that first
  // introduces or removes emission).
  auto &mdlState = *deviceState()->mdl;
  const libmdl::EmissionIR emissionIR = mdlState.coordinator.invokeSerial(
      [&] { return mdlState.materialRegistry.getEmissionIR(m_uuid); });
  MDLValueSource values;
  values.argBlock =
      m_argumentBlockInstance ? &*m_argumentBlockInstance : nullptr;
  for (const auto &desc : m_samplers) {
    if (desc.sampler)
      values.samplersByName.emplace(desc.name, desc.sampler);
  }
  m_emissionDescriptor = libmdl::foldEmissionDescriptor(emissionIR, values);

  Material::finalize();

  refreshEmissionLightSet();
}

// Texture IDs can also occur inside a captured array or struct.
static void collectTextureOffsets(
    const mi::neuraylib::ITarget_value_layout &layout,
    mi::neuraylib::Target_value_layout_state state,
    std::vector<size_t> &offsets)
{
  for (mi::Size i = 0; i < layout.get_num_elements(state); ++i) {
    auto child = layout.get_nested_state(i, state);
    mi::neuraylib::IValue::Kind kind;
    mi::Size size;
    const auto offset = layout.get_layout(kind, size, child);
    if (kind == mi::neuraylib::IValue::VK_TEXTURE)
      offsets.push_back(offset);
    else if (kind == mi::neuraylib::IValue::VK_ARRAY
        || kind == mi::neuraylib::IValue::VK_STRUCT)
      collectTextureOffsets(layout, child, offsets);
  }
}

void MDL::prepareVolume()
{
  // RegisteredObject queues a constructor-time flush. It can acquire the
  // default surface, but has no application commit snapshot for the volume.
  if (!lastCommitted() || !m_volumePending)
    return;
  auto &mdl = *deviceState()->mdl;
  auto binding = mdl.coordinator.invokeSerial([&] {
    return mdl.materialRegistry.ensureVolume(
        m_acquiredSourceKey, mdl.coordinator);
  });
  m_volumePending = false;
  m_volumeError = binding.error;
  if (!binding.arguments)
    return;
  m_volumeEmission = std::move(binding.emission);
  m_volumeSceneData = std::move(binding.strings);
  m_volumeArgumentBlockInstance = mdl.coordinator.invokeSerial([&] {
    return mdl.materialRegistry.createArgumentBlock(*binding.arguments);
  });
  acquireDefaults(*binding.arguments, m_volumeSamplers);
  const auto &args = *binding.arguments;
  if (args.m_argumentBlockLayout.is_valid_interface())
    collectTextureOffsets(
        *args.m_argumentBlockLayout.get(), {}, m_volumeTextureOffsets);
  for (const auto &texture : args.m_defaultAndBodyTextureDescriptors) {
    const uint32_t id = texture.knownIndex + 1;
    if (id < args.m_targetCode->get_texture_count()
        && args.m_targetCode->get_texture_is_body_resource(id))
      m_volumeBodyTextureIds.push_back(id);
  }
  syncVolumeParameters();
  upload();
}

void MDL::syncVolumeParameters()
{
  syncParameters(true);
  while (!m_volumeSamplers.empty() && m_volumeSamplers.back().free())
    m_volumeSamplers.pop_back();
  m_volumeTextureSlots.clear();
  if (!m_volumeArgumentBlockInstance) {
    m_volumeArgBlockBuffer.reset();
    return;
  }

  // Reserve IDs baked into the generated code. Captured IDs are relocatable:
  // pack only the resources referenced by the live argument block, leaving
  // the CPU defaults in their original slots for the next reset.
  std::map<Sampler *, uint32_t> assigned;
  for (auto id : m_volumeBodyTextureIds) {
    if (m_volumeTextureSlots.size() < id)
      m_volumeTextureSlots.resize(id);
    m_volumeTextureSlots[id - 1] = id;
    assigned.emplace(m_volumeSamplers[id - 1].sampler, id);
  }
  const auto bytes = m_volumeArgumentBlockInstance->getArgumentBlockData();
  if (bytes.empty()) {
    m_volumeArgBlockBuffer.reset();
    return;
  }
  if (m_volumeTextureOffsets.empty()) {
    m_volumeArgBlockBuffer.upload(bytes.data(), bytes.size());
    return;
  }
  std::vector<std::byte> packed(bytes.begin(), bytes.end());
  size_t next = 0;
  for (auto offset : m_volumeTextureOffsets) {
    uint32_t id;
    std::memcpy(&id, packed.data() + offset, sizeof(id));
    if (!id)
      continue;
    auto *sampler = m_volumeSamplers[id - 1].sampler;
    uint32_t gpuId = 0;
    if (sampler) {
      auto [entry, inserted] = assigned.emplace(sampler, 0);
      if (inserted) {
        while (next < m_volumeTextureSlots.size() && m_volumeTextureSlots[next])
          ++next;
        if (next == m_volumeTextureSlots.size())
          m_volumeTextureSlots.push_back(id);
        else
          m_volumeTextureSlots[next] = id;
        entry->second = ++next;
      }
      gpuId = entry->second;
    }
    std::memcpy(packed.data() + offset, &gpuId, sizeof(gpuId));
  }
  m_volumeArgBlockBuffer.upload(packed);
}

bool MDL::volumeMayEmit() const
{
  if (m_volumeEmission.constantZero)
    return false;
  if (!m_volumeEmission.argument.empty() && m_volumeArgumentBlockInstance) {
    const auto c = m_volumeArgumentBlockInstance->getFloat3Value(
        m_volumeEmission.argument);
    if (c && (*c)[0] == 0.f && (*c)[1] == 0.f && (*c)[2] == 0.f)
      return false;
  }
  return true;
}

uint32_t MDL::volumeFieldId(std::string_view name) const
{
  return m_volumeSceneData.find(name).value_or(~0u);
}

const char *MDL::volumeError() const
{
  if (!m_volumeError.empty())
    return m_volumeError.c_str();
  // A material with no successful acquire has no compiler error cached here.
  // An empty argument *block* is valid; an absent instance is not.
  if (m_implementationIndex
          == mdl::MaterialRegistry::INVALID_IMPLEMENTATION_INDEX
      || !m_volumeArgumentBlockInstance)
    return "MDL volume binding not prepared";
  if (m_volumeTextureSlots.size()
      > std::extent_v<decltype(MaterialGPUData::MDL::volumeSamplers)>)
    return "too many MDL volume texture resources";
  return nullptr;
}

bool MDL::emissionIsSampleable() const
{
  // The surface slot registers as a Geometry Light iff the folded descriptor is
  // non-null and faithfully NEE-evaluable (ADR 0007). Textured/Unknown-verdict
  // diffuse emission registers with the device evaluating the true radiance at
  // the sampled point; an all-black texture folds to ProvablyNull and is
  // excluded; signed, geometric-state-dependent, spot/measured, or power-mode
  // emission stays forward-only (unbiased) rather than registering
  // unfaithfully.
  return isRegisterable(m_emissionDescriptor.surface);
}

vec3 MDL::emissionAverage() const
{
  // The non-negative meanPositive magnitude proxy (radiance = intensity / PI),
  // folded from the live arguments/samplers. Weights the Light Pick only; a
  // unit proxy stands in when the intensity magnitude is not host-known.
  const auto &m = m_emissionDescriptor.surface.magnitude;
  return vec3(m[0], m[1], m[2]);
}

void MDL::syncSource()
{
  auto sourceType = getParamString("sourceType", "module");
  auto source = getParamString("source", "::visrtx::default::diffuseWhite");
  std::optional<std::string> materialName;
  if (hasParam("materialName"))
    materialName = getParamString("materialName", "main");
  // A subclass that generated its source THIS flush hands it over directly —
  // the params it staged are invisible to the getters above until next flush.
  if (m_sourceHandoff) {
    sourceType = m_sourceHandoff->sourceType;
    source = m_sourceHandoff->source;
    materialName = m_sourceHandoff->materialName;
  }

  // A change to any selection input triggers a full material reload.
  if (source == m_source && sourceType == m_sourceType
      && materialName == m_materialName) {
    discardPendingAcquire();
    return;
  }

  auto &materialRegistry = deviceState()->mdl->materialRegistry;
  auto &coordinator = deviceState()->mdl->coordinator;

  mdl::MaterialRegistry::AcquiredMaterial acquired;

  // Even non-prefetched requests use the pool: compiling on the coordinator
  // would bypass VISRTX_MDL_COMPILE_THREADS=1. Wait on this commit thread,
  // never on the coordinator that workers need for their bookkeeping.
  auto acquire = [&](const std::string &moduleOrSource,
                     const std::string &material,
                     bool fromCode = false) {
    auto future = materialRegistry.acquireMaterialAsync(
        coordinator, moduleOrSource, material, fromCode);
    return collectAcquire(future);
  };

  const bool isMdle = libmdl::endsWith(source, ".mdle");

  // Consume the compile started in commitParameters when it still matches this
  // resolved source; otherwise release its slot so a superseded prefetch never
  // leaks, and fall through to a synchronous acquire.
  const auto key = sourceKey(sourceType, source, materialName);
  bool resolvedFromPrefetch = false;
  if (m_pendingAcquire.valid()) {
    if (m_pendingAcquireKey == key) {
      acquired = collectAcquire(m_pendingAcquire);
      resolvedFromPrefetch = true;
      if (acquired.uuid == libmdl::Uuid{})
        reportMessage(ANARI_SEVERITY_ERROR,
            "MDL::syncSource(): async compile failed for '%s'",
            source.c_str());
    } else {
      discardPendingAcquire();
    }
    m_pendingAcquire = {};
    m_pendingAcquireKey.clear();
  }

  if (resolvedFromPrefetch) {
    // Already have the acquired material from the worker.
  } else if (sourceType == "code") {
    if (!hasParam("source") && !m_sourceHandoff) {
      reportMessage(ANARI_SEVERITY_ERROR,
          "MDL::syncSource(): sourceType 'code' requires a 'source' parameter");
    } else {
      acquired = acquire(source, materialName.value_or("main"), true);
      if (acquired.uuid == libmdl::Uuid{})
        reportMessage(ANARI_SEVERITY_ERROR,
            "MDL::syncSource(): failed to compile inline 'code' material");
    }
  } else if (sourceType == "mdle" || isMdle) {
    // .mdle sources funnel here regardless of sourceType, so there is one
    // validation path and one diagnostic for MDLE.
    if (!isMdle) {
      reportMessage(ANARI_SEVERITY_ERROR,
          "MDL::syncSource(): sourceType 'mdle' requires a '.mdle' source, got '%s'",
          source.c_str());
    } else if (materialName && *materialName != "main") {
      reportMessage(ANARI_SEVERITY_ERROR,
          "MDL::syncSource(): MDLE modules only expose 'main', got materialName '%s'",
          materialName->c_str());
    } else {
      acquired = acquire(source, "main");
      if (acquired.uuid == libmdl::Uuid{})
        reportMessage(ANARI_SEVERITY_ERROR,
            "MDL::syncSource(): failed to acquire MDLE material '%s'",
            source.c_str());
    }
  } else if (sourceType == "module") {
    std::string moduleName;
    std::string material;
    if (materialName) {
      moduleName = libmdl::normalizeModuleName(source);
      material = *materialName;
    } else {
      std::tie(moduleName, material) =
          libmdl::parseMaterialSourceName(source, &deviceState()->mdl->core);
    }
    if (moduleName.empty() || material.empty()) {
      reportMessage(ANARI_SEVERITY_ERROR,
          "MDL::syncSource(): could not parse material source name '%s'",
          source.c_str());
    } else {
      acquired = acquire(moduleName, material);
      if (acquired.uuid == libmdl::Uuid{})
        reportMessage(ANARI_SEVERITY_ERROR,
            "MDL::syncSource(): failed to acquire material '%s'",
            source.c_str());
    }
  } else {
    reportMessage(ANARI_SEVERITY_ERROR,
        "MDL::syncSource(): sourceType must be 'module', 'mdle' or 'code', got '%s'",
        sourceType.c_str());
  }

  const bool sourceFailed = acquired.uuid == libmdl::Uuid{};
  // Any failure path falls back to the default material so a committed MDL
  // material always ends up with a valid argument block.
  if (acquired.uuid == libmdl::Uuid{}) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "MDL::syncSource(): falling back to ::visrtx::default::diffuseWhite");
    acquired = acquire("::visrtx::default", "diffuseWhite");
  }

  // Record the requested values on every path: an identical re-commit is then a
  // cheap no-op, while changing any input re-triggers a load.
  m_source = source;
  m_sourceType = sourceType;
  m_materialName = materialName;

  if (acquired.uuid == libmdl::Uuid{}) {
    // Even the fallback failed; keep the previous descriptors and arguments.
    reportMessage(ANARI_SEVERITY_ERROR,
        "MDL::syncSource(): failed to acquire fallback material");
    return;
  }

  // The fallback has its own key, independent of the failed request above.
  if (!m_acquiredSourceKey.empty())
    coordinator.invokeSerial(
        [&] { materialRegistry.releaseMaterial(m_acquiredSourceKey); });
  m_acquiredSourceKey = std::move(acquired.sourceKey);
  m_uuid = acquired.uuid;
  m_argumentBlockInstance = coordinator.invokeSerial(
      [&] { return materialRegistry.createArgumentBlock(acquired.arguments); });
  m_diffuseReflectionOnly = acquired.diffuseReflectionOnly;
  m_volumePending = !sourceFailed;
  m_volumeError = sourceFailed ? "invalid MDL material source" : "";
  m_volumeSceneData = {};
  m_volumeArgumentBlockInstance.reset();
  m_volumeBodyTextureIds.clear();
  m_volumeTextureOffsets.clear();
  m_sceneDataInstance.emplace(acquired.sceneData);
  // A fresh instance may be entirely unbound and report no CPU-table change.
  // Discard the previous source's GPU table so the initial upload still runs.
  m_sceneDataBuffer.reset();

  clearSamplers();

  // Decode this material's texture files in parallel (one material can
  // reference many) before creating the samplers serially below.
  acquireDefaults(acquired.arguments, m_samplers);
}

void MDL::acquireDefaults(const libmdl::ArgumentBlockDescriptor &arguments,
    std::vector<SamplerDesc> &samplers)
{
  auto &samplerRegistry = deviceState()->mdl->samplerRegistry;
  auto &coordinator = deviceState()->mdl->coordinator;
  samplerRegistry.stageDecodeBatch(
      coordinator, arguments.m_defaultAndBodyTextureDescriptors);
  for (auto textureDesc : arguments.m_defaultAndBodyTextureDescriptors) {
    auto sampler = samplerRegistry.acquireSampler(textureDesc);
    if (!sampler) {
      reportMessage(ANARI_SEVERITY_WARNING,
          "Failed to acquire default texture '%s' for material %s",
          textureDesc.url.c_str(),
          m_source.c_str());
    }
    auto index = textureDesc.knownIndex;
    if (samplers.size() <= index)
      samplers.resize(index + 1);
    samplers[index] = {sampler, textureDesc.url, true, true};
  }
}

void MDL::validateArgumentNames()
{
  // Parameter names belong to the compiled material, not to each target.
  if (!m_argumentBlockInstance)
    return;
  for (auto param = params_begin(); param != params_end(); ++param) {
    const auto &name = param->first;
    if (name == "source"sv || name == "sourceType"sv
        || name == "materialName"sv) {
      // Skip these control parameters, they are not part of the argument
      // block
      continue;
    }

    if (name.rfind(SCENE_DATA_PREFIX, 0) == 0)
      continue;

    if (libmdl::endsWith(name, ".colorspace"sv)) {
      // Skip colorspace parameters, they are meta parameters for textures
      continue;
    }

    if (!m_argumentBlockInstance->hasArgument(name)) {
      reportMessage(ANARI_SEVERITY_WARNING,
          "%s is not a valid parameter for an MDL material %s",
          name.c_str(),
          m_source.c_str());
    }
  }
}

void MDL::syncParameters(bool volume)
{
  auto &samplers = volume ? m_volumeSamplers : m_samplers;
  auto &instance =
      volume ? m_volumeArgumentBlockInstance : m_argumentBlockInstance;
  if (instance.has_value()) {
    auto &argumentBlockInstance = *instance;
    for (auto &&[name, type] : argumentBlockInstance.enumerateArguments()) {
      auto sourceParamAny = m_parameterMap.find(name) != m_parameterMap.end()
          ? m_parameterMap[name]
          : helium::AnariAny{};

      if (sourceParamAny.valid() == 0) {
        // Parameter not set, reset to default value.
        argumentBlockInstance.reset(name);

        // Handle the texture case where we might have resources to cleanup
        if (type == libmdl::ArgumentBlockDescriptor::ArgumentType::Texture) {
          if (auto it = find_if(begin(samplers),
                  end(samplers),
                  [name = name](
                      auto &p) { return !p.fixedIndex && p.name == name; });
              it != end(samplers)) {
            if (it->sampler) {
              if (it->isFromRegistry) {
                auto &samplerRegistry = deviceState()->mdl->samplerRegistry;
                samplerRegistry.releaseSampler(it->sampler);
              } else {
                it->sampler->refDec(helium::INTERNAL);
              }
            }
            *it = {};
          }
        }

        continue;
      }

      switch (type) {
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Bool: {
        if (sourceParamAny.type() == ANARI_BOOL) {
          argumentBlockInstance.setValue(name, sourceParamAny.get<bool>());
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Float: {
        if (sourceParamAny.type() == ANARI_FLOAT32) {
          argumentBlockInstance.setValue(name, sourceParamAny.get<float>());
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Float2: {
        if (sourceParamAny.type() == ANARI_FLOAT32_VEC2) {
          auto value = sourceParamAny.get<glm::vec2>();
          argumentBlockInstance.setValue(name, {value.x, value.y});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Float3: {
        if (sourceParamAny.type() == ANARI_FLOAT32_VEC3) {
          auto value = sourceParamAny.get<glm::vec3>();
          argumentBlockInstance.setValue(name, {value.x, value.y, value.z});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Float4: {
        if (sourceParamAny.type() == ANARI_FLOAT32_VEC4) {
          auto value = sourceParamAny.get<glm::vec4>();
          argumentBlockInstance.setValue(
              name, {value.x, value.y, value.z, value.w});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Int: {
        if (sourceParamAny.type() == ANARI_INT32) {
          argumentBlockInstance.setValue(name, sourceParamAny.get<int>());
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Int2: {
        if (sourceParamAny.type() == ANARI_INT32_VEC2) {
          auto value = sourceParamAny.get<glm::ivec2>();
          argumentBlockInstance.setValue(name, {value.x, value.y});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Int3: {
        if (sourceParamAny.type() == ANARI_INT32_VEC3) {
          auto value = sourceParamAny.get<glm::ivec3>();
          argumentBlockInstance.setValue(name, {value.x, value.y, value.z});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Int4: {
        if (sourceParamAny.type() == ANARI_INT32_VEC4) {
          auto value = sourceParamAny.get<glm::ivec4>();
          argumentBlockInstance.setValue(
              name, {value.x, value.y, value.z, value.w});
        }
        break;
      }

      case libmdl::ArgumentBlockDescriptor::ArgumentType::Color: {
        if (sourceParamAny.type() == ANARI_FLOAT32_VEC3) {
          auto value = sourceParamAny.get<glm::vec3>();
          argumentBlockInstance.setValue(name, {value.r, value.g, value.b});
        }
        break;
      }
      case libmdl::ArgumentBlockDescriptor::ArgumentType::Texture: {
        Sampler *sampler = nullptr;
        auto &samplerRegistry = deviceState()->mdl->samplerRegistry;

        bool samplerIsFromRegistry = false;

        switch (sourceParamAny.type()) {
        case ANARI_STRING: {
          auto colorspaceStr = getParamString(name + ".colorspace", "srgb");
          auto colorspace = libmdl::ColorSpace::sRGB;
          if (colorspaceStr != "raw" && colorspaceStr != "srgb") {
            reportMessage(ANARI_SEVERITY_WARNING,
                "Unknown colorspace type %s for %s. Falling back to srgb",
                colorspaceStr.c_str(),
                name.c_str());
            colorspaceStr = "srgb"s;
          }
          if (colorspaceStr == "raw"sv) {
            colorspace = libmdl::ColorSpace::Linear;
          } else if (colorspaceStr == "srgb"sv) {
            colorspace = libmdl::ColorSpace::sRGB;
          }

          sampler = samplerRegistry.acquireSampler(
              sourceParamAny.getString(), colorspace);
          samplerIsFromRegistry = true;
          break;
        }
        case ANARI_SAMPLER: {
          sampler = sourceParamAny.getObject<Sampler>();
          // We need to hold a reference to the sampler
          if (sampler)
            sampler->refInc(helium::INTERNAL);
          break;
        }
        }

        auto it = std::find_if(begin(samplers),
            end(samplers),
            [&paramName = name](const SamplerDesc &desc) {
              return !desc.fixedIndex && desc.name == paramName;
            });
        if (it != end(samplers)) {
          if (it->isFromRegistry)
            samplerRegistry.releaseSampler(it->sampler);
          else
            it->sampler->refDec(helium::INTERNAL);
          *it = {};
        }
        if (!sampler) {
          argumentBlockInstance.setValue(name, 0); // MDL invalid texture ID
          break;
        }
        if (it == end(samplers))
          it = std::find_if(begin(samplers), end(samplers), [](const auto &s) {
            return s.free();
          });
        if (it == end(samplers))
          it = samplers.emplace(it);
        *it = {sampler, name, samplerIsFromRegistry};
        argumentBlockInstance.setValue(name, int(it - samplers.begin()) + 1);
        break;
      }
      default: {
        reportMessage(ANARI_SEVERITY_WARNING,
            "Don't know how to set '%s' (unsupported type %i)",
            name.c_str(),
            type);
      }
      }
    }
  }
}

void MDL::syncImplementationIndex()
{
  auto &mdl = *deviceState()->mdl;
  m_implementationIndex = mdl.coordinator.invokeSerial([&] {
    return mdl.materialRegistry.getMaterialImplementationIndex(m_uuid);
  });
}

void MDL::syncSceneData()
{
  if (!m_sceneDataInstance) {
    m_sceneDataBuffer.reset();
    return;
  }

  std::vector<mdl::SceneDataInstance::NamedBinding> bindings;
  for (auto param = params_begin(); param != params_end(); ++param) {
    const auto &[name, value] = *param;
    if (name.rfind(SCENE_DATA_PREFIX, 0) != 0 || value.type() != ANARI_STRING)
      continue;
    bindings.push_back({name.substr(SCENE_DATA_PREFIX.size()),
        attributeFromString(value.getString())});
  }

  const bool changed = m_sceneDataInstance->update(bindings);
  const auto data = m_sceneDataInstance->data();
  if (data.empty())
    m_sceneDataBuffer.reset();
  else if (changed || m_sceneDataBuffer.bytes() == 0)
    m_sceneDataBuffer.upload(data.data(), data.size_bytes());
}

MaterialGPUData MDL::gpuData() const
{
  MaterialGPUData retval = {};

  retval.emissionIsConstant = emissionIsConstant();
  retval.emissionIsSampleable = emissionIsSampleable();
  retval.emissionAverage = emissionAverage();

  retval.callableBaseIndex = m_implementationIndex
          == mdl::MaterialRegistry::INVALID_IMPLEMENTATION_INDEX
      ? ~0u
      : mdlSurfaceCallableIndex(uint32_t(m_implementationIndex),
            SurfaceShaderEntryPoints::Initialize);

  retval.matchedMdlDiffuse =
      m_diffuseReflectionOnly && retval.callableBaseIndex != ~0u;
  retval.materialData.mdl.implementationIndex = m_implementationIndex
          == mdl::MaterialRegistry::INVALID_IMPLEMENTATION_INDEX
      ? ~0u
      : uint32_t(m_implementationIndex);
  retval.materialData.mdl.volumeArgBlock =
      m_volumeArgBlockBuffer.ptrAs<const char>();
  retval.materialData.mdl.sceneData =
      m_sceneDataBuffer.ptrAs<const MDLSceneDataBinding>();
  retval.materialData.mdl.numSceneData = m_sceneDataInstance
      ? static_cast<uint32_t>(m_sceneDataInstance->data().size())
      : 0;
  if (m_argumentBlockInstance.has_value()) {
    retval.materialData.mdl.numSamplers =
        std::min(std::size(retval.materialData.mdl.samplers), size(m_samplers));

    std::fill(std::begin(retval.materialData.mdl.samplers),
        std::end(retval.materialData.mdl.samplers),
        DeviceObjectIndex(~0));
    std::transform(cbegin(m_samplers),
        cbegin(m_samplers) + retval.materialData.mdl.numSamplers,
        std::begin(retval.materialData.mdl.samplers),
        [](const auto &v) {
          return v.sampler ? v.sampler->index() : DeviceObjectIndex(~0);
        });

    retval.materialData.mdl.argBlock = m_argBlockBuffer.bytes()
        ? m_argBlockBuffer.ptrAs<const char>()
        : nullptr;
  }

  auto &md = retval.materialData.mdl;
  md.numVolumeSamplers =
      size(m_volumeTextureSlots) <= std::size(md.volumeSamplers)
      ? size(m_volumeTextureSlots)
      : 0;
  std::fill(std::begin(md.volumeSamplers),
      std::end(md.volumeSamplers),
      DeviceObjectIndex(~0));
  std::transform(cbegin(m_volumeTextureSlots),
      cbegin(m_volumeTextureSlots) + md.numVolumeSamplers,
      std::begin(md.volumeSamplers),
      [&](uint32_t id) {
        auto *sampler = id ? m_volumeSamplers[id - 1].sampler : nullptr;
        return sampler ? sampler->index() : DeviceObjectIndex(~0);
      });
  return retval;
}

} // namespace visrtx
