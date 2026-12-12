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

#pragma once

#include <helium/utility/AnariAny.h>
#include "Material.h"
#include "gpu/gpu_objects.h"
#include "mdl/MaterialRegistry.h"
#include "mdl/SceneDataInstance.h"
#include "optix_visrtx.h"

#include "libmdl/ArgumentBlockInstance.h"
#include "libmdl/EmissionDescriptor.h"
#include "sampler/Sampler.h"

#include <future>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>

namespace visrtx {

struct MDL : public Material
{
  MDL(DeviceGlobalState *d);
  ~MDL() override;

  void commitParameters() override;
  void finalize() override;

  void prepareVolume();
  bool volumeMayEmit() const;
  const char *volumeError() const;
  uint32_t volumeFieldId(std::string_view name) const;

  // A raw `mdl` material publishes an emission descriptor folded from its IR
  // against its live arguments (ADR 0007). The renderer policy registers the
  // surface slot as a Geometry Light iff it is non-null and faithfully
  // NEE-evaluable (diffuse, radiant-exitance, non-negative, no geometric-state
  // dependence). emissionAverage returns the non-negative meanPositive
  // magnitude that weights the Light Pick. emissionIsConstant stays false: the
  // EDF path is always taken and the average only weights the pick.
  bool emissionIsSampleable() const override;
  vec3 emissionAverage() const override;

  // Handle source changes
  void syncSource();
  // Update actual implementation index to use for the material.
  void syncImplementationIndex();
  // Handle argument block update
  void syncParameters(bool volume = false);

  // Kick off the compile for this material during commitParameters so a whole
  // flush of materials compiles in parallel; syncSource() collects the future
  // in finalize when its key matches (ADR 0009).
  void beginAsyncAcquire();

 protected:
  // Source handoff for subclasses that GENERATE their MDL source during
  // commitParameters (MaterialX). This is the ONLY channel for the generated
  // code — subclasses must NOT write it into source/sourceType/materialName:
  // under helium snapshot-commit staged writes are invisible to the getters
  // syncSource uses until the NEXT flush (the raw document path would compile
  // as MDL code), and overwriting `source` destroys the app's document for
  // later retranscodes. The app's params stay authoritative; subclasses
  // re-populate this override every commit and syncSource prefers it when
  // set. materialName nullopt = no selection (mirrors an absent
  // "materialName" param).
  struct SourceHandoff
  {
    std::string sourceType;
    std::string source;
    std::optional<std::string> materialName;
  };
  std::optional<SourceHandoff> m_sourceHandoff;

  // Argument values a subclass derives from its app params, applied over the
  // app's params when building the argument block. Like m_sourceHandoff, this
  // leaves the app's params untouched; subclasses re-populate it every commit.
  std::map<std::string, helium::AnariAny> m_parameterOverrides;

 private:
  MaterialGPUData gpuData() const override;
  std::map<std::string, helium::AnariAny> m_parameterMap;

  void clearSamplers();
  void discardPendingAcquire();
  void validateArgumentNames();

  std::optional<mdl::SceneDataInstance> m_sceneDataInstance;
  DeviceBuffer m_sceneDataBuffer;
  void syncSceneData();
  DeviceBuffer m_argBlockBuffer;
  DeviceBuffer m_volumeArgBlockBuffer;
  std::optional<libmdl::ArgumentBlockInstance> m_volumeArgumentBlockInstance;
  bool m_diffuseReflectionOnly{false};
  mdl::MaterialRegistry::VolumeEmissionInfo m_volumeEmission;
  std::string m_volumeError;
  libmdl::SceneDataDescriptor m_volumeSceneData;

  std::string m_source;
  std::string m_sourceType;
  std::optional<std::string> m_materialName;
  struct SamplerDesc
  {
    Sampler *sampler = nullptr;
    std::string name;
    bool isFromRegistry = false;
    bool fixedIndex =
        false; // target/default ID, including an unresolved texture
    bool free() const
    {
      return !fixedIndex && !sampler;
    }
  };
  void acquireDefaults(
      const libmdl::ArgumentBlockDescriptor &, std::vector<SamplerDesc> &);
  void syncVolumeParameters();
  // Successful registry key, including a fallback, until release.
  std::string m_acquiredSourceKey;
  bool m_volumePending{false};
  std::vector<SamplerDesc> m_samplers;
  std::vector<SamplerDesc> m_volumeSamplers;
  std::vector<size_t> m_volumeTextureOffsets;
  std::vector<uint32_t> m_volumeBodyTextureIds;
  // One-based indices into m_volumeSamplers for the current GPU binding.
  std::vector<uint32_t> m_volumeTextureSlots;

  libmdl::Uuid m_uuid{};
  mdl::MaterialRegistry::ImplementationIndex m_implementationIndex{
      mdl::MaterialRegistry::INVALID_IMPLEMENTATION_INDEX};
  std::optional<libmdl::ArgumentBlockInstance> m_argumentBlockInstance;

  // Prefetched compile started in commitParameters. Consumed by syncSource when
  // m_pendingAcquireKey matches the source it resolves; a leftover future is
  // released so a prefetch that finalize ends up not using never leaks a slot.
  std::future<mdl::MaterialRegistry::AcquiredMaterial> m_pendingAcquire;
  std::string m_pendingAcquireKey;
  // Folded at finalize from the registry's compile-time IR (keyed by m_uuid)
  // against this instance's live arguments and samplers.
  libmdl::EmissionDescriptor m_emissionDescriptor;
};

} // namespace visrtx
