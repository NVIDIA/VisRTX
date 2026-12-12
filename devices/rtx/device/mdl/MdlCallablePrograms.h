// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "gpu/sbt.h"

#include <optix_types.h>

#include <cstddef>
#include <iterator>
#include <vector>

namespace visrtx {

namespace detail {
// groups is the dense OptiX input, starting with the fixed built-in groups.
// records maps each MDL SBT slot (surfaces, then volumes) to a linked group.
// A hole borrows a valid header from the fixed section, not an owning handle.
// The registry never dispatches a released slot or an unactivated volume.
template <std::size_t N>
inline void appendMdlCallables(std::vector<OptixProgramGroupDesc> &groups,
    std::vector<std::size_t> &records,
    OptixModule module,
    const char *const (&names)[N])
{
  if (!module) {
    constexpr auto placeholder = std::size_t(SbtCallableEntryPoints::Matte)
        + std::size_t(SurfaceShaderEntryPoints::Initialize);
    records.insert(records.end(), N, placeholder);
    return;
  }
  OptixProgramGroupDesc desc{};
  desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
  desc.callables.moduleDC = module;
  for (const auto *name : names) {
    desc.callables.entryFunctionNameDC = name;
    records.push_back(groups.size());
    groups.push_back(desc);
  }
}
} // namespace detail

inline void appendMdlSurfaceCallables(
    std::vector<OptixProgramGroupDesc> &groups,
    std::vector<std::size_t> &records,
    OptixModule module)
{
  static constexpr const char *names[]{"__direct_callable__init",
      "__direct_callable__nextRay",
      "__direct_callable__evaluateTint",
      "__direct_callable__evaluateOpacity",
      "__direct_callable__evaluateEmission",
      "__direct_callable__evaluateTransmission",
      "__direct_callable__evaluateNormal",
      "__direct_callable__evalBsdf",
      "__direct_callable__evaluatePdf"};
  static_assert(
      std::size(names) == std::size_t(SurfaceShaderEntryPoints::Count));
  detail::appendMdlCallables(groups, records, module, names);
}

inline void appendMdlVolumeCallables(std::vector<OptixProgramGroupDesc> &groups,
    std::vector<std::size_t> &records,
    OptixModule module)
{
  static constexpr const char *names[]{
      "__direct_callable__volumeSampleDistance",
      "__direct_callable__volumeRatioTrackTransmittance",
      "__direct_callable__volumeRayMarch",
      "__direct_callable__volumePointEmission"};
  static_assert(
      std::size(names) == std::size_t(VolumeShaderEntryPoints::Count));
  detail::appendMdlCallables(groups, records, module, names);
}

} // namespace visrtx
