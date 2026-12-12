// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "gpu/sbt.h"

#include <optix_types.h>

#include <cstddef>
#include <iterator>
#include <vector>

namespace visrtx {

// OptiX gets dense program groups; the SBT retains every registry slot.
// A released slot borrows a valid fixed header without owning another group.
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
  if (!module) {
    constexpr auto placeholder = std::size_t(SbtCallableEntryPoints::Matte)
        + std::size_t(SurfaceShaderEntryPoints::Initialize);
    records.insert(records.end(), std::size(names), placeholder);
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

} // namespace visrtx
