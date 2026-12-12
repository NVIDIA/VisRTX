// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "gpu/sbt.h"
#include "mdl/MdlCallablePrograms.h"
using namespace visrtx;
void require(bool ok, const char *why = "MDL callable section layout")
{
  if (!ok)
    throw std::runtime_error(why);
}
// Check the actual inputs to program-group creation and SBT packing, not just
// the index arithmetic. Some drivers accept descriptors with kind zero.
void checkSparsePrograms()
{
  const auto fixed = size_t(SbtCallableEntryPoints::Last);
  // Opaque identities: the descriptor builder never dereferences the handles.
  int builtin, first, second, volume;
  const auto matte = reinterpret_cast<OptixModule>(&builtin);
  const auto s1 = reinterpret_cast<OptixModule>(&first);
  const auto s2 = reinterpret_cast<OptixModule>(&second);
  const auto v = reinterpret_cast<OptixModule>(&volume);
  OptixProgramGroupDesc placeholder{};
  placeholder.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
  placeholder.callables.moduleDC = matte;
  placeholder.callables.entryFunctionNameDC = "__direct_callable__init";
  std::vector<OptixProgramGroupDesc> groups(fixed, placeholder);
  std::vector<size_t> records;
  // Released slot 0, live surfaces 1 and 2, volume activated only for 2.
  for (auto module : {OptixModule{}, s1, s2})
    appendMdlSurfaceCallables(groups, records, module);
  for (auto module : {OptixModule{}, OptixModule{}, v})
    appendMdlVolumeCallables(groups, records, module);

  for (const auto &g : groups)
    require(g.kind == OPTIX_PROGRAM_GROUP_KIND_CALLABLES && g.callables.moduleDC
            && g.callables.entryFunctionNameDC,
        "invalid callable descriptor in OptiX submission");
  require(records.size() == 3 * 9 + 3 * 4);
  auto checkBlock = [&](size_t begin, size_t end, OptixModule expected) {
    for (size_t i = begin; i < end; ++i)
      require(groups.at(records[i]).callables.moduleDC == expected,
          "wrong SBT header in sparse callable block");
  };
  checkBlock(0, 9, matte); // released surface
  checkBlock(9, 18, s1);
  checkBlock(18, 27, s2);
  checkBlock(27, 35, matte); // released and inactive volumes
  checkBlock(35, 39, v); // activated volume
  using Entry = SurfaceShaderEntryPoints;
  auto checkEntry = [&](Entry entry, const char *name) {
    const auto group = records.at(18 + size_t(entry));
    require(!std::strcmp(groups.at(group).callables.entryFunctionNameDC, name),
        "wrong callable at surface entry point");
  };
  checkEntry(Entry::Initialize, "__direct_callable__init");
  checkEntry(Entry::EvaluateNextRay, "__direct_callable__nextRay");
  checkEntry(Entry::EvaluateTint, "__direct_callable__evaluateTint");
  checkEntry(Entry::EvaluateOpacity, "__direct_callable__evaluateOpacity");
  checkEntry(Entry::EvaluateEmission, "__direct_callable__evaluateEmission");
  checkEntry(
      Entry::EvaluateTransmission, "__direct_callable__evaluateTransmission");
  checkEntry(Entry::EvaluateNormal, "__direct_callable__evaluateNormal");
  checkEntry(Entry::EvalBsdf, "__direct_callable__evalBsdf");
  checkEntry(Entry::EvaluatePdf, "__direct_callable__evaluatePdf");
  require(!std::strcmp(groups.at(records[37]).callables.entryFunctionNameDC,
      "__direct_callable__volumeRayMarch"));
  require(!std::strcmp(groups.at(records[38]).callables.entryFunctionNameDC,
      "__direct_callable__volumePointEmission"));
}
int main()
{
  try {
    checkSparsePrograms();
    const uint32_t fixed = uint32_t(SbtCallableEntryPoints::Last);
    const uint32_t surface = uint32_t(SurfaceShaderEntryPoints::Count);
    const uint32_t volume = uint32_t(VolumeShaderEntryPoints::Count);
    for (uint32_t n : {0u, 1u, 3u}) {
      const auto base = mdlVolumeCallableBase(n);
      require(base == fixed + n * surface);
      for (uint32_t slot = 0; slot < n; ++slot) {
        const auto s =
            mdlSurfaceCallableIndex(slot, SurfaceShaderEntryPoints::Initialize);
        const auto v = mdlVolumeCallableIndex(
            base, slot, VolumeShaderEntryPoints::SampleDistance);
        require(s == fixed + slot * surface && s + surface <= base);
        require(v == base + slot * volume);
        require(mdlVolumeCallableIndex(
                    base, slot, VolumeShaderEntryPoints::PointEmission)
            == v + volume - 1);
      }
      require(mdlVolumeCallableBase(n + 1) == base + surface);
    }
    require(mdlSurfaceCallableIndex(~0u, SurfaceShaderEntryPoints::Initialize)
        == ~0u);
    require(
        mdlVolumeCallableIndex(~0u, 0, VolumeShaderEntryPoints::SampleDistance)
        == ~0u);
    require(mdlVolumeCallableIndex(
                fixed, ~0u, VolumeShaderEntryPoints::SampleDistance)
        == ~0u);
    puts("independent MDL surface/volume SBT sections: pass");
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
