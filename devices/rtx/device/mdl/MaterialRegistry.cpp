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

#include "MaterialRegistry.h"

#include "ptx.h"

#include "libmdl/ArgumentBlockDescriptor.h"
#include "libmdl/ArgumentBlockInstance.h"
#include "libmdl/TimeStamp.h"
#include "libmdl/ptx.h"
#include "libmdl/source_name_utils.h"
#include "material/PhysicallyBasedMDL.h"

#include <mi/base/enums.h>
#include <mi/base/handle.h>
#include <mi/base/ilogger.h>
#include <mi/base/types.h>
#include <mi/neuraylib/icompiled_material.h>
#include <mi/neuraylib/iexpression.h>
#include <mi/neuraylib/ifunction_definition.h>
#include <mi/neuraylib/iimage.h>
#include <mi/neuraylib/imdl_backend.h>
#include <mi/neuraylib/imdl_configuration.h>
#include <mi/neuraylib/itexture.h>
#include <mi/neuraylib/ivalue.h>
#include <mi/neuraylib/version.h>

#if MI_NEURAYLIB_API_VERSION >= 60
#include <mi/neuraylib/icolor_space.h>
#endif

#include <fstream>
#include <glm/fwd.hpp>

#include <nonstd/scope.hpp>

#include <fmt/base.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace std::string_literals;

extern "C" const char VISRTX_DEFAULT_MDL[];
extern "C" const std::size_t VISRTX_DEFAULT_MDL_size;
extern "C" const char VISRTX_PHYSICALLY_BASED_MDL[];
extern "C" const std::size_t VISRTX_PHYSICALLY_BASED_MDL_size;

namespace visrtx::mdl {

MaterialRegistry::MaterialRegistry(libmdl::Core *core)
    : m_core(core),
      m_scope(m_core->createScope("VisRTXMaterialResgistryScope"s
          + std::to_string(std::uintptr_t(this))))
{
  // Build the string_view from the embedded array and its exact size: the
  // embedded resource is not a C string, so a strlen-based view would overrun.
  m_core->addBuiltinModule("::visrtx::default",
      std::string_view(VISRTX_DEFAULT_MDL, VISRTX_DEFAULT_MDL_size));
  m_core->addBuiltinModule("::visrtx::physically_based",
      std::string_view(
          VISRTX_PHYSICALLY_BASED_MDL, VISRTX_PHYSICALLY_BASED_MDL_size));
}

MaterialRegistry::~MaterialRegistry()
{
  m_core->removeScope(m_scope.get());
}

std::optional<MaterialRegistry::AcquiredMaterial>
MaterialRegistry::reuseCompiledMaterial(const std::string &fullMaterialName)
{
  auto it = m_sources.find(fullMaterialName);
  if (it == m_sources.end())
    return std::nullopt;

  m_core->logMessage(mi::base::MESSAGE_SEVERITY_DEBUG,
      "Reusing compiled material {}",
      fullMaterialName);
  ++it->second.users;
  return it->second.material;
}

std::uint32_t MaterialRegistry::maxConcurrentCompiles() const
{
  return m_maxConcurrentCompiles.load(std::memory_order_relaxed);
}

MaterialRegistry::PtxSnapshot MaterialRegistry::ptxSnapshot() const
{
  PtxSnapshot snapshot;
  snapshot.timestamp = m_lastUpdateTS;
  snapshot.blobs.reserve(m_targetCodes.size());
  snapshot.volumeBlobs.reserve(m_targetCodes.size());
  for (const auto &target : m_targetCodes) {
    snapshot.blobs.push_back(target.ptxBlob);
    snapshot.volumeBlobs.push_back(target.volumePtxBlob);
  }
  return snapshot;
}

std::optional<std::string> MaterialRegistry::preloadModule(
    const std::string &moduleOrSource, bool fromCode)
{
  using mi::base::make_handle;

  auto transaction = make_handle(m_core->createTransaction(m_scope.get()));
  auto abortTransaction = nonstd::make_scope_exit([&] {
    if (transaction->is_open())
      transaction->abort();
  });

  std::string moduleDbName;
  {
    auto module = fromCode
        ? make_handle(m_core->loadModuleFromString(
              libmdl::makeInlineModuleName(moduleOrSource),
              moduleOrSource,
              transaction.get()))
        : make_handle(m_core->loadModule(moduleOrSource, transaction.get()));
    if (!module.is_valid_interface()) {
      m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
          "Cannot load module {}",
          moduleOrSource);
      return std::nullopt;
    }
    const char *name = transaction->name_of(module.get());
    if (!name) {
      m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
          "Cannot find database name for module {}",
          moduleOrSource);
      return std::nullopt;
    }
    moduleDbName = name;
  } // Release the module handle before committing its transaction.
  if (transaction->commit() != 0) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot commit module {}",
        moduleOrSource);
    return std::nullopt;
  }
  return moduleDbName;
}

// Resource indices belong to Target Code, not the Compiled Material.
static std::vector<libmdl::TextureDescriptor> textureDescriptors(
    libmdl::Core *m_core,
    TaskExecutor &coordinator,
    const mi::neuraylib::IModule *module,
    const std::string &fullMaterialName,
    const mi::neuraylib::ITarget_code *targetCode)
{
  const std::string moduleName = module->get_mdl_name();
  std::vector<libmdl::TextureDescriptor> textureDescs;
  for (auto i = 1ul; i < targetCode->get_texture_count(); ++i) {
    libmdl::TextureDescriptor textureDesc{i - 1, targetCode->get_texture(i)};

    switch (targetCode->get_texture_shape(i)) {
    case mi::neuraylib::ITarget_code::Texture_shape_2d: {
      textureDesc.shape = libmdl::Shape::TwoD;
      break;
    }
    case mi::neuraylib::ITarget_code::Texture_shape_3d: {
      textureDesc.shape = libmdl::Shape::ThreeD;
      break;
    }
    case mi::neuraylib::ITarget_code::Texture_shape_cube: {
      textureDesc.shape = libmdl::Shape::Cube;
      break;
    }
    case mi::neuraylib::ITarget_code::Texture_shape_bsdf_data: {
      textureDesc.shape = libmdl::Shape::BsdfData;
      break;
    }
    case mi::neuraylib::ITarget_code::Texture_shape_ptex: {
      m_core->logMessage(mi::base::MESSAGE_SEVERITY_WARNING,
          "Ptex textures are not supported by VisRTX");
      textureDesc.shape = libmdl::Shape::Unknown;
      break;
    }
    case mi::neuraylib::ITarget_code::Texture_shape_invalid:
    default: {
      textureDesc.shape = libmdl::Shape::Unknown;
      break;
    }
    }

    if (targetCode->get_texture_shape(i)
        == mi::neuraylib::ITarget_code::Texture_shape_bsdf_data) {
      mi::Size x, y, z;
      const char *pixelFormat = "Float32";
#if MI_NEURAYLIB_API_VERSION >= 56
      textureDesc.bsdf.data =
          targetCode->get_texture_df_data(i, x, y, z, pixelFormat);
#else
      textureDesc.bsdf.data = targetCode->get_texture_df_data(i, x, y, z);
#endif
      textureDesc.bsdf.dims[0] = x;
      textureDesc.bsdf.dims[1] = y;
      textureDesc.bsdf.dims[2] = z;
      textureDesc.bsdf.pixelFormat = pixelFormat;
      textureDesc.url =
          fmt::format("bsdf_data_{}", fmt::ptr(textureDesc.bsdf.data));
    } else {
      // Relative resource paths (e.g. "Textures/foo.png") resolve against the
      // owner module's directory. Pass the compiled module's on-disk path so
      // resolution doesn't depend on the owner module name being reachable
      // through the MDL search paths.
      auto moduleOwner = std::string(targetCode->get_texture_owner_module(i));
      auto ownerName =
          moduleOwner.empty() ? std::string(moduleName) : moduleOwner;
      const char *moduleFile = module->get_filename();
      auto url = std::string(targetCode->get_texture_url(i));
      // The entity resolver is shared, so serialize resolution on the
      // coordinator while the worker waits.
      auto resolve = [&] {
        return m_core->resolveResource(
            url.c_str(), ownerName, moduleFile ? moduleFile : "");
      };
      url = coordinator.invokeSerial(resolve);
      if (url.empty()) {
        m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
            "Failed to resolve texture resource {} for material {}",
            targetCode->get_texture_url(i),
            fullMaterialName);
        textureDesc.url = {};
      } else
        textureDesc.url = url;
    }

#if MI_NEURAYLIB_API_VERSION >= 60
    mi::base::Handle<const mi::neuraylib::IColor_space> colorSpace(
        targetCode->get_texture_color_space(i));
    // Match the SDK's legacy gamma projection: 2.2 gamma or a biased
    // transfer curve maps to sRGB; everything else maps to linear here.
    const bool isSrgb = colorSpace
        && (colorSpace->get_gamma() == 2.2f
            || colorSpace->get_linear_bias() != 0.f);
    textureDesc.colorSpace =
        isSrgb ? libmdl::ColorSpace::sRGB : libmdl::ColorSpace::Linear;
#else
    switch (targetCode->get_texture_gamma(i)) {
    case mi::neuraylib::ITarget_code::GM_GAMMA_DEFAULT:
    case mi::neuraylib::ITarget_code::GM_GAMMA_LINEAR:
    case mi::neuraylib::ITarget_code::GM_GAMMA_UNKNOWN: {
      textureDesc.colorSpace = libmdl::ColorSpace::Linear;
      break;
    }
    case mi::neuraylib::ITarget_code::GM_GAMMA_SRGB: {
      textureDesc.colorSpace = libmdl::ColorSpace::sRGB;
      break;
    }
#if MI_NEURAYLIB_API_VERSION < 57
    case mi::neuraylib::ITarget_code::GM_FORCE_32_BIT: {
      assert(false);
      break;
    }
#endif
    }
#endif

    textureDescs.push_back(textureDesc);
  }
  return textureDescs;
}

// Rebind class defaults to the shared volume implementation's resource IDs.
// Only body resource indices are fixed. A known ID for a captured default
// in the first source's target is not reserved in this source's binding.
class VolumeResourceMap final : public mi::base::Interface_implement<
                                    mi::neuraylib::ITarget_resource_callback>
{
 public:
  VolumeResourceMap(mi::neuraylib::ITransaction *tx,
      const libmdl::ArgumentBlockDescriptor &surface,
      libmdl::ArgumentBlockDescriptor &volume,
      libmdl::SceneDataDescriptor &strings)
      : tx(tx), surface(surface), volume(volume), strings(strings)
  {
    for (const auto &body : volume.m_defaultAndBodyTextureDescriptors)
      occupied.insert(body.knownIndex + 1);
  }
  mi::Uint32 get_resource_index(
      const mi::neuraylib::IValue_resource *value) override
  {
    const auto known = volume.m_targetCode->get_known_resource_index(tx, value);
    if (value->get_kind() != mi::neuraylib::IValue::VK_TEXTURE
        || (known && volume.m_targetCode->get_texture_is_body_resource(known)))
      return known;
    auto src = surface.m_targetCode->get_known_resource_index(tx, value);
    if (!src || src > surface.m_defaultAndBodyTextureDescriptors.size())
      return 0;
    if (auto it = remapped.find(src); it != remapped.end())
      return it->second;
    while (occupied.count(next))
      ++next;
    const auto id = next++;
    remapped.emplace(src, id);
    auto desc = surface.m_defaultAndBodyTextureDescriptors[src - 1];
    desc.knownIndex = id - 1;
    volume.m_defaultAndBodyTextureDescriptors.push_back(std::move(desc));
    return id;
  }
  mi::Uint32 get_string_index(
      const mi::neuraylib::IValue_string *value) override
  {
    const char *str = value->get_value();
    if (auto id = strings.find(str))
      return *id;
    if (strings.m_namesById.empty())
      strings.m_namesById.emplace_back();
    strings.m_namesById.emplace_back(str);
    return strings.m_namesById.size() - 1;
  }

 private:
  mi::neuraylib::ITransaction *tx;
  const libmdl::ArgumentBlockDescriptor &surface;
  libmdl::ArgumentBlockDescriptor &volume;
  libmdl::SceneDataDescriptor &strings;
  std::unordered_set<mi::Uint32> occupied;
  mi::Uint32 next{1};
  std::unordered_map<mi::Uint32, mi::Uint32> remapped;
};

namespace {
using namespace mi::neuraylib;
using mi::base::make_handle;
using Expression = mi::base::Handle<const IExpression>;
Expression resolved(const ICompiled_material *m, Expression e)
{
  while (e && e->get_kind() == IExpression::EK_TEMPORARY) {
    auto tmp = make_handle(e->get_interface<IExpression_temporary>());
    e = make_handle(m->get_temporary(tmp->get_index()));
  }
  return e;
}
IFunction_definition::Semantics callSemantic(
    ITransaction *tx, const Expression &e)
{
  if (!e || e->get_kind() != IExpression::EK_DIRECT_CALL)
    return IFunction_definition::DS_UNKNOWN;
  auto call = make_handle(e->get_interface<IExpression_direct_call>());
  auto def =
      make_handle(tx->access<IFunction_definition>(call->get_definition()));
  return def ? def->get_semantic() : IFunction_definition::DS_UNKNOWN;
}
IFunction_definition::Semantics rootSemantic(
    const ICompiled_material *m, ITransaction *tx, const char *path)
{
  return callSemantic(
      tx, resolved(m, make_handle(m->lookup_sub_expression(path))));
}
// A proof about the *whole* expression, never a point probe or an argument
// found somewhere inside a mix. All other graphs retain positive support.
MaterialRegistry::VolumeEmissionInfo inspectVolumeSource(
    const ICompiled_material *m, ITransaction *tx, std::string &error)
{
  MaterialRegistry::VolumeEmissionInfo result;
  auto e = resolved(
      m, make_handle(m->lookup_sub_expression("volume.emission_intensity")));
  if (!e)
    return result;
  if (auto c = make_handle(e->get_interface<IExpression_constant>())) {
    auto value = make_handle(c->get_value());
    if (auto color = make_handle(value->get_interface<IValue_color>())) {
      result.constantZero = true;
      for (mi::Size i = 0; i < 3; ++i) {
        const float v = make_handle(color->get_value(i))->get_value();
        result.constantZero &= v == 0.f;
        if (!std::isfinite(v) || v < 0.f)
          error = "negative or nonfinite volume emission";
      }
    }
    return result;
  }
  auto argIndex = [&](Expression expr) {
    expr = resolved(m, std::move(expr));
    if (expr && expr->get_kind() == IExpression::EK_PARAMETER)
      return make_handle(expr->get_interface<IExpression_parameter>())
          ->get_index();
    return mi::Size(-1);
  };
  auto index = argIndex(e);
  const auto semantic = callSemantic(tx, e);
  if (semantic == IFunction_definition::DS_CONV_CONSTRUCTOR
      || semantic == IFunction_definition::DS_ELEM_CONSTRUCTOR) {
    auto call = make_handle(e->get_interface<IExpression_direct_call>());
    auto args = make_handle(call->get_arguments());
    if (args->get_size() == 1 || args->get_size() == 3) {
      index = argIndex(make_handle(args->get_expression(mi::Size(0))));
      for (mi::Size i = 1; i < args->get_size(); ++i)
        if (argIndex(make_handle(args->get_expression(i))) != index)
          return result;
    }
  }
  if (index < m->get_parameter_count())
    result.argument = m->get_parameter_name(index);
  return result;
}
} // namespace

MaterialRegistry::VolumeProduct MaterialRegistry::compileVolume(
    const AcquiredMaterial &source,
    const VolumeTemplate *cached,
    TaskExecutor &coordinator)
{
  using mi::base::make_handle;
  const auto &moduleDbName = source.moduleDbName;
  const auto &materialName = source.materialName;
  auto transaction = make_handle(m_core->createTransaction(m_scope.get()));
  bool doCommit = false;
  auto finalizeTransaction = nonstd::make_scope_exit([&] {
    if (doCommit)
      transaction->commit();
    else
      transaction->abort();
  });

  // Access only: even an idempotent load can enter the shared entity resolver.
  // The coordinator already selected and committed the exact module to use.
  auto module = make_handle(
      transaction->access<mi::neuraylib::IModule>(moduleDbName.c_str()));
  if (!module.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot access preloaded module {}",
        moduleDbName);
    return {{}, {}, "failed to reopen MDL volume source"};
  }
  const std::string moduleName = module->get_mdl_name();
  const auto fullMaterialName = fmt::format("{}::{}", moduleName, materialName);

  auto functionDef = make_handle(m_core->getFunctionDefinition(
      module.get(), materialName, transaction.get()));
  if (!functionDef.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot find function {} definition in module {}",
        materialName,
        moduleName);
    return {{}, {}, "failed to reopen MDL volume source"};
  }

  auto compiledMaterial =
      make_handle(m_core->getCompiledMaterial(functionDef.get()));
  if (!compiledMaterial.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Failed compiling material {} for module {}",
        materialName,
        moduleName);
    return {{}, {}, "failed to reopen MDL volume source"};
  }

  // A separate Target Code owns the volume init, Argument Block and indices.
  // Unsupported volume dependencies must not reject surface-only materials.
  std::string volumeError;
  auto emission = inspectVolumeSource(
      compiledMaterial.get(), transaction.get(), volumeError);
  if (!volumeError.empty())
    return {{}, {}, std::move(volumeError)};
  if (cached) {
    libmdl::ArgumentBlockDescriptor arguments(m_core,
        compiledMaterial.get(),
        cached->target.get(),
        cached->bodyTextures);
    libmdl::SceneDataDescriptor strings(*cached->target);
    if (arguments.m_argumentBlock) {
      VolumeResourceMap resources(
          transaction.get(), source.arguments, arguments, strings);
      arguments.m_argumentBlock =
          make_handle(cached->target->create_argument_block(
              0, compiledMaterial.get(), &resources));
      if (!arguments.m_argumentBlock)
        return {{}, {}, "cannot bind MDL volume class defaults"};
    }
    doCommit = true;
    return {
        {}, std::move(arguments), {}, std::move(strings), std::move(emission)};
  }

  std::vector<char> volumePtx;
  std::optional<libmdl::ArgumentBlockDescriptor> volumeArguments;
  {
    // Only an elemental VDF owns the bias; never lift a child out of a mix.
    auto phase =
        rootSemantic(
            compiledMaterial.get(), transaction.get(), "volume.scattering")
            == mi::neuraylib::IFunction_definition::
                DS_INTRINSIC_DF_ANISOTROPIC_VDF
        ? libmdl::VolumePhase::DirectionalBias
        : libmdl::VolumePhase::Isotropic;
    using TC = mi::neuraylib::ITarget_code;
    constexpr mi::Uint32 supported = TC::SU_POSITION | TC::SU_NORMAL
        | TC::SU_GEOMETRY_NORMAL | TC::SU_ANIMATION_TIME | TC::SU_TRANSFORMS
        | TC::SU_OBJECT_ID;
    // Core updates phase if the SDK cannot generate the optional target.
    // Even a retried target must pass the same layout and state checks below.
    auto compile = [&] {
      return make_handle(m_core->getVolumePtxTargetCode(
          compiledMaterial.get(), transaction.get(), phase));
    };
    auto volumeCode = compile();
    // A recognized VDF can still use surface-only state for its bias. Drop
    // just that expression and its init/resources; the base bundle below
    // must independently pass the usual coefficient and source validation.
    constexpr mi::Size biasIndex =
        4; // optional last expression after init + 3 colors
    if (phase == libmdl::VolumePhase::DirectionalBias && volumeCode
        && volumeCode->get_callable_function_count() == biasIndex + 1
        && (volumeCode->get_callable_function_render_state_usage(biasIndex)
            & ~supported)) {
      phase = libmdl::VolumePhase::Isotropic;
      volumeCode = compile();
    }
    if (!volumeCode) {
      volumeError = "failed compiling volume-only coefficient bundle";
    } else {
      // Check indices before masks: an invalid index otherwise looks unused.
      const bool directional = phase == libmdl::VolumePhase::DirectionalBias;
      if (volumeCode->get_callable_function_count()
          != biasIndex + (directional ? 1 : 0))
        volumeError = "invalid volume callable indices";
      for (mi::Size i = 0; i < volumeCode->get_callable_function_count(); ++i)
        if (volumeCode->get_callable_function_render_state_usage(i)
            & ~supported)
          volumeError = "unsupported MDL volume state dependency";
      if (volumeError.empty()) {
        volumeArguments.emplace(m_core,
            compiledMaterial.get(),
            volumeCode.get(),
            textureDescriptors(m_core,
                coordinator,
                module.get(),
                fullMaterialName,
                volumeCode.get()));
        const auto &shader =
            directional ? ptx::MDLVolumeDirectional : ptx::MDLVolume;
        volumePtx = libmdl::stitchPTXs(std::vector{
            nonstd::span{reinterpret_cast<const char *>(ptx::MDLTexture.ptr),
                ptx::MDLTexture.size},
            nonstd::span{volumeCode->get_code(), volumeCode->get_code_size()},
            nonstd::span{
                reinterpret_cast<const char *>(shader.ptr), shader.size}});
      }
    }
  }

  doCommit = true;
  auto strings = volumeArguments
      ? libmdl::SceneDataDescriptor(*volumeArguments->m_targetCode)
      : libmdl::SceneDataDescriptor{};
  return {std::move(volumePtx),
      std::move(volumeArguments),
      std::move(volumeError),
      std::move(strings),
      std::move(emission)};
}

std::optional<MaterialRegistry::CompileProduct>
MaterialRegistry::compileMaterial(const std::string &moduleDbName,
    const std::string &materialName,
    TaskExecutor &coordinator)
{
  using mi::base::make_handle;

  const auto active =
      m_activeCompiles.fetch_add(1, std::memory_order_relaxed) + 1;
  auto finishCompile = nonstd::make_scope_exit(
      [&] { m_activeCompiles.fetch_sub(1, std::memory_order_relaxed); });
  auto peak = m_maxConcurrentCompiles.load(std::memory_order_relaxed);
  while (peak < active
      && !m_maxConcurrentCompiles.compare_exchange_weak(
          peak, active, std::memory_order_relaxed)) {
  }

  auto transaction = make_handle(m_core->createTransaction(m_scope.get()));
  bool doCommit = false;
  auto finalizeTransaction = nonstd::make_scope_exit([&] {
    if (doCommit)
      transaction->commit();
    else
      transaction->abort();
  });

  // Access only: even an idempotent load can enter the shared entity resolver.
  // The coordinator already selected and committed the exact module to use.
  auto module = make_handle(
      transaction->access<mi::neuraylib::IModule>(moduleDbName.c_str()));
  if (!module.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot access preloaded module {}",
        moduleDbName);
    return std::nullopt;
  }
  const std::string moduleName = module->get_mdl_name();
  const auto fullMaterialName = fmt::format("{}::{}", moduleName, materialName);

  auto functionDef = make_handle(m_core->getFunctionDefinition(
      module.get(), materialName, transaction.get()));
  if (!functionDef.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot find function {} definition in module {}",
        materialName,
        moduleName);
    return std::nullopt;
  }

  auto compiledMaterial =
      make_handle(m_core->getCompiledMaterial(functionDef.get()));
  if (!compiledMaterial.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Failed compiling material {} for module {}",
        materialName,
        moduleName);
    return std::nullopt;
  }

  // Get the compiled material hash and its target code. Get the default and
  // body resources state from that.
  auto uuid = compiledMaterial->get_hash();
  auto targetCode = make_handle(m_core->getSurfacePtxTargetCode(
      compiledMaterial.get(), transaction.get()));
  if (!targetCode.is_valid_interface()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Failed generating PTX target code for material {}",
        fullMaterialName);
    return std::nullopt;
  }

  libmdl::ArgumentBlockDescriptor argBlockDesc(m_core,
      compiledMaterial.get(),
      targetCode.get(),
      textureDescriptors(m_core,
          coordinator,
          module.get(),
          fullMaterialName,
          targetCode.get()));

  // Build the complete PTX shader on the worker.
  auto ptxBlob = libmdl::stitchPTXs(std::vector{
      nonstd::span{reinterpret_cast<const char *>(ptx::MDLTexture.ptr),
          ptx::MDLTexture.size},
      nonstd::span{targetCode->get_code(), targetCode->get_code_size()},
      nonstd::span{
          reinterpret_cast<const char *>(ptx::MDLShaderEvalSurfaceMaterial.ptr),
          ptx::MDLShaderEvalSurfaceMaterial.size},
  });

  // Extract the emission IR now, while the compiled material is alive — it is
  // not retained. The material folds this IR against its live arguments at
  // finalize to publish an emission descriptor (ADR 0007).
  auto emission =
      libmdl::buildEmissionIR(compiledMaterial.get(), transaction.get());

  doCommit = true;
  return CompileProduct{uuid,
      std::move(ptxBlob),
      moduleDbName,
      materialName,
      std::move(emission),
      std::move(argBlockDesc),
      libmdl::SceneDataDescriptor(*targetCode),
      rootSemantic(
          compiledMaterial.get(), transaction.get(), "surface.scattering")
          == mi::neuraylib::IFunction_definition::
              DS_INTRINSIC_DF_DIFFUSE_REFLECTION_BSDF};
}

MaterialRegistry::AcquiredMaterial MaterialRegistry::insertCompiled(
    const std::string &fullMaterialName, CompileProduct product)
{
  // Two workers may have missed the name cache before either published.
  // Both callers own a reference to the same canonical source binding.
  if (auto cached = reuseCompiledMaterial(fullMaterialName))
    return *cached;

  auto index = m_uuidToIndex.find(product.uuid);
  if (index == m_uuidToIndex.end()) {
    // Slots are sparse callable offsets. Reuse a hole; never shift siblings.
    auto slot = std::find_if(m_targetCodes.begin(),
        m_targetCodes.end(),
        [](const auto &v) { return v.sourceCount == 0; });
    if (slot == m_targetCodes.end())
      slot = m_targetCodes.emplace(slot);
    slot->ptxBlob = std::move(product.ptxBlob);
    slot->emission = std::move(product.emission);
    slot->sceneData = std::move(product.sceneData);
    index =
        m_uuidToIndex.emplace(product.uuid, slot - m_targetCodes.begin()).first;
    m_lastUpdateTS = libmdl::newTimeStamp();
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_DEBUG,
        "Acquired material {} with uuid {:04x}-{:04x}-{:04x}-{:04x}",
        fullMaterialName,
        product.uuid.m_id1,
        product.uuid.m_id2,
        product.uuid.m_id3,
        product.uuid.m_id4);
  }

  auto &slot = m_targetCodes[index->second];
  ++slot.sourceCount;
  auto &source = m_sources[fullMaterialName];
  source.material = {product.uuid,
      std::move(product.argBlockDescriptor),
      slot.sceneData,
      fullMaterialName,
      std::move(product.moduleDbName),
      std::move(product.materialName),
      product.diffuseReflectionOnly};
  return source.material;
}

const MaterialRegistry::VolumeBinding &MaterialRegistry::ensureVolume(
    const std::string &sourceKey, TaskExecutor &coordinator)
{
  auto &source = m_sources.at(sourceKey);
  if (!source.volume) {
    auto &slot = m_targetCodes[m_uuidToIndex.at(source.material.uuid)];
    auto product = compileVolume(source.material,
        slot.volumeTemplate ? &*slot.volumeTemplate : nullptr,
        coordinator);
    if (slot.volumePtxBlob.empty() && !product.ptx.empty()) {
      const auto &args = *product.arguments;
      auto &shared = slot.volumeTemplate.emplace();
      shared.target = args.m_targetCode;
      for (const auto &tex : args.m_defaultAndBodyTextureDescriptors)
        if (shared.target->get_texture_is_body_resource(tex.knownIndex + 1))
          shared.bodyTextures.push_back(tex);
      slot.volumePtxBlob = std::move(product.ptx);
      m_lastUpdateTS = libmdl::newTimeStamp();
    }
    source.volume.emplace(VolumeBinding{std::move(product.arguments),
        std::move(product.error),
        std::move(product.strings),
        std::move(product.emission)});
  }
  return *source.volume;
}

std::future<MaterialRegistry::AcquiredMaterial>
MaterialRegistry::acquireMaterialAsync(TaskExecutor &coordinator,
    std::string moduleOrSource,
    std::string materialName,
    bool fromCode)
{
  return coordinator.submit([this,
                                &coordinator,
                                moduleOrSource = std::move(moduleOrSource),
                                materialName = std::move(materialName),
                                fromCode]() -> AcquiredMaterial {
    const std::string moduleName = fromCode
        ? std::string(libmdl::makeInlineModuleName(moduleOrSource))
        : moduleOrSource;
    const auto fullMaterialName =
        fmt::format("{}::{}", moduleName, materialName);

    // Dedup, preload and insert mutate or read the registry / SDK database, so
    // they run on the coordinator thread; only the compile runs here on the
    // worker, in parallel with other materials' compiles.
    if (auto cached = coordinator.invokeSerial(
            [&] { return reuseCompiledMaterial(fullMaterialName); }))
      return *cached;
    auto moduleDbName = coordinator.invokeSerial(
        [&] { return preloadModule(moduleOrSource, fromCode); });
    if (!moduleDbName)
      return {};
    auto product = compileMaterial(*moduleDbName, materialName, coordinator);
    if (!product)
      return {};
    return coordinator.invokeSerial(
        [&] { return insertCompiled(fullMaterialName, std::move(*product)); });
  });
}

std::optional<libmdl::ArgumentBlockInstance>
MaterialRegistry::createArgumentBlock(
    const libmdl::ArgumentBlockDescriptor &argumentBlockDescriptor) const
{
  auto result = std::optional<libmdl::ArgumentBlockInstance>{};

  result = libmdl::ArgumentBlockInstance(argumentBlockDescriptor, m_core);

  return result;
}

void MaterialRegistry::releaseMaterial(const std::string &sourceKey)
{
  auto source = m_sources.find(sourceKey);
  if (source == m_sources.end()) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_ERROR,
        "Cannot release unknown MDL material source {}",
        sourceKey);
    return;
  }
  const auto uuid = source->second.material.uuid;
  m_core->logMessage(mi::base::MESSAGE_SEVERITY_DEBUG,
      "Releasing material with uuid {:04x}-{:04x}-{:04x}-{:04x}",
      uuid.m_id1,
      uuid.m_id2,
      uuid.m_id3,
      uuid.m_id4);
  if (--source->second.users)
    return;

  const auto index = m_uuidToIndex.find(uuid);
  m_sources.erase(
      source); // release this source's arguments and resource tables
  auto &slot = m_targetCodes[index->second];
  if (--slot.sourceCount == 0) {
    m_core->logMessage(mi::base::MESSAGE_SEVERITY_INFO,
        "Destroying material with uuid {:04x}-{:04x}-{:04x}-{:04x}",
        uuid.m_id1,
        uuid.m_id2,
        uuid.m_id3,
        uuid.m_id4);
    slot = {};
    m_uuidToIndex.erase(index);
    m_lastUpdateTS = libmdl::newTimeStamp();
  }
}

} // namespace visrtx::mdl
