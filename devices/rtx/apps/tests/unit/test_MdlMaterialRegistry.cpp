// Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: BSD-3-Clause

#include "../MdlModuleReuseFixture.h"
#include "../MdlVolumeTextureFixture.h"
#include "libmdl/source_name_utils.h"
#include "mdl/MaterialRegistry.h"

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdle_api.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/istructure.h>
#include <nonstd/scope.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>

namespace fs = std::filesystem;
using mi::base::make_handle;
using visrtx::TaskExecutor;
using visrtx::libmdl::Core;
using visrtx::libmdl::Uuid;
using visrtx::mdl::MaterialRegistry;

// Defined in the test executable only. This counts registry-owned source
// descriptors, not modules retained by the SDK database or process RSS.
namespace visrtx::mdl {
struct MaterialRegistryTestAccess
{
  static size_t sourceCount(const MaterialRegistry &r)
  {
    return r.m_sources.size();
  }
};
} // namespace visrtx::mdl

namespace {

void check(bool condition, const char *message)
{
  if (!condition)
    throw std::runtime_error(message);
}

std::string source(int value)
{
  return "mdl 1.6; import ::df::*; export material test() = material("
         "surface: material_surface(emission: material_emission("
         "emission: df::diffuse_edf(), intensity: color("
      + std::to_string(value) + ".0))));";
}

void writeFile(const fs::path &path, const std::string &contents)
{
  fs::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary);
  file << contents;
  check(bool(file), "cannot write test fixture");
}

template <typename Material, typename Target>
void checkLayoutLifetime(Core &core, const Material &m, const Target &target)
{
  // Creating and dropping a source descriptor must give back its SDK layout
  // reference. Compare to the same getter without a descriptor, not an
  // assumption about how many references the SDK itself holds.
  const auto *layout = target->get_argument_block_layout(0);
  check(layout != nullptr, "expected captured argument layout");
  const auto baseline = layout->release();
  {
    visrtx::libmdl::ArgumentBlockDescriptor desc(
        &core, m.get(), target.get(), {});
    layout = desc.m_argumentBlockLayout.get();
    layout->retain(); // observe the last release after the descriptor is gone
  }
  const auto remaining = layout->release();
  std::printf("released layout refs: SDK baseline %u, after descriptor %u\n",
      baseline,
      remaining);
  check(remaining == baseline,
      "source descriptor leaked an SDK layout reference");
}

void testSurfaceLayoutLifetime()
{
  Core core;
  const std::string code = R"mdl(mdl 1.6; import ::df::*;
export material main(uniform color tint=color(0.2)) = material(
    surface: material_surface(scattering: df::diffuse_reflection_bsdf(tint)));
)mdl";
  auto tx = make_handle(core.createTransaction());
  auto abort = nonstd::make_scope_exit([&] { tx->abort(); });
  auto module = make_handle(core.loadModuleFromString(
      visrtx::libmdl::makeInlineModuleName(code), code, tx.get()));
  check(bool(module), "failed to load layout fixture");
  auto def =
      make_handle(core.getFunctionDefinition(module.get(), "main", tx.get()));
  auto m = make_handle(core.getCompiledMaterial(def.get()));
  check(bool(m), "failed to compile layout fixture");

  auto target = make_handle(core.getSurfacePtxTargetCode(m.get(), tx.get()));
  check(bool(target), "missing surface target");

  checkLayoutLifetime(core, m, target);
}

class ErrorCounter : public mi::base::Interface_implement<mi::base::ILogger>
{
 public:
  std::atomic<unsigned> errors{0};
  void message(
      mi::base::Message_severity severity, const char *, const char *) override
  {
    if (severity <= mi::base::MESSAGE_SEVERITY_ERROR)
      ++errors;
  }
  void message(mi::base::Message_severity severity,
      const char *category,
      const mi::base::Message_details &,
      const char *text) override
  {
    message(severity, category, text);
  }
};

void testOptionalTargetFailure()
{
  using visrtx::libmdl::VolumePhase;
  auto log = make_handle(new ErrorCounter);
  Core core(log.get());
  const std::string code = R"mdl(mdl 1.10;
export material main(uniform float sigma=0.2) = material(volume: material_volume(
    scattering_coefficient: color(sigma), scattering: vdf()));
// A valid SDK material model, but with no VisRTX coefficient paths.
export declarative struct NoVolume in material_category { color albedo = color(1); };
export NoVolume no_coefficients() = NoVolume();
)mdl";
  auto tx = make_handle(core.createTransaction());
  auto abort = nonstd::make_scope_exit([&] { tx->abort(); });
  auto module = make_handle(core.loadModuleFromString(
      visrtx::libmdl::makeInlineModuleName(code), code, tx.get()));
  check(bool(module), "failed to load optional-target fixture");
  auto def =
      make_handle(core.getFunctionDefinition(module.get(), "main", tx.get()));
  auto m = make_handle(core.getCompiledMaterial(def.get()));
  check(bool(m), "failed to compile optional-target fixture");

  // Simulate just the root selection. No SDK double: requesting the absent
  // directional_bias path from this material really fails add_material().
  auto phase = VolumePhase::DirectionalBias;
  const auto errors = log->errors.load();
  auto target =
      make_handle(core.getVolumePtxTargetCode(m.get(), tx.get(), phase));
  check(target && phase == VolumePhase::Isotropic
          && target->get_callable_function_count() == 4,
      "did not recover optional SDK target failure with a base bundle");
  check(
      log->errors.load() == errors, "recovered SDK error propagated to client");

  checkLayoutLifetime(core, m, target);

  def = make_handle(
      core.getFunctionDefinition(module.get(), "no_coefficients", tx.get()));
  check(def && def->is_material(), "missing no-coefficients material");
  m = make_handle(core.getCompiledMaterial(def.get()));
  check(bool(m), "failed to compile no-coefficients control");
  phase = VolumePhase::DirectionalBias;
  const auto beforeFailure = log->errors.load();
  target = make_handle(core.getVolumePtxTargetCode(m.get(), tx.get(), phase));
  check(!target && log->errors.load() > beforeFailure,
      "missing mandatory coefficients must fail and report SDK errors");
}

void testSnapshot(MaterialRegistry &registry, TaskExecutor &coordinator)
{
  auto acquire = [&](int value) {
    auto result =
        registry.acquireMaterialAsync(coordinator, source(value), "test", true)
            .get();
    check(result.uuid != Uuid{}, "inline compile failed");
    return result;
  };
  auto release = [&](const auto &material) {
    coordinator.invokeSerial(
        [&] { registry.releaseMaterial(material.sourceKey); });
  };
  auto snapshot = [&] {
    return coordinator.invokeSerial([&] { return registry.ptxSnapshot(); });
  };
  auto index = [&](const auto &material) {
    return coordinator.invokeSerial(
        [&] { return registry.getMaterialImplementationIndex(material.uuid); });
  };

  auto first = acquire(2);
  auto second = acquire(3);
  const auto firstIndex = index(first);
  const auto secondIndex = index(second);
  check(firstIndex != secondIndex, "test materials unexpectedly deduplicated");
  auto captured = snapshot();
  check(captured.volumeBlobs.at(firstIndex).empty(),
      "surface-only acquire generated volume PTX");
  auto alias = registry
                   .acquireMaterialAsync(
                       coordinator, source(2) + "\n// alias", "test", true)
                   .get();
  check(alias.uuid == first.uuid && alias.sourceKey != first.sourceKey,
      "alias fixture must share a class");
  // Independent callers, not work on the executor pool. Only the coordinator
  // may create bindings and publish the one shared implementation.
  auto prepare = [&](std::string key) {
    return std::async(std::launch::async, [&, key] {
      return coordinator.invokeSerial([&] {
        check(registry.ensureVolume(key, coordinator).arguments.has_value(),
            "first volume binding failed");
        return registry.getLastUpdateTime();
      });
    });
  };
  auto firstRequest = prepare(first.sourceKey);
  auto duplicate = prepare(first.sourceKey);
  auto aliasRequest = prepare(alias.sourceKey);
  const auto published = firstRequest.get();
  check(duplicate.get() == published && aliasRequest.get() == published,
      "concurrent first use published the same implementation twice");
  coordinator.invokeSerial([&] {
    const auto activated = registry.ptxSnapshot();
    check(!activated.volumeBlobs.at(firstIndex).empty()
            && activated.timestamp > captured.timestamp,
        "first volume use did not publish PTX");
    const auto &a = registry.ensureVolume(first.sourceKey, coordinator);
    const auto &b = registry.ensureVolume(alias.sourceKey, coordinator);
    const auto &reuse = registry.ensureVolume(first.sourceKey, coordinator);
    check(&reuse == &a && registry.getLastUpdateTime() == published,
        "second volume use did not reuse first binding");
    check(a.arguments->m_targetCode.get() == b.arguments->m_targetCode.get(),
        "same class generated two volume targets");
  });
  release(alias);
  const auto savedBytes = captured.blobs;
  check(!savedBytes.at(firstIndex).empty(), "missing first PTX blob");
  check(!savedBytes.at(secondIndex).empty(), "missing second PTX blob");

  // Deterministically mutate between snapshot and consumption, not a timing
  // dependent release/render race. Empty slots must keep their SBT positions.
  release(first);
  auto hole = snapshot();
  check(hole.timestamp > captured.timestamp, "release did not advance version");
  check(hole.blobs.size() == savedBytes.size(), "snapshot compacted slots");
  check(hole.blobs.at(firstIndex).empty(), "released slot was not empty");
  check(hole.volumeBlobs.at(firstIndex).empty(),
      "released volume slot was not empty");
  check(hole.blobs.at(secondIndex) == savedBytes.at(secondIndex),
      "release changed another slot");

  auto replacement = acquire(4);
  check(index(replacement) == firstIndex, "empty slot was not reused");
  auto current = snapshot();
  check(current.timestamp > hole.timestamp, "insert did not advance version");
  check(captured.blobs == savedBytes, "snapshot changed after slot reuse");
  check(hole.blobs.at(firstIndex).empty(), "old empty snapshot changed");
  check(current.blobs.at(firstIndex) != savedBytes.at(firstIndex),
      "replacement should have distinct PTX");

  // Keep reading an old snapshot while the coordinator clears the live slots.
  auto clear = coordinator.submit([&registry,
                                      &coordinator,
                                      secondKey = second.sourceKey,
                                      replacementKey = replacement.sourceKey] {
    coordinator.invokeSerial([&] {
      registry.releaseMaterial(secondKey);
      registry.releaseMaterial(replacementKey);
    });
  });
  check(captured.blobs == savedBytes, "snapshot changed during release");
  clear.get();
  check(captured.blobs == savedBytes, "snapshot lost storage on release");
  check(coordinator.invokeSerial([&] {
    return registry.numRegisteredMaterials();
  }) == 0,
      "snapshot test leaked registry entries");
}

void testModuleReuseFixture(
    MaterialRegistry &registry, TaskExecutor &coordinator)
{
  auto first =
      registry
          .acquireMaterialAsync(coordinator, moduleReuseSource(0), "test", true)
          .get();
  auto second =
      registry
          .acquireMaterialAsync(coordinator, moduleReuseSource(1), "test", true)
          .get();
  check(first.uuid != Uuid{} && second.uuid != Uuid{},
      "reuse fixture failed to compile");
  check(first.uuid != second.uuid, "reuse fixture needs distinct UUIDs");
  coordinator.invokeSerial([&] {
    const auto a = registry.getMaterialImplementationIndex(first.uuid);
    const auto b = registry.getMaterialImplementationIndex(second.uuid);
    const auto snapshot = registry.ptxSnapshot();
    check(a != b, "reuse fixture needs distinct registry slots");
    check(!snapshot.blobs.at(a).empty(), "reuse fixture PTX is empty");
    check(snapshot.blobs.at(a) == snapshot.blobs.at(b),
        "reuse fixture needs identical PTX");
    registry.releaseMaterial(first.sourceKey);
    registry.releaseMaterial(second.sourceKey);
  });
}

void testTextureAliases(
    Core &core, MaterialRegistry &registry, TaskExecutor &coordinator)
{
  MdlVolumeTextureFixture files;
  std::array<fs::path, 1> paths{files.root};
  core.setMdlSearchPaths(paths);
  for (int first : {0, 1}) {
    // A third key names the first file by path: its captured defaults are
    // already known to the target, but their old IDs are not body slots.
    std::array<MaterialRegistry::AcquiredMaterial, 3> materials;
    visrtx::libmdl::TimeStamp published{};
    for (int request = 0; request < 3; ++request) {
      const int alias = request == 1 ? 1 - first : first;
      const auto module = "resources" + std::to_string(alias);
      auto &m = materials[request];
      m = registry
              .acquireMaterialAsync(coordinator,
                  request == 2 ? (files.root / (module + ".mdl")).string()
                               : "::" + module,
                  "main",
                  false)
              .get();
      check(m.uuid != Uuid{}, "failed to acquire textured alias");
      coordinator.invokeSerial([&] {
        const auto &v = registry.ensureVolume(m.sourceKey, coordinator);
        check(bool(v.arguments), "failed to bind textured volume");
        const auto &args = *v.arguments;
        const auto &textures = args.m_defaultAndBodyTextureDescriptors;
        const auto &target = *args.m_targetCode;
        if (!request)
          published = registry.getLastUpdateTime();
        check(registry.getLastUpdateTime() == published,
            "binding a source alias invalidated the SBT");
        unsigned body = 0;
        for (mi::Size i = 1; i < target.get_texture_count(); ++i)
          body += target.get_texture_is_body_resource(i);
        std::printf("alias %d target textures %zu body %u bound %zu\n",
            alias,
            size_t(target.get_texture_count()) - 1,
            body,
            textures.size());
        check(textures.size() == files.count,
            "volume retained unrelated default textures");
        for (int i = 0; i < files.count; ++i) {
          const auto name = "t" + std::to_string(i);
          uint32_t id = 0;
          std::memcpy(&id,
              args.m_argumentBlock->get_data()
                  + args.m_nameToArgbBlockLayout.at(name).offset,
              sizeof(id));
          auto it = std::find_if(textures.begin(),
              textures.end(),
              [&](const auto &t) { return t.knownIndex + 1 == id; });
          check(it != textures.end()
                  && fs::path(it->url).filename()
                      == name + std::to_string(alias) + ".ppm",
              "volume texture argument did not address its source's image");
        }
      });
    }
    check(materials[0].uuid == materials[1].uuid
            && materials[0].uuid == materials[2].uuid,
        "textures did not share a class");
    coordinator.invokeSerial([&] {
      for (auto &m : materials)
        registry.releaseMaterial(m.sourceKey);
    });
  }

  // Retire the first source *before* binding its sibling. Its captured
  // texture belongs to that source, while the PTX literal's ID must survive.
  auto a =
      registry
          .acquireMaterialAsync(coordinator, "::shared_resources", "m0", false)
          .get();
  auto b =
      registry
          .acquireMaterialAsync(coordinator, "::shared_resources", "m1", false)
          .get();
  check(a.uuid != Uuid{} && a.uuid == b.uuid,
      "body fixture did not share a class");
  coordinator.invokeSerial([&] {
    auto bind =
        [&](const auto &m) -> const visrtx::libmdl::ArgumentBlockDescriptor & {
      const auto &binding = registry.ensureVolume(m.sourceKey, coordinator);
      check(bool(binding.arguments), "missing body fixture binding");
      return *binding.arguments;
    };
    const auto &first = bind(a);
    const auto *target = first.m_targetCode.get();
    size_t bodyId = 0;
    for (const auto &tex : first.m_defaultAndBodyTextureDescriptors)
      if (target->get_texture_is_body_resource(tex.knownIndex + 1)
          && fs::path(tex.url).filename() == "t00.ppm")
        bodyId = tex.knownIndex + 1;
    std::printf("shared texture target: %zu entries, literal body ID %zu\n",
        size_t(target->get_texture_count()) - 1,
        bodyId);
    check(bodyId != 0, "expected shared body literal in target");
    registry.releaseMaterial(a.sourceKey);
    a = {};
    const auto &next = bind(b);
    check(next.m_targetCode.get() == target, "recompiled surviving sibling");
    const auto &textures = next.m_defaultAndBodyTextureDescriptors;
    uint32_t captured = 0;
    std::memcpy(&captured,
        next.m_argumentBlock->get_data()
            + next.m_nameToArgbBlockLayout.at("t").offset,
        sizeof(captured));
    std::printf("surviving sibling: captured ID %u, %zu bound textures\n",
        captured,
        textures.size());
    check(textures.size() == 1 && captured == bodyId
            && textures.front().knownIndex + 1 == bodyId
            && fs::path(textures.front().url).filename() == "t00.ppm",
        "retired source broke body or captured resource");
    registry.releaseMaterial(b.sourceKey);
  });
}

void testSurfaceSourceLifetime(MaterialRegistry &registry, TaskExecutor &coordinator)
{
  auto acquire = [&](bool alias) {
    return registry.acquireMaterialAsync(coordinator,
        source(2) + (alias ? "\n// alias" : ""), "test", true).get();
  };
  auto first = acquire(false);
  auto sibling = acquire(true);
  check(first.uuid != Uuid{} && first.uuid == sibling.uuid,
      "aliases must share a compiled surface class");
  auto before = coordinator.invokeSerial([&] {
    auto snapshot = registry.ptxSnapshot();
    registry.releaseMaterial(first.sourceKey);
    return snapshot;
  });
  auto again = acquire(false);
  auto duplicate = acquire(true);
  // Keep the original descriptor alive in 'first': a fresh binding must not
  // point at its retired target, while the still-live sibling must be reused.
  check(again.arguments.m_targetCode != first.arguments.m_targetCode,
      "last exact-source release retained the retired binding");
  check(duplicate.arguments.m_targetCode == sibling.arguments.m_targetCode,
      "exact-source cache miss for the surviving alias");
  coordinator.invokeSerial([&] {
    registry.releaseMaterial(duplicate.sourceKey);
    registry.releaseMaterial(again.sourceKey);
    auto live = registry.ptxSnapshot();
    check(live.timestamp == before.timestamp && live.blobs == before.blobs,
        "exact-source churn invalidated live sibling PTX");
    registry.releaseMaterial(sibling.sourceKey);
    check(registry.numRegisteredMaterials() == 0
            && registry.getLastUpdateTime() > before.timestamp,
        "last source release did not retire the class");
  });
}

void testSourceLifetime(MaterialRegistry &registry, TaskExecutor &coordinator)
{
  auto acquire = [&](int value) {
    const auto code = "mdl 1.10; export material main(uniform color j=color("
        + std::to_string(value)
        + ".0))=material(volume:material_volume(emission_intensity:j));";
    return registry.acquireMaterialAsync(coordinator, code, "main", true);
  };
  auto prepare = [&](const auto &m, int value) {
    const auto &v = registry.ensureVolume(m.sourceKey, coordinator);
    check(bool(v.arguments), "alias volume binding missing");
    const auto argument =
        registry.createArgumentBlock(*v.arguments)->getFloat3Value("j");
    check(argument && (*argument)[0] == value,
        "alias lost its own captured default");
    return v.arguments->m_targetCode.get();
  };
  auto count = [&] {
    return visrtx::mdl::MaterialRegistryTestAccess::sourceCount(registry);
  };
  auto pinned = acquire(1).get();
  const auto *target =
      coordinator.invokeSerial([&] { return prepare(pinned, 1); });
  const auto published =
      coordinator.invokeSerial([&] { return registry.getLastUpdateTime(); });
  constexpr int aliases = 12;
  for (int i = 2; i < aliases + 2; ++i) {
    // Two independent outstanding acquires, then a definite name cache hit.
    auto pending = acquire(i);
    auto other = acquire(i);
    auto a = pending.get(), b = other.get(), c = acquire(i).get();
    check(a.uuid == pinned.uuid && b.sourceKey == a.sourceKey
            && c.sourceKey == a.sourceKey,
        "churn fixture did not share a class/name");
    coordinator.invokeSerial([&] {
      check(prepare(a, i) == target, "churn recompiled the shared volume PTX");
      registry.releaseMaterial(b.sourceKey);
      registry.releaseMaterial(a.sourceKey);
      check(prepare(c, i) == target, "release evicted another user's binding");
      registry.releaseMaterial(c.sourceKey);
      check(prepare(pinned, 1) == target
              && registry.getLastUpdateTime() == published,
          "source release invalidated the pinned class");
    });
  }
  coordinator.invokeSerial([&] {
    std::printf(
        "registry retains %zu source bindings after %d retired aliases (one pinned)\n",
        count(),
        aliases);
    check(
        count() == 1, "registry retained retired aliases of the pinned class");
  });
  auto again = acquire(2).get();
  coordinator.invokeSerial([&] {
    registry.releaseMaterial(pinned.sourceKey);
    check(count() == 1 && prepare(again, 2) == target
            && registry.getLastUpdateTime() == published,
        "reacquired alias lost shared implementation when first source retired");
    registry.releaseMaterial(again.sourceKey);
    check(count() == 0 && registry.numRegisteredMaterials() == 0
            && registry.getLastUpdateTime() > published,
        "last source release did not retire the class");
  });
}

void exportMdle(Core &core, const fs::path &path)
{
  auto transaction = make_handle(core.createTransaction());
  auto abort = nonstd::make_scope_exit([&] { transaction->abort(); });
  const auto code = source(9);
  auto module = make_handle(core.loadModuleFromString(
      visrtx::libmdl::makeInlineModuleName(code), code, transaction.get()));
  check(bool(module), "MDLE prototype module failed to load");
  auto definition = make_handle(
      core.getFunctionDefinition(module.get(), "test", transaction.get()));
  check(bool(definition), "MDLE prototype definition missing");
  auto data = make_handle(transaction->create<mi::IStructure>("Mdle_data"));
  check(bool(data), "could not create MDLE export data");
  auto prototype = make_handle(data->get_value<mi::IString>("prototype_name"));
  prototype->set_c_str(transaction->name_of(definition.get()));
  auto api = make_handle(
      core.getINeuray()->get_api_component<mi::neuraylib::IMdle_api>());
  check(api->export_mdle(
            transaction.get(), path.string().c_str(), data.get(), nullptr)
          == 0,
      "MDLE export failed");
}

void testSources(Core &core,
    MaterialRegistry &registry,
    TaskExecutor &coordinator,
    const fs::path &root)
{
  const auto library = root / "library";
  writeFile(library / "visrtx_test_shared.mdl",
      "mdl 1.6; export float strength() = 6.0;");
  const std::string textured = R"mdl(mdl 1.6;
import ::df::*;
import ::tex::*;
import ::visrtx_test_shared::*;
export material test() = material(surface: material_surface(
    emission: material_emission(emission: df::diffuse_edf(),
        intensity: tex::lookup_color(texture_2d("./pixel.ppm"), float2(0.0))
            * visrtx_test_shared::strength())));
)mdl";
  writeFile(library / "named.mdl", textured);
  writeFile(library / "other.mdl", textured);
  writeFile(library / "pixel.ppm", "P6\n1 1\n255\n\xff\x80\x40");
  writeFile(library / "recovered.mdl", source(7));
  // An invalid scene copy forces Core's canonical-name recovery. The worker
  // must use the successful preload's DB name, not retry the original path.
  const auto brokenCopy = root / "scene" / "library" / "recovered.mdl";
  writeFile(brokenCopy, "this is not an MDL module");
  std::vector<fs::path> paths{library, root / "scene"};
  core.setMdlSearchPaths(paths);

  std::vector<std::future<MaterialRegistry::AcquiredMaterial>> pending;
  pending.push_back(
      registry.acquireMaterialAsync(coordinator, "::named", "test", false));
  pending.push_back(registry.acquireMaterialAsync(
      coordinator, (library / "other.mdl").string(), "test", false));
  pending.push_back(registry.acquireMaterialAsync(
      coordinator, brokenCopy.string(), "test", false));
  pending.push_back(
      registry.acquireMaterialAsync(coordinator, source(8), "test", true));
  std::vector<MaterialRegistry::AcquiredMaterial> acquired;
  for (auto &job : pending) {
    acquired.push_back(job.get());
    check(acquired.back().uuid != Uuid{},
        "source acquire failed (no fallback permitted)");
  }
  for (std::size_t i = 0; i < 2; ++i) {
    const auto &textures =
        acquired[i].arguments.m_defaultAndBodyTextureDescriptors;
    check(!textures.empty(), "relative texture descriptor missing");
    check(fs::equivalent(textures.front().url, library / "pixel.ppm"),
        "relative texture resolved against the wrong module");
  }

  const auto mdlePath = root / "exported.mdle";
  coordinator.invokeSerial([&] { exportMdle(core, mdlePath); });
  auto mdle =
      registry
          .acquireMaterialAsync(coordinator, mdlePath.string(), "main", false)
          .get();
  check(mdle.uuid != Uuid{}, "MDLE acquire failed");
  coordinator.invokeSerial([&] {
    for (const auto &material : acquired) {
      check(registry.ensureVolume(material.sourceKey, coordinator)
                .arguments.has_value(),
          "volume target generation failed");
      registry.releaseMaterial(material.sourceKey);
    }
    check(registry.ensureVolume(mdle.sourceKey, coordinator)
              .arguments.has_value(),
        "MDLE volume target generation failed");
    registry.releaseMaterial(mdle.sourceKey);
  });
  check(coordinator.invokeSerial([&] {
    return registry.numRegisteredMaterials();
  }) == 0,
      "source test leaked registry entries");
}

} // namespace

int main()
{
  const auto root = fs::temp_directory_path()
      / ("visrtx_mdl_registry_"
          + std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count()));
  auto cleanup = nonstd::make_scope_exit([&] {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  });
  try {
    testSurfaceLayoutLifetime();
    testOptionalTargetFailure();
    Core core;
    MaterialRegistry registry(&core);
    TaskExecutor coordinator(4);
    testSurfaceSourceLifetime(registry, coordinator);
    testSnapshot(registry, coordinator);
    testModuleReuseFixture(registry, coordinator);
    testSources(core, registry, coordinator, root);
    testTextureAliases(core, registry, coordinator);
    testSourceLifetime(registry, coordinator);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
  std::puts("MDL registry snapshot and source handoff passed");
  return 0;
}
