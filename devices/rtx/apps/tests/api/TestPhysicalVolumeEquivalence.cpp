// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/CreatePrimitives.h>
#include "MdlVolumeTestScene.h"

namespace {
// Compare opacity spatially as well as in aggregate: shifting the density off
// axis could preserve the mean transmission but not the silhouette.
std::array<float, 256> coverage(Scene &s, unsigned tile)
{
  const auto pixels = anari::map<V4>(s.d, s.frame, "channel.color");
  const unsigned side = 16 * tile;
  require(pixels.data && pixels.width == side && pixels.height == side,
      "valid coverage image");
  std::array<float, 256> alpha{};
  for (unsigned y = 0; y < side; ++y)
    for (unsigned x = 0; x < side; ++x)
      alpha[(y / tile) * 16 + x / tile] +=
          pixels.data[y * side + x][3] / (tile * tile);
  anari::unmap(s.d, s.frame, "channel.color");
  return alpha;
}

// Same world, camera, field, and light. Only the coefficient implementation
// changes. Compare ensemble means, not individual free flights or paths.
void compare(const char *cloud)
{
  auto grid = cloud ? nanovdb::io::readGrid(cloud)
                    : nanovdb::tools::createFogVolumeSphere<float>(
                          .55, nanovdb::Vec3d(0, 0, 2), .04);
  auto *density = grid.grid<float>();
  require(density && density->hasMinMax(),
      "expected float density grid with extrema");
  constexpr float scale = 4.f, g = .877f;
  const float majorant = scale * density->tree().root().maximum();
  Scene s;
  // Distribute each original image cell's rays over a tile so more pixels
  // execute in parallel. Compare transmission on the original 16x16 grid.
  const unsigned tile = cloud ? 1 : 4;
  const unsigned side = 16 * tile;
  anari::setParameter(
      s.d, s.frame, "size", std::array<unsigned, 2>{side, side});
  anari::commitParameters(s.d, s.frame);
  auto field = anari::newObject<anari::SpatialField>(s.d, "nanovdb");
  anari::setParameterArray1D(s.d,
      field,
      "data",
      static_cast<const uint8_t *>(grid.data()),
      grid.bufferSize());
  anari::commitParameters(s.d, field);
  auto native = anari::newObject<anari::Volume>(s.d, "principled");
  anari::setParameter(s.d, native, "density.field", field);
  anari::setParameter(s.d, native, "density", scale);
  anari::setParameter(s.d, native, "scattering", V3{1, 1, 1});
  anari::setParameter(s.d, native, "anisotropy", g);
  anari::commitParameters(s.d, native);
  anari::setParameter(s.d, s.material, "source", R"mdl(mdl 1.10;
import ::scene::*; import ::df::*;
export material main(uniform float scale=1., uniform float g=0.) = material(
  volume:material_volume(scattering_coefficient:color(scale*scene::data_lookup_float("density", 0.)),
      scattering:df::anisotropic_vdf(g)));)mdl");
  anari::setParameter(s.d, s.material, "scale", scale);
  anari::setParameter(s.d, s.material, "g", g);
  anari::commitParameters(s.d, s.material);
  anari::setParameter(s.d, s.mdl, "value", field);
  anari::setParameter(s.d, s.mdl, "extinctionMajorant", majorant);
  anari::commitParameters(s.d, s.mdl);
  anari::release(s.d, field);
  if (cloud) {
    anari::setParameter(
        s.d, s.camera, "position", V3{648.064f, -82.473f, -63.856f});
    anari::setParameter(
        s.d, s.camera, "direction", V3{-642.043f, 182.516f, 20.177f});
    anari::setParameter(s.d, s.camera, "up", V3{.273f, .962f, -.009f});
  }
  anari::setParameter(s.d, s.camera, "height", cloud ? 300.f : 1.5f);
  anari::commitParameters(s.d, s.camera);
  auto light = anari::newObject<anari::Light>(s.d, "directional");
  anari::setParameter(s.d,
      light,
      "direction",
      cloud ? V3{-.5826f, -.7660f, -.2717f} : V3{-.35f, 0, -.93675f});
  anari::setParameter(s.d, light, "irradiance", 10.f);
  anari::commitParameters(s.d, light);
  for (const char *mode : {"quality", "interactive"}) {
    s.mode(mode);
    anari::setParameter(s.d, s.renderer, "maxRayDepth", 4);
    const bool quality = std::string(mode) == "quality";
    for (bool lit : {false, true}) {
      // Keep the larger sample budget for the forward-peaked, lit sphere.
      const int samplesPerCell =
          cloud ? (quality ? 2048 : 128) : (quality && lit ? 8192 : 1024);
      const int spp = samplesPerCell / (tile * tile);
      anari::setParameter(s.d, s.renderer, "pixelSamples", spp);
      anari::commitParameters(s.d, s.renderer);
      if (lit)
        anari::setParameterArray1D(s.d, s.world, "light", &light, 1);
      else
        anari::unsetParameter(s.d, s.world, "light");
      anari::commitParameters(s.d, s.world);
      const auto a = s.image(native, side);
      const auto nativeCoverage = coverage(s, tile);
      const auto b = s.image(s.mdl, side);
      const auto mdlCoverage = coverage(s, tile);
      double coverageError = 0.;
      for (size_t i = 0; i < nativeCoverage.size(); ++i)
        coverageError += std::abs(nativeCoverage[i] - mdlCoverage[i]);
      coverageError /= nativeCoverage.size();
      printf("%s %s: native L=%g T=%g MDL L=%g T=%g (majorant=%g)\n",
          mode,
          lit ? "lit" : "dark",
          a[0],
          1 - a[3],
          b[0],
          1 - b[3],
          majorant);
      printf(
          "mean absolute pixel transmission difference: %g\n", coverageError);
      fflush(stdout);
      require(coverageError < .02, "matched spatial transmission");
      require(a[3] > .01f && a[3] < .99f && std::abs(a[3] - b[3]) < .012f,
          "nontrivial matched transmission");
      for (int c = 0; c < 3; ++c) {
        if (lit)
          require(a[c] > .001f
                  && std::abs(a[c] - b[c]) < (cloud ? .10f : .04f) * a[c],
              "matched directional scattering radiance");
        else
          require(a[c] == 0.f && b[c] == 0.f, "unlit non-emitting media");
      }
    }
  }
  anari::release(s.d, light);
  anari::release(s.d, native);
}
} // namespace

int main(int argc, char **argv)
{
  try {
    require(
        argc == 1 || (argc == 3 && std::string(argv[1]) == "--disney-cloud"),
        "usage: TestPhysicalVolumeEquivalence [--disney-cloud PATH]");
    compare(argc == 3 ? argv[2] : nullptr);
  } catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
