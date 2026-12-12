// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

// Two definitions differ only in captured defaults. Their 17 distinct images
// each fit a volume binding, but the union does not. All 17 affect the image.
struct MdlVolumeTextureFixture
{
  std::filesystem::path root = std::filesystem::temp_directory_path()
      / ("visrtx_volume_textures_"
          + std::to_string(
              std::chrono::steady_clock::now().time_since_epoch().count()));
  static constexpr int count = 17;
  MdlVolumeTextureFixture()
  {
    std::filesystem::create_directories(root);
    for (int alias = 0; alias < 2; ++alias) {
      std::string args = "uniform float scale=1.0";
      std::string sum;
      for (int i = 0; i < count; ++i) {
        const auto name = "t" + std::to_string(i);
        const auto file = name + std::to_string(alias) + ".ppm";
        // Mean RGB: (40, 120, 80) or (160, 120, 80), in linear bytes.
        std::ofstream pixel(root / file, std::ios::binary);
        pixel << "P6\n1 1\n255\n"
              << char(32 + alias * 120 + i) << char(128 - i)
              << char(64 + 2 * i);
        args +=
            ", uniform texture_2d " + name + "=texture_2d(\"./" + file + "\")";
        if (i)
          sum += "+";
        sum += "tex::lookup_color(" + name + ",float2(0.5))";
      }
      std::ofstream module(
          root / ("resources" + std::to_string(alias) + ".mdl"));
      module << "mdl 1.10; import ::tex::*; export material main(" << args
             << ")=material(volume:material_volume(emission_intensity:scale*("
             << sum << ")/17.0));";
      if (!module)
        throw std::runtime_error("failed to create MDL fixture");
    }
    // One body literal shared by both definitions. The second captured
    // default aliases that literal; the first uses a different resource.
    std::ofstream shared(root / "shared_resources.mdl");
    shared << "mdl 1.10; import ::tex::*;\n";
    for (int alias : {0, 1})
      shared << "export material m" << alias
             << "(uniform texture_2d t=texture_2d(\"./t0" << (1 - alias)
             << ".ppm\"))=material(volume:material_volume(emission_intensity:"
                "0.5*(tex::lookup_color(texture_2d(\"./t00.ppm\"),float2(0.5))"
                "+tex::lookup_color(t,float2(0.5)))));\n";
  }
  ~MdlVolumeTextureFixture()
  {
    std::error_code ignored;
    std::filesystem::remove_all(root, ignored);
  }
};
