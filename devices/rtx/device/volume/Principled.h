// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "spatial_field/SpatialField.h"
#include "volume/Volume.h"

namespace visrtx {

struct Principled : public Volume
{
  Principled(DeviceGlobalState *d);
  void commitParameters() override;
  void finalize() override;
  bool isValid() const override;

 private:
  VolumeGPUData gpuData() const override;
  const char *validate();

  helium::ChangeObserverPtr<SpatialField> m_densityField;
  vec3 m_scattering{1.f};
  float m_density{1.f};
  float m_globalDensityMax{-1.f};
  float m_anisotropy{0.f};
  bool m_valid{false};
};

} // namespace visrtx
