// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "Volume.h"
#include "material/MDL.h"
#include "spatial_field/SpatialField.h"

#include <vector>

namespace visrtx {
struct MDLVolume : Volume
{
  MDLVolume(DeviceGlobalState *d);
  void commitParameters() override;
  void finalize() override;
  bool isValid() const override;
  bool isVolumeEmitter() const override;

 private:
  VolumeGPUData gpuData() const override;
  const char *validationError() const;
  void commitAuxiliaryFields();
  void publishAuxiliaryFields();

  struct NamedField
  {
    std::string name;
    SpatialField *field;
  };
  std::vector<NamedField> m_auxiliaryFields;
  // One observer per distinct non-primary field, even when aliased by name.
  std::vector<helium::ChangeObserverPtr<SpatialField>> m_auxiliaryObservers;
  DeviceBuffer m_auxiliaryFieldBuffer;
  uint32_t m_numPublishedAuxiliaryFields{0};
  helium::ChangeObserverPtr<Material> m_material;
  helium::ChangeObserverPtr<SpatialField> m_field;
  std::string m_fieldName;
  box3 m_extent{};
  box3 m_publishedBounds{};
  bool m_publishedValid{false};
  bool m_publishedEmitter{false};
  float m_stepSize{};
  float m_majorant{0.f};
  std::string m_error;
};
} // namespace visrtx
