// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "Sampler.h"
#include "spatial_field/SpatialField.h"

namespace visrtx {

struct SpatialFieldSampler : Sampler
{
  explicit SpatialFieldSampler(DeviceGlobalState *d);
  void commitParameters() override;
  bool isValid() const override;
  bool canBind() const override;
  int numChannels() const override;

 private:
  SamplerGPUData gpuData() const override;
  helium::ChangeObserverPtr<SpatialField> m_field;
};

} // namespace visrtx
