// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "SpatialFieldSampler.h"

namespace visrtx {

SpatialFieldSampler::SpatialFieldSampler(DeviceGlobalState *d)
    : Sampler(d), m_field(this)
{}

void SpatialFieldSampler::commitParameters()
{
  Sampler::commitParameters();
  auto *field = getParamObject<SpatialField>("field");
  if (hasParam("field") && (!field || field->deviceState() != deviceState())) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "spatialField sampler requires a same-device scalar Spatial Field");
    field = nullptr;
  }
  m_field = field;
}

bool SpatialFieldSampler::isValid() const
{
  return m_field && m_field->isValid();
}

bool SpatialFieldSampler::canBind() const
{
  // Keep the material bound when the field is unset or invalid. The GPU
  // evaluator returns (0, 0, 0, 1) before output transforms in that case.
  return true;
}

int SpatialFieldSampler::numChannels() const
{
  return 1;
}

SamplerGPUData SpatialFieldSampler::gpuData() const
{
  auto data = Sampler::gpuData();
  data.type = SamplerType::SPATIAL_FIELD;
  data.spatialField = {-1, {}, {}};
  if (isValid()) {
    const auto box = m_field->bounds();
    data.spatialField = {m_field->index(),
        {box.lower.x, box.lower.y, box.lower.z},
        {box.upper.x, box.upper.y, box.upper.z}};
  }
  return data;
}

} // namespace visrtx
