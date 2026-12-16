// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "gpu/gpu_objects.h"
#include "gpu/sbt.h"

#include <optix_device.h>

namespace visrtx {

// Coordinates are already in the field's object units. Each backend applies
// its own grid mapping and the filter committed on the field.
VISRTX_DEVICE bool probeSpatialField(const FrameGPUData &fd,
    DeviceObjectIndex index,
    const vec3 &p,
    float &sample)
{
  if (index < 0 || !isfinite(p.x) || !isfinite(p.y) || !isfinite(p.z))
    return false;
  const auto &field = fd.registry.fields[index];
  if (!glm::all(glm::greaterThanEqual(p, field.roi.lower))
      || !glm::all(glm::lessThanEqual(p, field.roi.upper)))
    return false;

  sample = optixDirectCall<float>(
      uint32_t(SbtCallableEntryPoints::SpatialFieldSamplePoint), &field, &p);
  return isfinite(sample);
}

// Pack a one-channel sample with the same missing-channel convention as other
// ANARI samplers. Coordinate and output transforms belong to the caller.
VISRTX_DEVICE vec4 evaluateSpatialFieldSampler(
    const FrameGPUData &fd, const SamplerGPUData &sampler, const vec3 &p)
{
  float sample;
  // Without an explicit ROI the field registry may carry an unbounded ROI.
  // Do not expose a backend's clamped edge outside the physical field.
  const auto &field = sampler.spatialField;
  const vec3 lower{field.lower[0], field.lower[1], field.lower[2]};
  const vec3 upper{field.upper[0], field.upper[1], field.upper[2]};
  const bool present = field.index >= 0
      && glm::all(glm::greaterThanEqual(p, lower))
      && glm::all(glm::lessThanEqual(p, upper))
      && probeSpatialField(fd, field.index, p, sample);
  return vec4(present ? sample : 0.f, 0.f, 0.f, 1.f);
}

} // namespace visrtx
