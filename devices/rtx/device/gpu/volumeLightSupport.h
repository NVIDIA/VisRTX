// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include "gpu/gpu_objects.h"
#include "gpu/volumeLightMeasure.h"

namespace visrtx {
// At a quality receiver leave every containing pair (closed full domain) to
// traversal. Both sides of the partition use the same geometric predicate.
VISRTX_DEVICE bool outsideVolumeEmitter(const VolumeHit &hit, const vec3 &x)
{
  return outsideVolumeBox(hit.instance->worldToObject,
      hit.volume->bounds.lower,
      hit.volume->bounds.upper,
      x);
}
VISRTX_DEVICE bool registeredVolumeEmitter(
    const WorldGPUData &w, const VolumeHit &hit)
{
  if (!w.numVolumeEmitters || hit.volume->type != VolumeType::MDL)
    return false;
  const auto inst = uint32_t(hit.instance - w.volumeInstances);
  // World builds the frame snapshot in (instance, local domain) order. IDs
  // and material/volume registry indices need not be unique per placement.
  size_t lo = 0, hi = w.numVolumeEmitters;
  while (lo < hi) {
    const auto m = lo + (hi - lo) / 2;
    const auto &e = w.volumeEmitters[m];
    if (e.instance < inst || (e.instance == inst && e.domain < hit.domainIndex))
      lo = m + 1;
    else
      hi = m;
  }
  return lo < w.numVolumeEmitters && w.volumeEmitters[lo].instance == inst
      && w.volumeEmitters[lo].domain == hit.domainIndex;
}
} // namespace visrtx
