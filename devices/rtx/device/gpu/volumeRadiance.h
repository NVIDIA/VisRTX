// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "gpu_decl.h"

#include <cfloat>
#include <glm/glm.hpp>

namespace visrtx {

// Call only at the float accumulator boundary, after all transport,
// compositing and appearance weights. An unweighted score can exceed FP32
// even when its final contribution is small and representable.
VISRTX_HOST_DEVICE glm::vec3 narrowVolumeRadiance(const glm::dvec3 &radiance)
{
  return glm::vec3(
      glm::clamp(radiance, glm::dvec3(-FLT_MAX), glm::dvec3(FLT_MAX)));
}

} // namespace visrtx
