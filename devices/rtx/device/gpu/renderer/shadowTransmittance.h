/*
 * Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include "gpu/intersectRay.h"
#include "gpu/renderer/common.h" // RayType

// Shadow-ray transmittance for path tracers. Returns vec3 transmittance
// (1 = unblocked, 0 = blocked); composes multiplicatively. Pair with
// SurfaceShadow (surface) and vec3 (volume) any-hit programs.
//
// Opacity-over renderers use raygen_helpers.h's float variants instead — the
// conventions are not interchangeable without swapping anyhit programs.

namespace visrtx {

struct SurfaceShadow
{
  vec3 transmittance{1.f};
  const InstanceLightGPUData *target;
  uint32_t targetPrim;
};

VISRTX_DEVICE vec3 surfaceShadowTransmittance(ScreenSample &ss,
    const Ray &r,
    const InstanceLightGPUData *target = nullptr,
    uint32_t targetPrim = ~0u)
{
  SurfaceShadow shadow{vec3(1.f), target, targetPrim};
  intersectSurface(
      ss, r, RayType::SHADOW, &shadow, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
  return shadow.transmittance;
}

template <typename Payload>
VISRTX_DEVICE void traceVolumeShadow(ScreenSample &ss,
    const Ray &r,
    Payload &payload,
    bool preserveTransmittance)
{
  const bool previous = ss.preserveVolumeTransmittance;
  ss.preserveVolumeTransmittance = preserveTransmittance;
  intersectVolume(
      ss, r, RayType::SHADOW, &payload, OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT);
  ss.preserveVolumeTransmittance = previous;
}

VISRTX_DEVICE vec3 volumeShadowTransmittance(
    ScreenSample &ss, const Ray &r, bool preserveTransmittance = false)
{
  vec3 transmittance = vec3(1.0f);
  traceVolumeShadow(ss, r, transmittance, preserveTransmittance);
  return transmittance;
}

} // namespace visrtx
