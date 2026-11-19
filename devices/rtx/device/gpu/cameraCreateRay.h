/*
 * Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "gpu/halton.h"
#include "gpu_objects.h"

namespace visrtx {

VISRTX_DEVICE Ray cameraCreateRay(const CameraGPUData &c, vec2 screen, vec2 r)
{
  Ray ray;

  screen.x = glm::mix(c.region[0], c.region[2], screen.x);
  screen.y = glm::mix(c.region[1], c.region[3], screen.y);

  switch (c.type) {
  case CameraType::PERSPECTIVE: {
    const auto &p = c.perspective;
    ray.org = c.pos;
    ray.dir = p.dir_00 + screen.x * p.dir_du + screen.y * p.dir_dv;

    if (p.scaledAperture > 0.f) {
      const vec2 llp = uniformSampleDisk(p.scaledAperture, r);
      const vec3 lp = (llp.x * p.dir_du) + ((llp.y * p.aspect) * p.dir_dv);
      ray.org += lp;
      ray.dir -= lp;
    }

    ray.dir = normalize(ray.dir);
    break;
  }
  case CameraType::ORTHOGRAPHIC: {
    const auto &o = c.orthographic;
    ray.dir = c.dir;
    ray.org = o.pos_00 + screen.x * o.pos_du + screen.y * o.pos_dv;
    break;
  }
  default:
    break;
  }

  // Bound the ray by the near/far clip planes. The ray's t.upper is then the
  // pixel's Far Limit: the distance along this ray to the far plane.
  const float cosTheta = dot(ray.dir, c.dir);
  const float orgDepth = dot(ray.org - c.pos, c.dir);
  if (c.nearPlane > 0.f)
    ray.t.lower = fmaxf((c.nearPlane - orgDepth) / cosTheta, 0.f);
  if (c.farPlane < std::numeric_limits<float>::max()) {
    ray.t.upper = fminf(
        (c.farPlane - orgDepth) / cosTheta, std::numeric_limits<float>::max());
  }

  return ray;
}

VISRTX_DEVICE Ray rayBufferCreateRay(const CameraGPUData &c, uvec2 pixel)
{
  const auto &rb = c.rayBuffer;
  Ray ray;

  if (!rb.valid) {
    ray.org = c.pos;
    ray.dir = c.dir;
    // Empty interval at the default Far Limit: every ray misses, and a Miss
    // reports FLT_MAX as its depth.
    ray.t = {
        std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    return ray;
  }

  const size_t i = size_t(pixel.y) * rb.size.x + pixel.x;
  ray.org = rb.org ? rb.org[i] : c.pos;
  // Select values, not an address shared by global ray data and constant
  // camera data, before passing the direction to normalize by reference.
  ray.dir = normalize(rb.dir ? vec3(rb.dir[i]) : vec3(c.dir));
  if (rb.tmin)
    ray.t.lower = rb.tmin[i];
  if (rb.tmax)
    ray.t.upper = rb.tmax[i];
  ray.t.upper = fmaxf(ray.t.upper, ray.t.lower); // OptiX requires tmin <= tmax
  return ray;
}

// sampleIdx is completedSamples + within-batch iteration (sampleOrdinal),
// advancing once per camera sample, not frame-counter times spp.
// Halton bases 2/3 = pixel jitter, 5/7 = aperture. The first sample overrides
// pixel jitter with the center, but still samples the aperture at ordinal zero.
// Ray-buffer cameras bypass both. Pixel seeds are independent of batching.
VISRTX_DEVICE Ray makePrimaryRay(
    ScreenSample &ss, uint32_t sampleIdx, bool centerPixel = false)
{
  if (ss.frameData->camera.type == CameraType::RAY_BUFFER) {
    ss.screen = (vec2(ss.pixel) + 0.5f) * ss.frameData->fb.invSize;
    return rayBufferCreateRay(ss.frameData->camera, ss.pixel);
  }

  const uint32_t haltonIdx =
      sampleIdx + haltonPixelHash(ss.pixel.x, ss.pixel.y);
  const ::float4 r = halton4D(haltonIdx);
  ss.screen = (centerPixel ? vec2(ss.pixel.x + 0.5f, ss.pixel.y + 0.5f)
                           : vec2(ss.pixel.x + r.x, ss.pixel.y + r.y))
      * ss.frameData->fb.invSize;
  return cameraCreateRay(ss.frameData->camera, ss.screen, {r.z, r.w});
}

} // namespace visrtx
