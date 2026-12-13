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

#include "AuthoredTangent.h"

#include <cuda_runtime.h>

#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_float4.hpp>

namespace {

bool reportCudaError(
    visrtx::Geometry *geometry, cudaError_t error, const char *operation)
{
  if (error == cudaSuccess)
    return false;

  geometry->reportMessage(ANARI_SEVERITY_ERROR,
      "CUDA error while staging authored tangents for geometry %p during %s: %s",
      geometry,
      operation,
      cudaGetErrorString(error));
  return true;
}

__global__ void padTangentsVec3ToVec4(
    glm::vec4 *dst, const glm::vec3 *src, unsigned int count)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  // No authored handedness in a VEC3 tangent; default the sign to +1.
  dst[i] = glm::vec4(src[i], 1.0f);
}

} // namespace

namespace visrtx {

void prepareTangentArray(Geometry *geometry,
    const helium::IntrusivePtr<Array1D> &tangents,
    DeviceBuffer &converted,
    const char *paramName)
{
  // Only the staging buffer is rebuilt here; the array member is left untouched
  // so it keeps faithfully reflecting the committed parameter.
  converted.reset();

  if (!tangents)
    return;

  const auto type = tangents->elementType();

  // Already in the internal layout: read zero-copy in gpuData().
  if (type == ANARI_FLOAT32_VEC4)
    return;

  // Spec-allowed VEC3 tangents: pad to vec4 with a default +1 handedness.
  if (type == ANARI_FLOAT32_VEC3) {
    const auto count = tangents->size();
    if (count == 0)
      return;
    converted.reserve(count * sizeof(glm::vec4));
    // On allocation (empty buffer) or conversion failure, leave 'converted'
    // empty; gpuData() then emits no tangents (resolveTangentPtr zero-copies
    // VEC4 only) rather than reading an uninitialized buffer.
    if (!converted)
      return;
    const auto n = static_cast<unsigned int>(count);
    padTangentsVec3ToVec4<<<(n + 63) / 64, 64>>>(converted.ptrAs<glm::vec4>(),
        tangents->beginAs<glm::vec3>(AddressSpace::GPU),
        n);
    if (reportCudaError(geometry,
            cudaGetLastError(),
            "launching tangent vec3->vec4 padding")
        || reportCudaError(
            geometry, cudaDeviceSynchronize(), "padding vec3 tangents to vec4"))
      converted.reset();
    return;
  }

  // Anything else (e.g. the FIXED16 variants) is advertised by the query
  // metadata but not yet handled here. Report it; gpuData() emits no tangents
  // rather than throwing on a VEC4 read of a non-VEC4 array.
  geometry->reportMessage(ANARI_SEVERITY_WARNING,
      "'%s' has unsupported element type '%s'; expected ANARI_FLOAT32_VEC3 or "
      "ANARI_FLOAT32_VEC4 -- ignoring tangents",
      paramName,
      anari::toString(type));
}

const glm::vec4 *resolveTangentPtr(
    const helium::IntrusivePtr<Array1D> &tangents,
    const DeviceBuffer &converted)
{
  if (converted)
    return converted.ptrAs<glm::vec4>();
  if (tangents && tangents->size() > 0
      && tangents->elementType() == ANARI_FLOAT32_VEC4)
    return tangents->beginAs<glm::vec4>(AddressSpace::GPU);
  return nullptr;
}

} // namespace visrtx
