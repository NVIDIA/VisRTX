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

#include <cuda_runtime_api.h>
#include <limits>
#include <thrust/transform_reduce.h>
#include <thrust/execution_policy.h>
#include "UniformGrid.h"
#include "UniformGridAccessors.h"
#include "gpu/gpu_math.h"
#include "gpu/gpu_objects.h"

namespace visrtx {

// Defined in UniformGridCustom.cu (a separate TU so it can include the custom
// sampler dispatch header). Default stream; the cudaFree below synchronizes.
bool hasConservativeCustomValueRanges();
void launchCustomValueRanges(box1 *valueRanges,
    ivec3 mcDims,
    box3 objectBounds,
    const SpatialFieldGPUData *dSfgd,
    cudaStream_t stream);

__global__ void computeOpacityBoundsGPU(float2 *opacityBounds,
    const box1 *valueRanges,
    cudaTextureObject_t colorMap,
    size_t numMCs,
    size_t numColors,
    box1 xfRange)
{
  size_t threadID = blockIdx.x * size_t(blockDim.x) + threadIdx.x;

  if (threadID >= numMCs)
    return;

  box1 valueRange = valueRanges[threadID];

  if (valueRange.upper < valueRange.lower) {
    opacityBounds[threadID] = float2{0.f, 0.f};
    return;
  }

  const float xfRangeSize = xfRange.upper - xfRange.lower;
  if (xfRangeSize <= 0.f) {
    opacityBounds[threadID] = float2{0.f, 0.f};
    return;
  }

  const float normalizedLo = (valueRange.lower - xfRange.lower) / xfRangeSize;
  const float normalizedHi = (valueRange.upper - xfRange.lower) / xfRangeSize;

  // Tight texel range under linear filtering: any sample t ∈ [Lo, Hi] blends
  // texels floor(t·N − 0.5) .. ceil(t·N − 0.5).
  const float N = float(numColors);
  const int lo =
      glm::clamp(int(::floorf(normalizedLo * N - 0.5f)), 0, int(numColors - 1));
  const int hi =
      glm::clamp(int(::ceilf(normalizedHi * N - 0.5f)), 0, int(numColors - 1));
  float minOpacity = 1.f;
  float maxOpacity = 0.f;
  for (int i = lo; i <= hi; ++i) {
    // Sample at the texel center: linear filter weight is 1.0 on texel i.
    float a = tex1D<::float4>(colorMap, (i + 0.5f) / N).w;
    minOpacity = fminf(minOpacity, a);
    maxOpacity = fmaxf(maxOpacity, a);
  }

  opacityBounds[threadID] = float2{minOpacity, maxOpacity};
}

template <typename VoxelAccessor>
__global__ void computeValueRangesGPU(box1 *valueRanges,
    ivec3 mcDims,
    ivec3 fieldDims,
    const SpatialFieldGPUData *sfgd)
{
  VoxelAccessor accessor(*sfgd);

  size_t threadID = blockIdx.x * size_t(blockDim.x) + threadIdx.x;

  size_t numMCs = size_t(mcDims.x) * mcDims.y * mcDims.z;

  if (threadID >= numMCs)
    return;

  ivec3 mcID(threadID % mcDims.x,
      threadID / mcDims.x % mcDims.y,
      threadID / (size_t(mcDims.x) * mcDims.y));

  // Field voxel range covered by this macrocell, with 1-voxel margin
  // to account for trilinear interpolation across macrocell boundaries
  const vec3 normLo = vec3(mcID) / vec3(mcDims);
  const vec3 normHi = vec3(mcID + ivec3(1)) / vec3(mcDims);
  const ivec3 voxelLo = glm::max(
      ivec3(0), ivec3(glm::floor(normLo * vec3(fieldDims))) - ivec3(1));
  const ivec3 voxelHi = glm::min(
      fieldDims - ivec3(1), ivec3(glm::ceil(normHi * vec3(fieldDims))));

  float lo = std::numeric_limits<float>::infinity();
  float hi = -std::numeric_limits<float>::infinity();

  for (int iz = voxelLo.z; iz <= voxelHi.z; ++iz) {
    for (int iy = voxelLo.y; iy <= voxelHi.y; ++iy) {
      for (int ix = voxelLo.x; ix <= voxelHi.x; ++ix) {
        float val = accessor(ix, iy, iz);
        if (!isnan(val) && !isinf(val)) {
          lo = fminf(lo, val);
          hi = fmaxf(hi, val);
        }
      }
    }
  }

  if (lo <= hi) {
    valueRanges[threadID].lower = lo;
    valueRanges[threadID].upper = hi;
  } else {
    valueRanges[threadID].lower = std::numeric_limits<float>::infinity();
    valueRanges[threadID].upper = -std::numeric_limits<float>::infinity();
  }
}

size_t UniformGrid::numCells() const
{
  return m_dims.x * size_t(m_dims.y) * m_dims.z;
}

void UniformGrid::init(ivec3 dims, box3 objectBounds)
{
  m_fieldDims = dims;
  m_dims = ivec3(iDivUp(dims.x, MACROCELL_SIZE),
      iDivUp(dims.y, MACROCELL_SIZE),
      iDivUp(dims.z, MACROCELL_SIZE));
  m_objectBounds = objectBounds;

  size_t n = numCells();

  cleanup();
  cudaMalloc(&m_valueRanges, n * sizeof(box1));
}

void UniformGrid::computeValueRanges(const SpatialFieldGPUData &sfgd)
{
  m_densityRanges = DensityRanges::Unavailable;
  m_densityMax = -1.f;
  if (!m_valueRanges)
    return;
  size_t numMCs = numCells();
  size_t numThreads = 1024;

  // Temporary device upload — we don't have access to the framedata store
  SpatialFieldGPUData *sfgdDevice = {};
  if (cudaMalloc(&sfgdDevice, sizeof(sfgd)) != cudaSuccess)
    return;
  if (cudaMemcpy(sfgdDevice, &sfgd, sizeof(sfgd), cudaMemcpyHostToDevice)
      != cudaSuccess) {
    cudaFree(sfgdDevice);
    return;
  }

#define LAUNCH_BUILD_GRID(Accessor)                                            \
  computeValueRangesGPU<Accessor><<<iDivUp(numMCs, numThreads), numThreads>>>( \
      m_valueRanges, m_dims, m_fieldDims, sfgdDevice)

  // Index-space voxel bins do not in general coincide with object-space
  // macrocells for rectilinear or transformed NanoVDB grids. Their union is
  // nevertheless conservative. Do not use a per-index-bin max there.
  DensityRanges ranges = DensityRanges::Global;
  switch (sfgd.samplerCallableIndex) {
  case SbtCallableEntryPoints::SpatialFieldSamplerRegular:
    ranges = DensityRanges::Local;
    LAUNCH_BUILD_GRID(SpatialFieldAccessor<cudaTextureObject_t>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp4:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp4>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp8:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp8>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp16:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp16>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFpN:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::FpN>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFloat:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<float>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerRectilinear:
    LAUNCH_BUILD_GRID(StructuredRectilinearAccessor);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbRectilinearFp4:
    LAUNCH_BUILD_GRID(NvdbRectilinearSpatialFieldAccessor<nanovdb::Fp4>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbRectilinearFp8:
    LAUNCH_BUILD_GRID(NvdbRectilinearSpatialFieldAccessor<nanovdb::Fp8>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbRectilinearFp16:
    LAUNCH_BUILD_GRID(NvdbRectilinearSpatialFieldAccessor<nanovdb::Fp16>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbRectilinearFpN:
    LAUNCH_BUILD_GRID(NvdbRectilinearSpatialFieldAccessor<nanovdb::FpN>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbRectilinearFloat:
    LAUNCH_BUILD_GRID(NvdbRectilinearSpatialFieldAccessor<float>);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerCustom:
    ranges = hasConservativeCustomValueRanges() ? DensityRanges::Local
                                                : DensityRanges::Unavailable;
    launchCustomValueRanges(
        m_valueRanges, m_dims, m_objectBounds, sfgdDevice, /*stream=*/0);
    break;
  default:
    ranges = DensityRanges::Unavailable;
    break;
  }

#undef LAUNCH_BUILD_GRID

  const auto launch = cudaGetLastError();
  if (cudaFree(sfgdDevice) == cudaSuccess && launch == cudaSuccess)
    m_densityRanges = ranges;
}

bool UniformGrid::densityBounds(float &maximum, bool &local)
{
  if (!m_valueRanges || m_densityRanges == DensityRanges::Unavailable)
    return false;
  if (m_densityMax < 0.f) {
    try {
      m_densityMax = thrust::transform_reduce(
          thrust::device,
          m_valueRanges,
          m_valueRanges + numCells(),
          [] __device__(const box1 &b) -> float {
            // Empty cells have upper=-inf. Reject NaN or unbounded maxima.
            return isnan(b.upper) ? INFINITY : fmaxf(0.f, b.upper);
          },
          0.f,
          thrust::maximum<float>());
    } catch (const std::exception &) {
      return false;
    }
  }
  maximum = m_densityMax;
  local = m_densityRanges == DensityRanges::Local;
  return std::isfinite(maximum);
}

void UniformGrid::cleanup()
{
  cudaFree(m_valueRanges);

  m_valueRanges = nullptr;
  m_densityRanges = DensityRanges::Unavailable;
  m_densityMax = -1.f;
}

UniformGridData UniformGrid::gpuData() const
{
  UniformGridData grid;
  grid.dims = m_dims;
  grid.objectBounds = m_objectBounds;
  grid.valueRanges = m_valueRanges;
  return grid;
}

void UniformGrid::computeOpacityBounds(CUstream stream,
    float2 *opacityBounds,
    cudaTextureObject_t cm,
    size_t cmSize,
    box1 cmRange) const
{
  size_t n = numCells();
  size_t numThreads = 1024;
  computeOpacityBoundsGPU<<<iDivUp(n, numThreads), numThreads, 0, stream>>>(
      opacityBounds, m_valueRanges, cm, n, cmSize, cmRange);
}

} // namespace visrtx
