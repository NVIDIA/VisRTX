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
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/transform_reduce.h>
#include <limits>

// Thrust can bring in the Windows OPAQUE macro, which clashes with AlphaMode.
#ifdef OPAQUE
#undef OPAQUE
#endif

#include "UniformGrid.h"
#include "UniformGridAccessors.h"
#include "gpu/gpu_math.h"
#include "gpu/gpu_objects.h"
#include "gpu/nvdbTraversal.h"

namespace visrtx {

namespace {

// CUB in CUDA 12.4 queries the reduction operator's return type on the host.
struct UnionValueRanges
{
  VISRTX_HOST_DEVICE box1 operator()(box1 a, box1 b) const;
};

VISRTX_HOST_DEVICE box1 UnionValueRanges::operator()(box1 a, box1 b) const
{
  return box1{fminf(a.lower, b.lower), fmaxf(a.upper, b.upper)};
}

} // namespace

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

// Only publish index bins as object-space bins when the sampler's *float*
// inverse map agrees with the traversal box. A positive diagonal affine map's
// discrepancy from iMin + u*N is linear, so its extrema are at the two ends.
// Reflections, shears, rotations and coarse float coordinates take the global
// union. Ray-dependent errors are separately bounded by nvdbRayFitsApron.
static bool nvdbBinsAligned(const NvdbDomain &grid, box3 bounds)
{
  const auto &map = grid.map;
  const auto &bbox = grid.indexBounds;
  constexpr double eps = std::numeric_limits<float>::epsilon();
  for (int i = 0; i < 3; ++i) {
    const double inv = map.mInvMatF[4 * i];
    for (int j = 0; j < 3; ++j)
      if (j != i && map.mInvMatF[3 * i + j] != 0.f)
        return false;
    if (!(inv > 0.) || !std::isnormal(map.mInvMatF[4 * i]))
      return false;
    const double lo = bounds.lower[i], hi = bounds.upper[i];
    const double n = double(bbox.max()[i]) - bbox.min()[i] + 1.;
    const double t = map.mVecF[i];
    const double mismatch = std::max(std::abs((lo - t) * inv - bbox.min()[i]),
        std::abs((hi - t) * inv - (double(bbox.max()[i]) + 1.)));
    // Error budget in voxels. For a diagonal map, float worldToIndexF
    // subtracts and multiplies; centering subtracts, scales and adds the
    // index origin (including the rounded node scale). The old 16-epsilon
    // envelope covers these operations and world-coordinate rounding.
    const double worldMagnitude =
        std::max(std::abs(lo), std::abs(hi)) + std::abs(t);
    if (worldMagnitude > std::numeric_limits<float>::max())
      return false; // subtraction before applying the float inverse may
                    // overflow
    const double magnitude =
        1. + n + std::abs(double(bbox.min()[i])) + worldMagnitude * inv;
    const double ftz = std::numeric_limits<float>::min() * (1. + inv);
    const double roundoff = 16. * (eps * magnitude + ftz);
    if (!(hi > lo && mismatch + roundoff < .25))
      return false;
  }
  return true;
}

template <typename VoxelAccessor, bool regularNvdb = false>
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
  ivec3 voxelLo, voxelHi;
  if constexpr (regularNvdb) {
    // Same normalized partition as GridTraversal, not fixed 8-voxel bricks.
    // Cell samples live at i+.5; node samples span [0,N-1]. Enclose both
    // nearest and linear stencils, allowing half a voxel for the alignment
    // test above, then apply the sampler's boundary clamp. Accessor adds the
    // signed bbox origin and returns background for absent voxels.
    const bool cell = sfgd->data.nvdbRegular.cellCentered;
    for (int a = 0; a < 3; ++a) {
      const int span = cell ? fieldDims[a] : fieldDims[a] - 1;
      const double step = double(span) / mcDims[a];
      const double shift = cell ? -.5 : 0.;
      voxelLo[a] = glm::max(0, int(floor(mcID[a] * step + (shift - .5))));
      voxelHi[a] = glm::min(
          fieldDims[a] - 1, int(ceil((mcID[a] + 1) * step + (shift + .5))));
    }
  } else {
    const vec3 normLo = vec3(mcID) / vec3(mcDims);
    const vec3 normHi = vec3(mcID + ivec3(1)) / vec3(mcDims);
    voxelLo = glm::max(
        ivec3(0), ivec3(glm::floor(normLo * vec3(fieldDims))) - ivec3(1));
    voxelHi = glm::min(
        fieldDims - ivec3(1), ivec3(glm::ceil(normHi * vec3(fieldDims))));
  }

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

  if constexpr (regularNvdb) {
    if (lo < hi
        && sfgd->data.nvdbRegular.filter == SpatialFieldFilter::Linear) {
      // Three nested float lerps (including signed data). Relax the extrema,
      // not the density itself. Exactly constant / empty cells stay exact.
      const float margin = 16.f
          * fmaxf(std::numeric_limits<float>::min(),
              std::numeric_limits<float>::epsilon()
                  * fmaxf(fabsf(lo), fabsf(hi)));
      const float largest = std::numeric_limits<float>::max();
      lo = fmaxf(-largest, lo - margin);
      hi = fminf(largest, hi + margin);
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

size_t UniformGrid::numRanges() const
{
  return numCells() + size_t(hasLocalNvdbRanges());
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
  // Reserve one extra range for local NanoVDB rays that fail the probe bound.
  cudaMalloc(&m_valueRanges, (n + 1) * sizeof(box1));
}

bool UniformGrid::computeValueRanges(
    const SpatialFieldGPUData &sfgd, const NvdbDomain *regularNvdb)
{
  m_densityRanges = DensityRanges::Unavailable;
  m_densityMax = -1.f;
  if (!m_valueRanges)
    return false;
  size_t numMCs = numCells();
  size_t numThreads = 1024;

  // Temporary device upload — we don't have access to the framedata store
  SpatialFieldGPUData *sfgdDevice = {};
  if (cudaMalloc(&sfgdDevice, sizeof(sfgd)) != cudaSuccess)
    return false;
  if (cudaMemcpy(sfgdDevice, &sfgd, sizeof(sfgd), cudaMemcpyHostToDevice)
      != cudaSuccess) {
    cudaFree(sfgdDevice);
    return false;
  }

#define LAUNCH_BUILD_GRID(...)                                                 \
  computeValueRangesGPU<__VA_ARGS__>                                           \
      <<<iDivUp(numMCs, numThreads), numThreads>>>(                            \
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
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp4>, true);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp8:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp8>, true);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp16:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::Fp16>, true);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFpN:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<nanovdb::FpN>, true);
    break;
  case SbtCallableEntryPoints::SpatialFieldSamplerNvdbFloat:
    LAUNCH_BUILD_GRID(NvdbSpatialFieldAccessor<float>, true);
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
  if (cudaFree(sfgdDevice) != cudaSuccess || launch != cudaSuccess)
    return false;
  if (regularNvdb && ranges != DensityRanges::Unavailable) {
    const bool local = nvdbBinsAligned(*regularNvdb, m_objectBounds);
    // Reduce once for all consumers (physical density, TF, iso). Publish
    // the union alongside safe bins or in their place for an unsafe map.
    try {
      const box1 whole = thrust::reduce(thrust::device,
          m_valueRanges,
          m_valueRanges + numMCs,
          box1{},
          UnionValueRanges{});
      if (cudaMemcpy(m_valueRanges + (local ? numMCs : 0),
              &whole,
              sizeof(whole),
              cudaMemcpyHostToDevice)
          != cudaSuccess)
        return false;
      if (local)
        ranges = DensityRanges::LocalNvdb;
      else
        m_dims = ivec3(1);
      m_densityMax = std::max(0.f, whole.upper);
    } catch (const std::exception &) {
      return false;
    }
  }
  m_densityRanges = ranges;
  return ranges != DensityRanges::Unavailable;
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
            return isnan(b.upper) ? std::numeric_limits<float>::infinity()
                                  : fmaxf(0.f, b.upper);
          },
          0.f,
          thrust::maximum<float>());
    } catch (const std::exception &) {
      return false;
    }
  }
  maximum = m_densityMax;
  local = m_densityRanges == DensityRanges::Local || hasLocalNvdbRanges();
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
  grid.nvdbUnionCell = hasLocalNvdbRanges() ? numCells() : 0;
  if (grid.nvdbUnionCell)
    grid.nvdbFastRayLimit = nvdbFastRayLimit(grid);
  return grid;
}

void UniformGrid::computeOpacityBounds(CUstream stream,
    float2 *opacityBounds,
    cudaTextureObject_t cm,
    size_t cmSize,
    box1 cmRange) const
{
  size_t n = numRanges();
  size_t numThreads = 1024;
  computeOpacityBoundsGPU<<<iDivUp(n, numThreads), numThreads, 0, stream>>>(
      opacityBounds, m_valueRanges, cm, n, cmSize, cmRange);
}

} // namespace visrtx
