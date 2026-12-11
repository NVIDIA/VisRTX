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

#include "gpu/gpu_math.h"
#include "gpu/gpu_objects.h"

namespace visrtx {

struct NvdbDomain
{
  const nanovdb::Map &map;
  const nanovdb::CoordBBox &indexBounds;
};

struct UniformGrid
{
  void init(ivec3 dims, box3 objectBounds);

  bool computeValueRanges(const SpatialFieldGPUData &sfgd,
      const NvdbDomain *regularNvdb = nullptr);

  // Return a conservative positive-density upper bound. Local ranges are
  // usable only when the baked cell partition matches object-space traversal.
  bool densityBounds(float &maximum, bool &local);
  bool hasLocalNvdbRanges() const
  {
    return m_densityRanges == DensityRanges::LocalNvdb;
  }

  void cleanup();
  UniformGridData gpuData() const;
  // Compute both per-cell min and max opacity over the TF in one scan. Min is
  // used as a constant lower bound for residual / decomposition tracking; max
  // is the Woodcock majorant.
  void computeOpacityBounds(CUstream stream,
      float2 *opacityBounds,
      cudaTextureObject_t cm,
      size_t cmSize,
      box1 cmRange = {0.f, 1.f}) const;

  size_t numCells() const;
  size_t numRanges() const;

  box1 *m_valueRanges = nullptr;
  ivec3 m_dims;
  ivec3 m_fieldDims;
  box3 m_objectBounds;

 private:
  enum class DensityRanges
  {
    Unavailable,
    Local,
    LocalNvdb,
    Global
  };
  DensityRanges m_densityRanges{DensityRanges::Unavailable};
  float m_densityMax{-1.f}; // lazily reduced once per field bake
};

} // namespace visrtx
