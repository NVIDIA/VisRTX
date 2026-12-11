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

#include "NvdbRegularField.h"
#include "gpu/gpu_decl.h"
#include "gpu/shadingState.h"

// anari
#include <anari/anari_cpp/Traits.h>
#include "utility/AnariTypeHelpers.h"

// nanovdb
#include <nanovdb/NanoVDB.h>

// glm
#include <glm/ext/vector_float3.hpp>
#include <glm/gtx/component_wise.hpp>
#include <cstring>

namespace visrtx {

// NvdbRegularField definitions /////////////////////////////////////////

NvdbRegularField::NvdbRegularField(DeviceGlobalState *d)
    : SpatialField(d), m_data(this)
{}

NvdbRegularField::~NvdbRegularField()
{
  cleanup();
}

void NvdbRegularField::commitParameters()
{
  m_filter = getParamString("filter", "linear");
  m_data = getParamObject<Array1D>("data");

  auto dataCentering = getParamString("dataCentering", "cell");
  m_cellCentered = (dataCentering == "cell");

  // ROI in object space (default: full range)
  m_roi = getParam<box3>("roi",
      box3(vec3(std::numeric_limits<float>::lowest()),
          vec3(std::numeric_limits<float>::max())));
}

void NvdbRegularField::finalize()
{
  cleanup();

  if (!m_data) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "missing required parameter 'data' on NanoVDB regular spatial field");
    return;
  }

  ANARIDataType format = m_data->elementType();
  if (format != ANARI_UINT8) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "invalid data array type encountered "
        "in NanoVDB spatial field(%s)",
        anari::toString(format));
    return;
  }

  const auto *bytes = static_cast<const std::byte *>(m_data->begin());
  const bool host = bytes != nullptr;
  if (!host)
    bytes = static_cast<const std::byte *>(m_data->begin(AddressSpace::GPU));
  auto readMetadata = [&](void *dst, size_t offset, size_t size) {
    if (host) {
      std::memcpy(dst, bytes + offset, size);
      return true;
    }
    return cudaMemcpy(dst, bytes + offset, size, cudaMemcpyDeviceToHost)
        == cudaSuccess;
  };
  struct Header
  {
    nanovdb::GridData grid;
    nanovdb::TreeData tree;
  } header;
  static_assert(offsetof(Header, tree) == sizeof(nanovdb::GridData));
  const auto &grid = header.grid;
  if (!bytes || m_data->size() < sizeof(nanovdb::GridMetaData)
      || !readMetadata(&header, 0, sizeof(header)) || !grid.isValid()
      || grid.mGridSize > m_data->size()
      || grid.mGridSize < sizeof(nanovdb::GridMetaData)) {
    reportMessage(
        ANARI_SEVERITY_WARNING, "invalid NanoVDB grid data in spatial field");
    return;
  }

  if (grid.mGridCount != 1) {
    reportMessage(ANARI_SEVERITY_WARNING,
        "VisRTX NanoVDB support's a single grid per file");
    return;
  }

  // The root offset is relative to the tree and need not follow it directly.
  const auto root = header.tree.mNodeOffset[3];
  nanovdb::CoordBBox bbox;
  if (root < int64_t(sizeof(nanovdb::TreeData))
      || root % NANOVDB_DATA_ALIGNMENT != 0
      || uint64_t(root) > grid.mGridSize - sizeof(nanovdb::GridData)
              - sizeof(bbox) - sizeof(uint32_t)
      || !readMetadata(&bbox, sizeof(nanovdb::GridData) + root, sizeof(bbox))) {
    reportMessage(ANARI_SEVERITY_WARNING, "invalid NanoVDB root offset");
    return;
  }
  for (int i = 0; i < 3; ++i) {
    // The sampler clamps to float endpoints before converting to integer
    // voxel coordinates. Reject endpoints which round outside the baked box.
    if (bbox.min()[i] > bbox.max()[i]
        || double(float(bbox.min()[i])) < bbox.min()[i]
        || double(float(bbox.max()[i])) > bbox.max()[i]
        || int64_t(bbox.max()[i]) - bbox.min()[i] + 1
            > INT_MAX - MACROCELL_SIZE) {
      reportMessage(
          ANARI_SEVERITY_WARNING, "unrepresentable NanoVDB index bounds");
      return;
    }
  }
  const bool misaligned = !nanovdb::isAligned(bytes);
  if (host || misaligned
      || getPointerAddressSpace(bytes) == AddressSpace::FOREIGN) {
    if (m_deviceBuffer.tryReserve(grid.mGridSize) != cudaSuccess
        || cudaMemcpy(m_deviceBuffer.ptr(), bytes, grid.mGridSize,
               host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice)
            != cudaSuccess) {
      reportMessage(ANARI_SEVERITY_WARNING, "could not copy NanoVDB grid");
      return;
    }
    m_gridData = m_deviceBuffer.ptr();
    if (!host)
      reportMessage(ANARI_SEVERITY_PERFORMANCE_WARNING,
          "created an additional %zu-byte GPU copy of the NanoVDB grid because "
          "%s. For zero-copy input, align the start of the array subrange to "
          "%d bytes on the rendering GPU.",
          size_t(grid.mGridSize),
          misaligned ? "the CUDA input is misaligned"
                     : "the CUDA input is on another GPU",
          NANOVDB_DATA_ALIGNMENT);
  } else {
    m_deviceBuffer.reset();
    m_gridData = bytes;
  }
  m_gridType = grid.mGridType;

  auto boundsMin = grid.mWorldBBox.min();
  auto boundsMax = grid.mWorldBBox.max();
  m_bounds = box3(glm::vec3(boundsMin[0], boundsMin[1], boundsMin[2]),
      glm::vec3(boundsMax[0], boundsMax[1], boundsMax[2]));
  // NanoVDB can store map(1,1,1)-map(0,0,0) as voxelSize: components
  // need not be lengths on reflected/rotated grids. Use the three affine
  // voxel edge lengths so a valid global fallback can still be marched.
  for (int i = 0; i < 3; ++i) {
    nanovdb::Vec3d axis(0.);
    axis[i] = 1.;
    m_voxelSize[i] = float(grid.mMap.applyJacobian(axis).length());
  }

  buildGrid({grid.mMap, bbox});
  if (isValid())
    upload();
  else
    reportMessage(
        ANARI_SEVERITY_WARNING, "could not bake NanoVDB field ranges");
}

bool NvdbRegularField::isValid() const
{
  return m_uniformGrid.m_valueRanges != nullptr;
}

box3 NvdbRegularField::bounds() const
{
  return m_bounds;
}

float NvdbRegularField::stepSize() const
{
  return glm::compMin(m_voxelSize) / 2.0f;
}

SpatialFieldGPUData NvdbRegularField::gpuData() const
{
  SpatialFieldGPUData sf;

  // Map grid type to callable index
  auto gridType = m_gridType;
  switch (gridType) {
  case nanovdb::GridType::Fp4:
    sf.samplerCallableIndex =
        SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp4;
    break;
  case nanovdb::GridType::Fp8:
    sf.samplerCallableIndex =
        SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp8;
    break;
  case nanovdb::GridType::Fp16:
    sf.samplerCallableIndex =
        SbtCallableEntryPoints::SpatialFieldSamplerNvdbFp16;
    break;
  case nanovdb::GridType::FpN:
    sf.samplerCallableIndex =
        SbtCallableEntryPoints::SpatialFieldSamplerNvdbFpN;
    break;
  case nanovdb::GridType::Float:
    sf.samplerCallableIndex =
        SbtCallableEntryPoints::SpatialFieldSamplerNvdbFloat;
    break;
  default:
    sf.samplerCallableIndex = SbtCallableEntryPoints::Invalid;
    break;
  }

  sf.data.nvdbRegular.gridData = m_gridData;
  sf.data.nvdbRegular.gridType = gridType;
  sf.data.nvdbRegular.cellCentered = m_cellCentered;
  sf.data.nvdbRegular.filter = (m_filter == "nearest")
      ? SpatialFieldFilter::Nearest
      : SpatialFieldFilter::Linear;
  // Degenerate axis (zero voxel size) collapses the central-difference
  // gradient on that axis; emit 0 instead of +inf so downstream normals
  // stay finite rather than NaN-propagating into the framebuffer.
  auto safeInvTwo = [](float v) { return v > 0.0f ? 1.0f / (2.0f * v) : 0.0f; };
  sf.data.nvdbRegular.invTwoVoxelSize = vec3(safeInvTwo(m_voxelSize.x),
      safeInvTwo(m_voxelSize.y),
      safeInvTwo(m_voxelSize.z));

  sf.grid = m_uniformGrid.gpuData();

  sf.roi.lower = m_roi.lower;
  sf.roi.upper = m_roi.upper;

  return sf;
}

void NvdbRegularField::cleanup()
{
  m_gridData = nullptr;
  m_uniformGrid.cleanup();
}

void NvdbRegularField::buildGrid(const NvdbDomain &domain)
{
  auto gridSize = domain.indexBounds.dim();
  // Bound the product before UniformGrid multiplies dimensions for the
  // allocation and the one-dimensional CUDA launch (1024 ranges/block,
  // including the whole-field union).
  uint64_t cells = 1;
  for (int i = 0; i < 3; ++i) {
    const auto n = iDivUp(gridSize[i], MACROCELL_SIZE);
    if (cells > (uint64_t(INT_MAX) * 1024 - 1) / n)
      return;
    cells *= n;
  }
  m_uniformGrid.init(ivec3(gridSize[0], gridSize[1], gridSize[2]), m_bounds);
  if (!m_uniformGrid.computeValueRanges(gpuData(), &domain))
    m_uniformGrid.cleanup();
}

} // namespace visrtx
