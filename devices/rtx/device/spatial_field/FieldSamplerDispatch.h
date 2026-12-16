// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "gpu/volumeIntegrationDetail.h"
#include "spatial_field/NvdbRectilinearSamplerInline.h"
#include "spatial_field/NvdbRegularSamplerInline.h"
#include "spatial_field/StructuredRectilinearSamplerInline.h"
#include "spatial_field/StructuredRegularSamplerInline.h"

namespace visrtx {

// Select a typed sampler for an already resolved built-in spatial field.
template <typename Fn>
VISRTX_DEVICE void dispatchBuiltinFieldSampler(
    const SpatialFieldGPUData &field, Fn fn)
{
#define FIELD_CASE(ENTRY, TYPE, INIT)                                          \
  case SbtCallableEntryPoints::ENTRY: {                                        \
    SamplerStateBox<TYPE> box;                                                 \
    INIT(box.state, &field);                                                   \
    fn(box.state, field);                                                      \
    return;                                                                    \
  }
  switch (field.samplerCallableIndex) {
    FIELD_CASE(SpatialFieldSamplerRegular,
        StructuredRegularSamplerState,
        initStructuredRegularSampler);
    FIELD_CASE(SpatialFieldSamplerRectilinear,
        StructuredRectilinearSamplerState,
        initStructuredRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp4,
        NvdbRegularSamplerState<nanovdb::Fp4>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp8,
        NvdbRegularSamplerState<nanovdb::Fp8>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFp16,
        NvdbRegularSamplerState<nanovdb::Fp16>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFpN,
        NvdbRegularSamplerState<nanovdb::FpN>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbFloat,
        NvdbRegularSamplerState<float>,
        initNvdbSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp4,
        NvdbRectilinearSamplerState<nanovdb::Fp4>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp8,
        NvdbRectilinearSamplerState<nanovdb::Fp8>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFp16,
        NvdbRectilinearSamplerState<nanovdb::Fp16>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFpN,
        NvdbRectilinearSamplerState<nanovdb::FpN>,
        initNvdbRectilinearSampler);
    FIELD_CASE(SpatialFieldSamplerNvdbRectilinearFloat,
        NvdbRectilinearSamplerState<float>,
        initNvdbRectilinearSampler);
  default:
    return;
  }
#undef FIELD_CASE
}

} // namespace visrtx
