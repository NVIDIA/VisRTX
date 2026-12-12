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

#include "gpu_decl.h"
#include "gpu_math.h"
#include "gpu_objects.h"
#include "pcg.h"
#include "samplerContracts.h"

#ifdef USE_MDL
#include <mi/neuraylib/target_code_types.h>
#include "libmdl/MDLBackendConfig.h"
#endif

// nanovdb
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/Math.h>
#include <nanovdb/math/SampleFromVoxels.h>

// cuda
#include <texture_types.h>

namespace visrtx {

enum NextRayFlags : uint32_t
{
  NEXT_RAY_NONE = 0u,
  NEXT_RAY_CONTINUES_THROUGH_SURFACE = 1u << 0
};

// Describes the next ray to be traced, as a result of the EvaluateNextRay call.
struct NextRay
{
  vec3 direction;
  vec3 contributionWeight;
  // Solid-angle pdf of `direction`, used for balance-heuristic environment MIS.
  // +inf marks a lobe whose env contribution the escape estimator owns outright
  // (primary ray, transmission); 0 marks a dead ray. Must equal the value the
  // material's EvaluatePdf callable returns for the same direction on the
  // reflection side, so NEE-side and escape-side MIS weights partition to 1.
  float pdf{INFINITY};
  uint32_t flags{NEXT_RAY_NONE};
};

// Optional Sobol overlay for EvaluateNextRay. First `n` uniforms come from
// u[0..n); the rest fall back to PCG. n==0 means all PCG; Interactive uses
// nullptr by default. Quality fills n=4 from Sobol dims 8–11 per surface
// vertex, with bounce/transparency reseeding. Categorical material decisions
// consume this same branch-dependent sequence, not a separate PCG stream.
// Initialize cursor=0. Non-null overlays require 0<=n<=4, 0<=cursor<=n;
// exhausted cursors saturate at n. Null overlays require cursor=0 and leave it
// unchanged. Invalid states abort/trap even with NDEBUG. PCG must be valid
// whenever a fallback draw is needed; supplied values never touch PCG.
struct NextRayQmc
{
  float u[4];
  int n;
};

VISRTX_DEVICE float nextRayUniform(
    RandState *rs, const NextRayQmc *qmc, int &cursor)
{
  if (qmc) {
    if (qmc->n < 0 || qmc->n > 4 || cursor < 0 || cursor > qmc->n)
      detail::samplerContractFailure();
    if (cursor < qmc->n)
      return qmc->u[cursor++];
  } else if (cursor != 0)
    detail::samplerContractFailure();
  return pcg_uniform(rs);
}

// MDL requests a fixed four-component sample; native PBR must keep its
// conditional cursor consumption instead of eagerly calling this helper.
VISRTX_DEVICE ::float4 materialUniform4(RandState &rs, const NextRayQmc *qmc)
{
  int cursor = 0;
  const float x = nextRayUniform(&rs, qmc, cursor);
  const float y = nextRayUniform(&rs, qmc, cursor);
  const float z = nextRayUniform(&rs, qmc, cursor);
  const float w = nextRayUniform(&rs, qmc, cursor);
  return {x, y, z, w};
}

// Matte
struct MatteShadingState
{
  vec3 baseColor;
  vec3 normal;
  float opacity;
};

// Physically Based
struct PhysicallyBasedShadingState
{
  vec3 baseColor;
  // The BSDF uses the view-adjusted normal (adjustNormalForView.h). The normal
  // AOV reports shadingNormal, before the view-dependent adjustment.
  vec3 viewAdjustedNormal;
  vec3 shadingNormal;
  float opacity;
  float metallic;
  float roughness;
  float transmission;
  // Refraction ratio n1/n2 from the incident side: init() stores 1/md->ior
  // for front-facing hits and md->ior for back-facing hits, so this can be
  // plugged directly into glm::refract and Schlick's F0 formula.
  float eta;
  vec3 emission;

  float occlusion;
  float specular;
  vec3 specularColor;
  float clearcoat;
  float clearcoatRoughness;
  vec3 viewAdjustedClearcoatNormal;
  float thickness;
  float attenuationDistance;
  vec3 attenuationColor;
  vec3 sheenColor;
  float sheenRoughness;
  float iridescence;
  float iridescenceIor;
  float iridescenceThickness;
};

#ifdef USE_MDL
// See
// https://raytracing-docs.nvidia.com/mdl/api/mi_neuray_example_execution_native.html
//  and
//  https://raytracing-docs.nvidia.com/mdl/api/mi_neuray_example_execution_ptx.html
struct MDLVolumeSceneData
{
  const visrtx::MDLVolumeFieldBinding *bindings;
  uint32_t count;
  visrtx::vec3 objectPosition;
};

struct TextureHandler : mi::neuraylib::Texture_handler_base
{
  const visrtx::FrameGPUData *fd;
  const visrtx::DeviceObjectIndex *samplers;
  unsigned int numSamplers;

  // adapt_normal (MDLTexture_ptx.cu) keeps the shading normal valid for the
  // viewer V, and records the first input as shadingNormal for the normal AOV.
  visrtx::vec3 V;
  visrtx::vec3 shadingNormal;
  bool normalAdapted;
  // Attribute0..3 xyz share state.text_coords, whose ABI requires float3
  // stride. Keep w and color separately, without retaining the shading hit.
  float attributeW[4];
  visrtx::vec4 attributeColor;
  unsigned int attributePresentMask;
  unsigned int attributeUniformMask;
  const visrtx::MDLSceneDataBinding *sceneData;
  unsigned int numSceneData;
  const visrtx::MDLSceneDataFloat *sceneDataFloat;
  const MDLVolumeSceneData *volumeSceneData;
};

using ShadingStateMaterial = mi::neuraylib::Shading_state_material;
using ResourceData = mi::neuraylib::Resource_data;

// 16-byte aligned: MDL's generated PTX writes textureResults with 16-byte
// vector stores (st.local.v4.f32). An under-aligned (8-byte) local instance
// makes those stores misaligned -> illegal __local__ access -> the render
// kernel faults and the frame's completion event never signals.
struct alignas(16) MDLShadingState
{
  const char *argBlock;

  ShadingStateMaterial state;
  TextureHandler textureHandler;
  ResourceData resData;

  // Sized to match the MDL backend's num_texture_spaces / num_texture_results
  // options — see libmdl/MDLBackendConfig.h. The two sides must agree because
  // MDL's generated PTX indexes these arrays directly.
  alignas(16) glm::vec4 textureResults[libmdl::kNumTextureResults];
  glm::vec3 textureCoords[libmdl::kNumTextureSpaces];
  glm::vec3 textureTangentsU[libmdl::kNumTextureSpaces];
  glm::vec3 textureTangentsV[libmdl::kNumTextureSpaces];

  bool isFrontFace;
};
#endif

struct MaterialShadingState
{
  unsigned int callableBaseIndex{~0u};

  union
  {
    MatteShadingState matte;
    PhysicallyBasedShadingState physicallyBased;
#ifdef USE_MDL
    MDLShadingState mdl;
#endif
  } data;

  VISRTX_DEVICE MaterialShadingState() = default;
};

// Structured Regular Sampler State
struct StructuredRegularSamplerState
{
  cudaTextureObject_t texObj;
  vec3 origin;
  vec3 invSpacing;
  vec3 offset;
  ivec3 dims; // voxel (texel) counts — drives the isosurface voxel-DDA
  SpatialFieldFilter filter;
};

// Structured Rectilinear Sampler State
struct StructuredRectilinearSamplerState
{
  cudaTextureObject_t texObj;
  vec3 dims;
  vec3 offset;
  cudaTextureObject_t axisLUT[3]; // object -> index (sampling)
  cudaTextureObject_t invAxisLUT[3]; // index -> object (isosurface voxel-DDA)
  vec3 axisBoundsMin;
  vec3 axisBoundsMax;
  vec3 invAvgVoxelSpacing;
  SpatialFieldFilter filter;
};

// NanoVDB Sampler States
template <typename T>
struct NvdbRegularSamplerState
{
  using GridType = nanovdb::Grid<nanovdb::NanoTree<T>>;
  // Purposefully use ReadAccessor<> as below instead of default
  // GridType::ReadAccessor. Keeps less cache state that we never hit anyway.
  using AccessorType = nanovdb::ReadAccessor<T, 0, -1, -1>;
  using NearestSamplerType = nanovdb::math::SampleFromVoxels<AccessorType, 0>;
  using LinearSamplerType = nanovdb::math::SampleFromVoxels<AccessorType, 1>;

  const GridType *grid;
  AccessorType accessor;
  union
  {
    NearestSamplerType nearestSampler;
    LinearSamplerType linearSampler;
  };
  nanovdb::Vec3f offsetDown;
  nanovdb::Vec3f offsetUp;
  nanovdb::Vec3f scale;
  nanovdb::Vec3f indexMin;
  nanovdb::Vec3f indexMax;
  nanovdb::Vec3f invTwoVoxelSize;
  SpatialFieldFilter filter;
};

// NanoVDB Rectilinear Sampler States
template <typename T>
struct NvdbRectilinearSamplerState
{
  using GridType = nanovdb::Grid<nanovdb::NanoTree<T>>;
  // Purposefully use ReadAccessor<> as below instead of default
  // GridType::ReadAccessor. Keeps less cache state that we never hit anyway.
  using AccessorType = nanovdb::ReadAccessor<T, 0, -1, -1>;
  using NearestSamplerType = nanovdb::math::SampleFromVoxels<AccessorType, 0>;
  using LinearSamplerType = nanovdb::math::SampleFromVoxels<AccessorType, 1>;

  const GridType *grid;
  AccessorType accessor;
  union
  {
    NearestSamplerType nearestSampler;
    LinearSamplerType linearSampler;
  };
  nanovdb::Vec3f offsetDown;
  nanovdb::Vec3f offsetUp;
  nanovdb::Vec3f scaleDown;
  nanovdb::Vec3f scaleUp;
  nanovdb::Vec3f indexMin;
  nanovdb::Vec3f indexMax;
  cudaTextureObject_t axisLUT[3];
  cudaTextureObject_t invAxisLUT[3]; // rect index -> uniform index (voxel-DDA)
  nanovdb::Vec3f invAvgVoxelSize;
  // Per-axis affine uniform-index -> world map (axis-aligned grids), so the
  // isosurface DDA can place voxel-boundary planes in object space.
  vec3 worldOrigin;
  vec3 worldVoxelStep;
  SpatialFieldFilter filter;
};

struct MdlVolumeSegmentSample
{
  glm::dvec3 emission{0.}; // integral along the whole flight
  float directionalBias{0.f}; // local to the accepted collision
};

struct VolumeSamplingState
{
  VISRTX_DEVICE VolumeSamplingState() {};

  union
  {
    StructuredRegularSamplerState structuredRegular;
    NvdbRegularSamplerState<nanovdb::Fp4> nvdbFp4;
    NvdbRegularSamplerState<nanovdb::Fp8> nvdbFp8;
    NvdbRegularSamplerState<nanovdb::Fp16> nvdbFp16;
    NvdbRegularSamplerState<nanovdb::FpN> nvdbFpN;
    NvdbRegularSamplerState<float> nvdbFloat;
    StructuredRectilinearSamplerState structuredRectilinear;
    NvdbRectilinearSamplerState<nanovdb::Fp4> nvdbRectilinearFp4;
    NvdbRectilinearSamplerState<nanovdb::Fp8> nvdbRectilinearFp8;
    NvdbRectilinearSamplerState<nanovdb::Fp16> nvdbRectilinearFp16;
    NvdbRectilinearSamplerState<nanovdb::FpN> nvdbRectilinearFpN;
    NvdbRectilinearSamplerState<float> nvdbRectilinearFloat;
    CustomFieldData custom; // For custom spatial fields
  };
};

// #endif

} // namespace visrtx
