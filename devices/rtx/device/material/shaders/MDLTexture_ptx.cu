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

#include "MDLTexture.cuh"
#include "gpu/adjustNormalForView.h"
#include "gpu/evalMaterialParameters.h"
#include "gpu/gpu_decl.h"
#include "gpu/gpu_objects.h"
#include "mi/neuraylib/target_code_types.h"

#include <texture_types.h>
#include <vector_functions.h>
#include <vector_types.h>

#include <mi/mdl/mdl_stdlib_types.h>

VISRTX_DEVICE bool handleWrapping(float &coord,
    float invDim,
    mi::neuraylib::Tex_wrap_mode wrapMode,
    const float cropVals[2])
{
  if (wrapMode == mi::neuraylib::TEX_WRAP_REPEAT)
    coord = coord - floorf(coord);
  else {
    if ((wrapMode) == mi::neuraylib::TEX_WRAP_CLIP
        && (coord < 0.0f || coord >= 1.0f)) {
      return false;
    } else if ((wrapMode) == mi::neuraylib::TEX_WRAP_MIRRORED_REPEAT) {
      float floored_val = floorf(coord);
      if ((int(floored_val) & 1) != 0)
        coord = 1.0f - (coord - floored_val);
      else
        coord = coord - floored_val;
    }
    float inv_hdim = 0.5f * (invDim);
    coord = fminf(fmaxf(coord, inv_hdim), 1.f - inv_hdim);
  }
  coord = coord * ((cropVals)[1] - (cropVals)[0]) + (cropVals)[0];

  return true;
}

#ifdef USE_SMOOTHERSTEP_FILTER
// Modify texture coordinates to get better texture filtering,
// see http://www.iquilezles.org/www/articles/texture/texture.htm
#define APPLY_SMOOTHERSTEP_FILTER()                                            \
  do {                                                                         \
    u = u * tex.size.x + 0.5f;                                                 \
    v = v * tex.size.y + 0.5f;                                                 \
                                                                               \
    float u_i = floorf(u), v_i = floorf(v);                                    \
    float u_f = u - u_i;                                                       \
    float v_f = v - v_i;                                                       \
    u_f = u_f * u_f * u_f * (u_f * (u_f * 6.f - 15.f) + 10.f);                 \
    v_f = v_f * v_f * v_f * (v_f * (v_f * 6.f - 15.f) + 10.f);                 \
    u = u_i + u_f;                                                             \
    v = v_i + v_f;                                                             \
                                                                               \
    u = (u - 0.5f) * tex.inv_size.x;                                           \
    v = (v - 0.5f) * tex.inv_size.y;                                           \
  } while (0)
#else
#define APPLY_SMOOTHERSTEP_FILTER()
#endif

namespace visrtx {

// Helpers

using Size = unsigned long long;

template <typename T, Size SIZE, Size... Indices>
VISRTX_DEVICE void _storeResult(
    T (&res)[SIZE], std::integer_sequence<Size, Indices...> indices, T v)
{
  ((res[Indices] = v), ...);
}

template <typename T, Size SIZE>
VISRTX_DEVICE void storeResult(T (&res)[SIZE], T v)
{
  _storeResult(res, std::make_integer_sequence<Size, SIZE>{}, v);
}

template <typename T, Size SIZE, typename Vec>
VISRTX_DEVICE void storeResult(T (&res)[SIZE], Vec vec)
{
  res[0] = vec.x;
  if constexpr (SIZE > 1)
    res[1] = vec.y;
  if constexpr (SIZE > 2)
    res[2] = vec.z;
  if constexpr (SIZE > 3)
    res[3] = vec.w;
}

template <typename T, Size SIZE, Size... Indices, typename... Vs>
VISRTX_DEVICE void _storeResult(
    T (&res)[SIZE], std::integer_sequence<Size, Indices...> indices, Vs &&...vs)
{
  ((res[Indices] = vs), ...);
}

template <typename T, Size SIZE, typename... Vs>
VISRTX_DEVICE void storeResult(T (&res)[SIZE], Vs &&...vs)
{
  static_assert(
      SIZE == sizeof...(Vs), "Not the right number of values to unpack");
  _storeResult(
      res, std::make_integer_sequence<Size, SIZE>{}, std::forward<Vs>(vs)...);
}

// MDL texture indices address the live argument/resource table, not the
// global sampler registry. Index zero and empty slots are invalid resources.
VISRTX_DEVICE const SamplerGPUData *textureSampler(
    const TextureHandler &handler, mi::Uint32 index)
{
  if (!index || index > handler.numSamplers)
    return nullptr;
  const auto slot = handler.samplers[index - 1];
  return slot < 0 ? nullptr : &getSamplerData(*handler.fd, slot);
}

// Sampler invSize helpers — the MDL texture dimensionality may not match the
// actual ANARI sampler type (e.g. image1D bound to a texture_2d parameter).
// Reading the wrong union member would hit uninitialized memory.

VISRTX_DEVICE vec2 getInvSize2D(const SamplerGPUData &s)
{
  switch (s.type) {
  case SamplerType::TEXTURE1D:
    return vec2(s.image1D.invSize, 0.f);
  case SamplerType::TEXTURE2D:
    return s.image2D.invSize;
  case SamplerType::TEXTURE3D:
    return vec2(s.image3D.invSize);
  default:
    return vec2(0.f);
  }
}

VISRTX_DEVICE vec3 getInvSize3D(const SamplerGPUData &s)
{
  switch (s.type) {
  case SamplerType::TEXTURE1D:
    return vec3(s.image1D.invSize, 0.f, 0.f);
  case SamplerType::TEXTURE2D:
    return vec3(s.image2D.invSize, 0.f);
  case SamplerType::TEXTURE3D:
    return s.image3D.invSize;
  default:
    return vec3(0.f);
  }
}

// 2D lookup

VISRTX_CALLABLE void tex_lookup_float4_2d(float (&result)[4],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    float const coord[2],
    mi::neuraylib::Tex_wrap_mode wrapU,
    mi::neuraylib::Tex_wrap_mode wrapV,
    float const cropU[2],
    float const cropV[2],
    float frame)
{
  vec4 sample(0.0f);
  const auto *sampler = textureSampler(*textureHandler, textureIdx);
  if (sampler && sampler->type != SamplerType::SPATIAL_FIELD) {
    const auto &samplerData = *sampler;
    auto invSize = getInvSize2D(samplerData);
    ::float2 coords = {coord[0], coord[1]};

    if (handleWrapping(coords.x, invSize.x, wrapU, cropU)
        && handleWrapping(coords.y, invSize.y, wrapV, cropV))
      sample = evaluateImageTextureSampler(
          samplerData, vec4(coords.x, coords.y, 0.0f, 0.0f));
  }
  storeResult(result, sample);
}

VISRTX_CALLABLE void tex_lookup_float3_2d(float (&result)[3],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    float const coord[2],
    mi::neuraylib::Tex_wrap_mode wrapU,
    mi::neuraylib::Tex_wrap_mode wrapV,
    float const cropU[2],
    float const cropV[2],
    float frame)
{
  vec3 sample(0.0f);
  const auto *sampler = textureSampler(*textureHandler, textureIdx);
  if (sampler && sampler->type != SamplerType::SPATIAL_FIELD) {
    const auto &samplerData = *sampler;
    auto invSize = getInvSize2D(samplerData);
    ::float2 coords = {coord[0], coord[1]};

    if (handleWrapping(coords.x, invSize.x, wrapU, cropU)
        && handleWrapping(coords.y, invSize.y, wrapV, cropV))
      sample = evaluateImageTextureSampler(
          samplerData, vec4(coords.x, coords.y, 0.0f, 0.0f));
  }

  storeResult(result, sample);
}

VISRTX_CALLABLE void tex_texel_float4_2d(float (&result)[4],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    int const coord[2],
    int const uvTile[2],
    float frame)
{
  vec4 sample(0.0f);
  const auto *sampler = textureSampler(*textureHandler, textureIdx);
  if (sampler && sampler->type != SamplerType::SPATIAL_FIELD) {
    const auto &samplerData = *sampler;
    sample = evaluateImageTexelSampler(
        samplerData, vec4(coord[0], coord[1], 0.0f, 0.0f));
  }

  storeResult(result, sample);
}

// 3D lookup

VISRTX_DEVICE vec4 lookupTexture3D(
    const TextureHandler &handler,
    mi::Uint32 textureIdx,
    float const coord[3],
    mi::neuraylib::Tex_wrap_mode wrapU,
    mi::neuraylib::Tex_wrap_mode wrapV,
    mi::neuraylib::Tex_wrap_mode wrapW,
    const float cropU[2],
    const float cropV[2],
    const float cropW[2])
{
  const auto *sampler = textureSampler(handler, textureIdx);
  if (!sampler)
    return vec4(0.f);
  if (sampler->type == SamplerType::SPATIAL_FIELD) {
    // Field resources take physical coordinates. Do not normalize, wrap, or
    // crop them as images, and apply the sampler transforms exactly once.
    const vec4 p = sampler->inTransform * vec4(coord[0], coord[1], coord[2], 0.f)
        + sampler->inOffset;
    return sampler->outTransform
            * evaluateSpatialFieldSampler(*handler.fd, *sampler, vec3(p))
        + sampler->outOffset;
  }

  const auto invSize = getInvSize3D(*sampler);
  vec3 p{coord[0], coord[1], coord[2]};
  if (!handleWrapping(p.x, invSize.x, wrapU, cropU)
      || !handleWrapping(p.y, invSize.y, wrapV, cropV)
      || !handleWrapping(p.z, invSize.z, wrapW, cropW))
    return vec4(0.f);
  return evaluateImageTextureSampler(*sampler, vec4(p, 0.f));
}

VISRTX_CALLABLE void tex_lookup_float4_3d(float (&result)[4],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    float const coord[3],
    mi::neuraylib::Tex_wrap_mode wrapU,
    mi::neuraylib::Tex_wrap_mode wrapV,
    mi::neuraylib::Tex_wrap_mode wrapW,
    float const cropU[2],
    float const cropV[2],
    float const cropW[2],
    float frame)
{
  storeResult(result, lookupTexture3D(
      *textureHandler, textureIdx, coord, wrapU, wrapV, wrapW, cropU, cropV, cropW));
}

VISRTX_CALLABLE void tex_lookup_float3_3d(float (&result)[3],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    float const coord[3],
    mi::neuraylib::Tex_wrap_mode wrapU,
    mi::neuraylib::Tex_wrap_mode wrapV,
    mi::neuraylib::Tex_wrap_mode wrapW,
    float const cropU[2],
    float const cropV[2],
    float const cropW[2],
    float frame)
{
  storeResult(result, lookupTexture3D(
      *textureHandler, textureIdx, coord, wrapU, wrapV, wrapW, cropU, cropV, cropW));
}

VISRTX_CALLABLE void tex_texel_float4_3d(float (&result)[4],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    int const coord[3],
    float frame)
{
  vec4 sample(0.0f);
  const auto *sampler = textureSampler(*textureHandler, textureIdx);
  if (sampler && sampler->type != SamplerType::SPATIAL_FIELD) {
    sample = evaluateImageTexelSampler(
        *sampler, vec4(coord[0], coord[1], coord[2], 0.0f));
  }

  storeResult(result, sample);
}

// Misc texture calls

VISRTX_CALLABLE bool tex_texture_isvalid(
    TextureHandler *textureHandler, mi::Uint32 texture_idx)
{
  const auto *sampler = textureSampler(*textureHandler, texture_idx);
  return sampler && (sampler->type != SamplerType::SPATIAL_FIELD
      || sampler->spatialField.index >= 0);
}

VISRTX_CALLABLE void tex_resolution_2d(int (&result)[2],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    int const uv_tile[2],
    float frame)
{
  ivec2 v(0);

  if (tex_texture_isvalid(textureHandler, textureIdx)) {
    auto samplerData = getSamplerData(
        *textureHandler->fd, textureHandler->samplers[textureIdx - 1]);
    switch (samplerData.type) {
    case SamplerType::TEXTURE1D:
      v = ivec2(samplerData.image1D.size, 1);
      break;
    case SamplerType::TEXTURE2D:
      v = samplerData.image2D.size;
      break;
    case SamplerType::TEXTURE3D:
      v = ivec2(samplerData.image3D.size);
      break;
    default:
      break;
    }
  }

  storeResult(result, v);
}

VISRTX_CALLABLE void tex_resolution_3d(int (&result)[3],
    TextureHandler *textureHandler,
    mi::Uint32 textureIdx,
    float frame)
{
  ivec3 v(0);

  if (tex_texture_isvalid(textureHandler, textureIdx)) {
    auto samplerData = getSamplerData(
        *textureHandler->fd, textureHandler->samplers[textureIdx - 1]);
    switch (samplerData.type) {
    case SamplerType::TEXTURE1D:
      v = ivec3(samplerData.image1D.size, 1, 1);
      break;
    case SamplerType::TEXTURE2D:
      v = ivec3(samplerData.image2D.size, 1);
      break;
    case SamplerType::TEXTURE3D:
      v = samplerData.image3D.size;
      break;
    default:
      break;
    }
  }

  storeResult(result, v);
}

// Renderer normal adaptation

// Called by the generated code on geometry.normal at init (only when it is not
// state::normal()) and on every layerer's normal. The handler is the shading
// state's own, so recording the first input for the normal AOV is safe despite
// MDL passing it const.
VISRTX_CALLABLE void adapt_normal(float result[3],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    float const normal[3])
{
  auto *textureHandler = const_cast<TextureHandler *>(self_base);
  const vec3 N(normal[0], normal[1], normal[2]);
  if (!textureHandler->normalAdapted) {
    textureHandler->shadingNormal = N;
    textureHandler->normalAdapted = true;
  }
  const vec3 adapted =
      adjustNormalForView(make_vec3(state->geom_normal), textureHandler->V, N);
  result[0] = adapted.x;
  result[1] = adapted.y;
  result[2] = adapted.z;
}

// String IDs map to the five attributes prepared during shading init.
VISRTX_DEVICE unsigned int sceneDataSlot(
    TextureHandler const *self, unsigned id)
{
  if (!self->sceneData || id >= self->numSceneData)
    return ~0u;
  const auto slot = static_cast<unsigned int>(self->sceneData[id].attribute);
  return slot < 5 ? slot : ~0u;
}

VISRTX_DEVICE bool sceneDataValue(TextureHandler const *self,
    ShadingStateMaterial const *state,
    unsigned id,
    bool uniformLookup,
    vec4 &value)
{
  const auto slot = sceneDataSlot(self, id);
  if (slot >= 5 || !(self->attributePresentMask & (1u << slot))
      || (uniformLookup && !(self->attributeUniformMask & (1u << slot))))
    return false;
  if (slot < 4) {
    const auto xyz = state->text_coords[slot];
    value = vec4(xyz.x, xyz.y, xyz.z, self->attributeW[slot]);
  } else
    value = self->attributeColor;
  return isfinite(value.x) && isfinite(value.y) && isfinite(value.z)
      && isfinite(value.w);
}

// Auxiliary fields share the current volume instance's object space, but
// each sampler maps the probe into its own grid.
VISRTX_DEVICE bool auxiliarySceneDataFloat(
    const TextureHandler &handler, uint32_t id, float &value)
{
  const auto *scene = handler.volumeSceneData;
  if (!scene)
    return false;

  uint32_t lo = 0, hi = scene->count;
  while (lo < hi) {
    const auto mid = lo + (hi - lo) / 2;
    if (scene->bindings[mid].id < id)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == scene->count || scene->bindings[lo].id != id)
    return false;

  return probeSpatialField(
      *handler.fd, scene->bindings[lo].field, scene->objectPosition, value);
}

VISRTX_CALLABLE bool scene_data_isvalid(TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id)
{
  if (self_base->sceneDataFloat && self_base->sceneDataFloat->id == scene_data_id)
    return true;
  float sample;
  if (auxiliarySceneDataFloat(*self_base, scene_data_id, sample))
    return true;
  const auto slot = sceneDataSlot(self_base, scene_data_id);
  return slot < 5 && (self_base->attributePresentMask & (1u << slot));
}

VISRTX_CALLABLE void scene_data_lookup_float4(float result[4],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value[4],
    bool uniform_lookup)
{
  vec4 value;
  const bool valid =
      sceneDataValue(self_base, state, scene_data_id, uniform_lookup, value);
  for (int i = 0; i < 4; ++i)
    result[i] = valid ? value[i] : default_value[i];
}

VISRTX_CALLABLE void scene_data_lookup_float3(float result[3],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value[3],
    bool uniform_lookup)
{
  vec4 value;
  const bool valid =
      sceneDataValue(self_base, state, scene_data_id, uniform_lookup, value);
  for (int i = 0; i < 3; ++i)
    result[i] = valid ? value[i] : default_value[i];
}

VISRTX_CALLABLE void scene_data_lookup_color(float result[3],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value[3],
    bool uniform_lookup)
{
  vec4 value;
  const bool valid =
      sceneDataValue(self_base, state, scene_data_id, uniform_lookup, value);
  for (int i = 0; i < 3; ++i)
    result[i] = valid ? value[i] : default_value[i];
}

VISRTX_CALLABLE void scene_data_lookup_float2(float result[2],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value[2],
    bool uniform_lookup)
{
  vec4 value;
  const bool valid =
      sceneDataValue(self_base, state, scene_data_id, uniform_lookup, value);
  for (int i = 0; i < 2; ++i)
    result[i] = valid ? value[i] : default_value[i];
}

VISRTX_CALLABLE float scene_data_lookup_float(TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value,
    bool uniform_lookup)
{
  if (self_base->sceneDataFloat && self_base->sceneDataFloat->id == scene_data_id)
    return uniform_lookup ? default_value : self_base->sceneDataFloat->value;
  float sample;
  if (!uniform_lookup && auxiliarySceneDataFloat(*self_base, scene_data_id, sample))
    return sample;
  vec4 value;
  return sceneDataValue(self_base, state, scene_data_id, uniform_lookup, value)
      ? value.x
      : default_value;
}

VISRTX_CALLABLE void scene_data_lookup_int4(int result[4],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    int const default_value[4],
    bool uniform_lookup)
{
  result[0] = default_value[0];
  result[1] = default_value[1];
  result[2] = default_value[2];
  result[3] = default_value[3];
}

VISRTX_CALLABLE void scene_data_lookup_int3(int result[3],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    int const default_value[3],
    bool uniform_lookup)
{
  result[0] = default_value[0];
  result[1] = default_value[1];
  result[2] = default_value[2];
}

VISRTX_CALLABLE void scene_data_lookup_int2(int result[2],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    int const default_value[2],
    bool uniform_lookup)
{
  result[0] = default_value[0];
  result[1] = default_value[1];
}

VISRTX_CALLABLE int scene_data_lookup_int(TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    int default_value,
    bool uniform_lookup)
{
  return default_value;
}

VISRTX_CALLABLE void scene_data_lookup_float4x4(float result[16],
    TextureHandler const *self_base,
    ShadingStateMaterial *state,
    unsigned scene_data_id,
    float const default_value[16],
    bool uniform_lookup)
{
  for (int i = 0; i < 16; ++i)
    result[i] = default_value[i];
}

} // namespace visrtx
