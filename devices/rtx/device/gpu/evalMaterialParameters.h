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

#include "gpu_objects.h"
#include "gpu_util.h"
#include "sampleLight.h"
#include "sampleSpatialFieldPoint.h"

#include "utility/AnariTypeHelpers.h"

#include <texture_indirect_functions.h>

namespace visrtx {

VISRTX_DEVICE float adjustedMaterialOpacity(
    float opacityIn, AlphaMode mode, float cutoff)
{
  if (mode == AlphaMode::OPAQUE)
    return 1.f;
  else {
    if (mode == AlphaMode::BLEND)
      return opacityIn;
    else
      return opacityIn < cutoff ? 0.f : 1.f;
  }
}

VISRTX_DEVICE bool isPopulated(const AttributeData &ap)
{
  return ap.numChannels > 0;
}

VISRTX_DEVICE const SamplerGPUData &getSamplerData(
    const FrameGPUData &frameData, DeviceObjectIndex idx)
{
  return frameData.registry.samplers[idx];
}

template <typename T>
VISRTX_DEVICE const T *typedOffset(const void *mem, uint32_t offset)
{
  return ((const T *)mem) + offset;
}

template <typename ELEMENT_T>
VISRTX_DEVICE vec4 getAttributeValue_ufixed(
    const AttributeData &attr, uint32_t offset)
{
  constexpr float m = float(static_cast<ELEMENT_T>(0xFFFFFFFF));
  vec4 retval(0.f, 0.f, 0.f, 1.f);
  switch (attr.numChannels) {
  case 4:
    retval.w =
        *typedOffset<ELEMENT_T>(attr.data, attr.numChannels * offset + 3) / m;
  case 3:
    retval.z =
        *typedOffset<ELEMENT_T>(attr.data, attr.numChannels * offset + 2) / m;
  case 2:
    retval.y =
        *typedOffset<ELEMENT_T>(attr.data, attr.numChannels * offset + 1) / m;
  case 1:
    retval.x =
        *typedOffset<ELEMENT_T>(attr.data, attr.numChannels * offset + 0) / m;
  default:
    break;
  }

  return retval;
}

VISRTX_DEVICE vec4 getAttributeValue_f32(
    const AttributeData &attr, uint32_t offset)
{
  switch (attr.numChannels) {
  case 1:
    return vec4(*typedOffset<float>(attr.data, offset), 0.f, 0.f, 1.f);
  case 2:
    return vec4(*typedOffset<vec2>(attr.data, offset), 0.f, 1.f);
  case 3:
    return vec4(*typedOffset<vec3>(attr.data, offset), 1.f);
  case 4:
    return *typedOffset<vec4>(attr.data, offset);
  default:
    break;
  }

  return vec4(0.f, 0.f, 0.f, 1.f);
}

VISRTX_DEVICE vec4 getAttributeValue(
    const AttributeData &attr, uint32_t offset, const vec4 &uniformFallback)
{
  if (attr.data == nullptr || offset == 0xFFFFFFFF)
    return uniformFallback;

  if (isFloat32(attr.type))
    return getAttributeValue_f32(attr, offset);
  else if (isFixed8(attr.type))
    return getAttributeValue_ufixed<uint8_t>(attr, offset);
  else if (isSrgb8(attr.type))
    return convertLinearToSRGB(getAttributeValue_ufixed<uint8_t>(attr, offset));
  else if (isFixed16(attr.type))
    return getAttributeValue_ufixed<uint16_t>(attr, offset);
  else if (isFixed32(attr.type))
    return getAttributeValue_ufixed<uint32_t>(attr, offset);

  return uniformFallback;
}

VISRTX_DEVICE uint32_t decodeSphereAttributeIndices(
    const GeometryGPUData &ggd, const SurfaceHit &hit)
{
  if (ggd.sphere.indices != nullptr)
    return ggd.sphere.indices[hit.primID];
  else
    return hit.primID;
}

VISRTX_DEVICE uvec3 decodeTriangleAttributeIndices(
    const GeometryGPUData &ggd, uint32_t attributeID, const SurfaceHit &hit)
{
  if (ggd.tri.indices != nullptr)
    return ggd.tri.indices[hit.primID];
  else
    return 3 * hit.primID + uvec3(0, 1, 2);
}

VISRTX_DEVICE uvec4 decodeQuadAttributeIndices(
    const GeometryGPUData &ggd, uint32_t attributeID, uint32_t _primID)
{
  auto primID = _primID & ~0x1;
  auto i0 = ggd.quad.indices[primID + 0];
  auto i1 = ggd.quad.indices[primID + 1];
  return uvec4(i0.x, i0.y, i0.z, i1.x); // 0, 1, 3, 2
}

VISRTX_DEVICE vec2 quadAttributeUV(const SurfaceHit &hit)
{
  const vec2 uv(hit.uvw.y, hit.uvw.z);
  return hit.primID & 0x1 ? uv : 1.f - uv;
}

VISRTX_DEVICE uvec2 decodeCylinderAttributeIndices(
    const GeometryGPUData &ggd, uint32_t attributeID, const SurfaceHit &hit)
{
  if (ggd.cylinder.indices != nullptr)
    return ggd.cylinder.indices[hit.primID];
  else
    return 2 * hit.primID + uvec2(0, 1);
}

VISRTX_DEVICE uvec2 decodeConeAttributeIndices(
    const GeometryGPUData &ggd, uint32_t attributeID, const SurfaceHit &hit)
{
  if (ggd.cone.indices != nullptr)
    return ggd.cone.indices[hit.primID];
  else
    return 2 * hit.primID + uvec2(0, 1);
}

VISRTX_DEVICE uint32_t decodeCurveAttributeIndices(
    const GeometryGPUData &ggd, uint32_t attributeID, const SurfaceHit &hit)
{
  return ggd.curve.indices[hit.primID];
}

enum class AttributeSource
{
  MISSING,
  CONSTANT,
  INSTANCE_ARRAY,
  PRIMITIVE,
  VERTEX,
  FACE_VARYING,
};

struct ResolvedAttribute
{
  MaterialAttribute attribute{MaterialAttribute::UNKNOWN};
  AttributeSource source{AttributeSource::MISSING};
  const AttributeData *array{nullptr};
  const vec4 *constant{nullptr};

  VISRTX_DEVICE bool isPresent() const
  {
    return source != AttributeSource::MISSING;
  }

  VISRTX_DEVICE bool isUniform() const
  {
    return source == AttributeSource::CONSTANT
        || source == AttributeSource::INSTANCE_ARRAY;
  }
};

VISRTX_DEVICE ResolvedAttribute resolveAttribute(
    MaterialAttribute attribute, const SurfaceHit &hit)
{
  const uint8_t attributeID = static_cast<uint8_t>(attribute);
  const auto &ggd = *hit.geometry;
  const auto &isd = *hit.instance;
  const auto *uf = &ggd.attrUniform[attributeID];
  const AttributeData *vertex = nullptr;
  switch (ggd.type) {
  case GeometryType::TRIANGLE:
    if (isPopulated(ggd.tri.vertexAttrFV[attributeID]))
      return {attribute,
          AttributeSource::FACE_VARYING,
          &ggd.tri.vertexAttrFV[attributeID],
          uf};
    vertex = &ggd.tri.vertexAttr[attributeID];
    break;
  case GeometryType::QUAD:
    vertex = &ggd.quad.vertexAttr[attributeID];
    break;
  case GeometryType::CYLINDER:
    vertex = &ggd.cylinder.vertexAttr[attributeID];
    break;
  case GeometryType::CONE:
    vertex = &ggd.cone.vertexAttr[attributeID];
    break;
  case GeometryType::CURVE:
    vertex = &ggd.curve.vertexAttr[attributeID];
    break;
  case GeometryType::SPHERE:
    vertex = &ggd.sphere.vertexAttr[attributeID];
    break;
  default:
    break;
  }
  if (vertex && isPopulated(*vertex))
    return {attribute, AttributeSource::VERTEX, vertex, uf};
  if (isPopulated(ggd.attr[attributeID]))
    return {attribute,
        AttributeSource::PRIMITIVE,
        &ggd.attr[attributeID],
        uf};
  if (ggd.attrUniformPresent[attributeID])
    return {attribute, AttributeSource::CONSTANT, nullptr, uf};
  if (isd.attrUniformArrayPresent[attributeID])
    return {attribute,
        AttributeSource::INSTANCE_ARRAY,
        &isd.attrUniformArray[attributeID],
        uf};
  if (isd.attrUniformPresent[attributeID])
    return {attribute,
        AttributeSource::CONSTANT,
        nullptr,
        &isd.attrUniform[attributeID]};
  return {attribute, AttributeSource::MISSING, nullptr, uf};
}

VISRTX_DEVICE vec4 readAttributeValue(
    const ResolvedAttribute &attribute, const SurfaceHit &hit)
{
  if (!attribute.array)
    return *attribute.constant;

  const auto &ggd = *hit.geometry;
  const uint8_t attributeID = static_cast<uint8_t>(attribute.attribute);
  const auto &ap = *attribute.array;
  const auto &uf = *attribute.constant;
  if (attribute.source == AttributeSource::FACE_VARYING) {
    // resolveAttribute() currently produces FACE_VARYING only for triangles.
    // Other geometries require their own indexing and interpolation.
    const uvec3 idx = uvec3(0, 1, 2) + (hit.primID * 3);
    const vec3 b = hit.uvw;
    return b.x * getAttributeValue(ap, idx.x, uf)
        + b.y * getAttributeValue(ap, idx.y, uf)
        + b.z * getAttributeValue(ap, idx.z, uf);
  }
  if (attribute.source == AttributeSource::VERTEX) {
    switch (ggd.type) {
    case GeometryType::TRIANGLE: {
      const uvec3 idx = decodeTriangleAttributeIndices(ggd, attributeID, hit);
      const vec3 b = hit.uvw;
      return b.x * getAttributeValue(ap, idx.x, uf)
          + b.y * getAttributeValue(ap, idx.y, uf)
          + b.z * getAttributeValue(ap, idx.z, uf);
    }
    case GeometryType::QUAD: {
      const uvec4 idx =
          decodeQuadAttributeIndices(ggd, attributeID, hit.primID);
      const vec2 uv = quadAttributeUV(hit);
      const auto v0 = getAttributeValue(ap, idx.x, uf);
      const auto v1 = getAttributeValue(ap, idx.y, uf);
      const auto v2 = getAttributeValue(ap, idx.w, uf);
      const auto v3 = getAttributeValue(ap, idx.z, uf);
      const auto l0 = v1 + (v0 - v1) * uv.x;
      const auto l1 = v2 + (v3 - v2) * uv.x;
      return l1 + (l0 - l1) * uv.y;
    }
    case GeometryType::CYLINDER: {
      const uvec2 idx = decodeCylinderAttributeIndices(ggd, attributeID, hit);
      const vec3 b = hit.uvw;
      return b.z * getAttributeValue(ap, idx.x, uf)
          + b.y * getAttributeValue(ap, idx.y, uf);
    }
    case GeometryType::CONE: {
      const uvec2 idx = decodeConeAttributeIndices(ggd, attributeID, hit);
      const vec3 b = hit.uvw;
      return b.z * getAttributeValue(ap, idx.x, uf)
          + b.y * getAttributeValue(ap, idx.y, uf);
    }
    case GeometryType::CURVE: {
      const uint32_t idx = decodeCurveAttributeIndices(ggd, attributeID, hit);
      const vec3 b = hit.uvw;
      return b.z * getAttributeValue(ap, idx, uf)
          + b.y * getAttributeValue(ap, idx + 1, uf);
    }
    case GeometryType::SPHERE:
      return getAttributeValue(ap, decodeSphereAttributeIndices(ggd, hit), uf);
    default:
      return uf;
    }
  }
  if (attribute.source == AttributeSource::INSTANCE_ARRAY)
    return getAttributeValue(ap, hit.instance->localArrayId, uf);
  return getAttributeValue(ap,
      ggd.type == GeometryType::QUAD ? hit.primID / 2 : hit.primID,
      uf);
}

VISRTX_DEVICE vec4 readAttributeValue(
    MaterialAttribute attribute, const SurfaceHit &hit)
{
  switch (attribute) {
  case MaterialAttribute::WORLD_POSITION:
  case MaterialAttribute::OBJECT_POSITION: // TODO: handle instance xfm
    return vec4(hit.hitpoint, 1.f);
  case MaterialAttribute::WORLD_NORMAL:
  case MaterialAttribute::OBJECT_NORMAL: // TODO: handle instance xfm
    return vec4(hit.Ns, 1.f);
  case MaterialAttribute::UNKNOWN:
    return vec4{0.f, 0.f, 0.f, 1.f};
  default:
    return readAttributeValue(resolveAttribute(attribute, hit), hit);
  }
}

VISRTX_DEVICE vec4 evaluateImageTextureSampler(
    const SamplerGPUData &sampler, vec4 at)
{
  vec4 retval{0.f, 0.f, 0.f, 1.f};
  const vec4 tc = sampler.inTransform * at + sampler.inOffset;
  switch (sampler.type) {
  case SamplerType::TEXTURE1D: {
    retval = make_vec4(tex1D<::float4>(sampler.image1D.texobj, tc.x));
    break;
  }
  case SamplerType::TEXTURE2D: {
    retval = make_vec4(tex2D<::float4>(sampler.image2D.texobj, tc.x, tc.y));
    break;
  }
  case SamplerType::TEXTURE3D: {
    retval =
        make_vec4(tex3D<::float4>(sampler.image3D.texobj, tc.x, tc.y, tc.z));
    break;
  }
  default:
    break;
  }

  if (sampler.numChannels < 4)
    retval.w = 1.0f;

  return sampler.outTransform * retval + sampler.outOffset;
}

VISRTX_DEVICE vec4 evaluateImageTexelSampler(
    const SamplerGPUData &sampler, ivec4 at)
{
  vec4 retval{0.f, 0.f, 0.f, 1.f};
  const vec4 tc = sampler.inTransform * at + sampler.inOffset;
  switch (sampler.type) {
  case SamplerType::TEXTURE1D: {
    retval = make_vec4(tex1D<::float4>(sampler.image1D.texelTexobj, tc.x));
    break;
  }
  case SamplerType::TEXTURE2D: {
    retval =
        make_vec4(tex2D<::float4>(sampler.image2D.texelTexobj, tc.x, tc.y));
    break;
  }
  case SamplerType::TEXTURE3D: {
    retval = make_vec4(
        tex3D<::float4>(sampler.image3D.texelTexobj, tc.x, tc.y, tc.z));
    break;
  }
  default:
    break;
  }

  if (sampler.numChannels < 4)
    retval.w = 1.0f;

  return sampler.outTransform * retval + sampler.outOffset;
}

VISRTX_DEVICE vec4 evaluateSampler(
    const FrameGPUData &fd, const DeviceObjectIndex _s, const SurfaceHit &hit)
{
  vec4 retval{0.f, 0.f, 0.f, 1.f};
  const auto &sampler = getSamplerData(fd, _s);
  const vec4 tc =
      sampler.inTransform * readAttributeValue(sampler.attribute, hit)
      + sampler.inOffset;
  switch (sampler.type) {
  case SamplerType::TEXTURE1D: {
    retval = make_vec4(tex1D<::float4>(sampler.image1D.texobj, tc.x));
    break;
  }
  case SamplerType::TEXTURE2D: {
    retval = make_vec4(tex2D<::float4>(sampler.image2D.texobj, tc.x, tc.y));
    break;
  }
  case SamplerType::TEXTURE3D: {
    retval =
        make_vec4(tex3D<::float4>(sampler.image3D.texobj, tc.x, tc.y, tc.z));
    break;
  }
  case SamplerType::PRIMITIVE: {
    retval = getAttributeValue(
        sampler.primitive.attr, hit.primID + sampler.primitive.offset, retval);
    break;
  }
  case SamplerType::SPATIAL_FIELD: {
    retval = evaluateSpatialFieldSampler(fd, sampler, vec3(tc));
    break;
  }
  case SamplerType::TRANSFORM: {
    retval = tc;
    break;
  }
  default:
    break;
  }

  if (sampler.numChannels < 4)
    retval.w = 1.0f;
  
  return sampler.outTransform * retval + sampler.outOffset;
}

VISRTX_DEVICE vec4 getMaterialParameter(
    const FrameGPUData &fd, const MaterialParameter &mp, const SurfaceHit &hit)
{
  switch (mp.type) {
  case MaterialParameterType::VALUE:
    return mp.value;
  case MaterialParameterType::ATTRIBUTE:
    return readAttributeValue(mp.attribute, hit);
  case MaterialParameterType::SAMPLER:
    return evaluateSampler(fd, mp.sampler, hit);
  default:
    break;
  }

  return vec4{};
}

} // namespace visrtx
