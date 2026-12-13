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

#include <helium/utility/IntrusivePtr.h>
#include "Geometry.h"
#include "array/Array1D.h"
#include "utility/DeviceBuffer.h"

namespace visrtx {

struct Triangle : public Geometry
{
  Triangle(DeviceGlobalState *d);
  ~Triangle() override;

  void commitParameters() override;
  bool isValid() const override;

  void populateBuildInput(OptixBuildInput &) const override;

  int optixGeometryType() const override;

 private:
  bool prepare() override;
  GeometryGPUData gpuData() const override;
  void cleanup();
  // Geometry Light sampling: the normalized cumulative object-space area over
  // triangles.
  std::optional<PrimitiveInput> areaInput() const override;
  size_t primitiveCount() const;

  helium::ChangeObserverPtr<Array1D> m_index;
  helium::ChangeObserverPtr<Array1D> m_vertex;
  helium::IntrusivePtr<Array1D> m_vertexNormal;
  GeometryAttributes m_vertexAttributes;
  GeometryAttributes m_vertexAttributesFV;
  helium::IntrusivePtr<Array1D> m_vertexNormalFV;
  helium::IntrusivePtr<Array1D> m_vertexTangent;
  helium::IntrusivePtr<Array1D> m_vertexTangentFV;

  // Staging for authored float3 tangents; float4 arrays are read directly.
  DeviceBuffer m_vertexTangentFinalized;
  DeviceBuffer m_vertexTangentFVFinalized;

  CUdeviceptr m_vertexBufferPtr{};

  bool m_cullBackfaces{false};
};

} // namespace visrtx
