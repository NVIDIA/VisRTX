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

#include "Object.h"
#include "array/Array2D.h"
#include "gpu/gpu_objects.h"
#include "utility/CudaImageTexture.h"
#ifdef USE_MDL
#include "libmdl/TimeStamp.h"
#endif
// optix
#include <optix.h>
#include <optional>
// std
#include <vector>
// anari
#include "utility/Span.h"

namespace visrtx {

struct HitgroupFunctionNames
{
  std::string closestHit{"__closesthit__"};
  std::string anyHit;
  // Closest-hit for analytic area-light proxies (ADR 0009). A proxy carries no
  // Surface/Material/Geometry, so it needs a program that does not dereference
  // them. Empty means "reuse closestHit", which is correct for ray types that
  // never set a proxy visibility bit and therefore never reach one.
  std::string lightProxyClosestHit;
};

struct Renderer : public Object
{
  Renderer(DeviceGlobalState *s, float defaultAmbientRadiance = 0.f);
  ~Renderer() override;

  virtual void commitParameters() override;
  virtual void finalize() override;

  virtual OptixModule optixModule() const = 0;

  virtual Span<HitgroupFunctionNames> hitgroupSbtNames() const;
  virtual Span<std::string> missSbtNames() const;

  virtual void populateFrameData(FrameGPUData &fd) const;

  OptixPipeline pipeline();
  const OptixShaderBindingTable *sbt();

  int spp() const;
  bool checkerboarding() const;
  bool denoise() const;
  int denoiseStart() const;
  bool denoiseUsingAlbedo() const;
  bool denoiseUsingNormal() const;
  FireflyFilterMode fireflyFilterMode() const;
  int sampleLimit() const;

  static Renderer *createInstance(
      std::string_view subtype, DeviceGlobalState *d);

 protected:
  std::optional<FogGPUData> parseFogParameters();
  FogGPUData m_fog{};

  vec4 m_bgColor{0.f, 0.f, 0.f, 1.f};
  int m_spp{1};
  vec3 m_ambientColor{1.f};
  float m_ambientIntensity{0.f};
  float m_occlusionDistance{1e20f};
  bool m_checkerboard{false};
  bool m_denoise{false};
  int m_denoiseStart{0};
  bool m_denoiseAlbedo{false};
  bool m_denoiseNormal{false};
  FireflyFilterMode m_fireflyFilterMode{FireflyFilterMode::TONEMAP};
  float m_fireflyFilterSigma{8.f}; // CLAMP mode: k in cap = mean + k*stddev
  int m_fireflyFilterWarmup{4}; // CLAMP mode: samples before the Welford cap
  int m_fireflyFilterTrim{
      4}; // TRIM mode: brightest samples tracked/tested (ESD bound)
  int m_sampleLimit{0};
  bool m_cullTriangleBF{false};
  bool m_premultiplyBackground{false};
  float m_volumeSamplingRate{1.f};
  vec4 m_cutPlane{0.f};

  helium::ChangeObserverPtr<Array2D> m_backgroundImage;
  cudaTextureObject_t m_backgroundTexture{};

  // OptiX //

  OptixPipeline m_pipeline{nullptr};

  std::vector<OptixProgramGroup> m_raygenPGs;
  std::vector<OptixProgramGroup> m_missPGs;
  std::vector<OptixProgramGroup> m_hitgroupPGs;
  std::vector<OptixProgramGroup> m_materialPGs;
  // Modules compiled from the MDL material registry's PTX blobs; owned here
  // (the device-global shading modules are owned by DeviceGlobalState).
  std::vector<OptixModule> m_mdlModules;
  DeviceBuffer m_raygenRecordsBuffer;
  DeviceBuffer m_missRecordsBuffer;
  DeviceBuffer m_hitgroupRecordsBuffer;
  DeviceBuffer m_materialRecordsBuffer;
  OptixShaderBindingTable m_sbt{};
  uint32_t m_mdlVolumeCallableBaseIndex{~0u};

 private:
  void initOptixPipeline();
  // Destroy the pipeline and everything initOptixPipeline created for it
  // (program groups, per-material MDL modules). Rebuilds — triggered by MDL
  // material-library updates — previously overwrote the handles and leaked
  // the old driver objects.
  void releasePipeline();
  void cleanup();

  // Fog parameter parsing. nullopt disables fog for the committed state.
  void reportInvalidFog(const char *name);
  bool hasValidFogType(const char *name, ANARIDataType type);
  std::optional<FogMode> parseFogMode();
  std::optional<FogDistanceMetric> parseFogDistanceMetric();
  std::optional<FogColorSource> parseFogColorSource();
  std::optional<vec3> parseFogColor();
  bool parseFogLinearRange(FogGPUData &fog);
  bool parseFogDensity(FogGPUData &fog);

  HitgroupFunctionNames m_defaultHitgroupNames;
  std::string m_defaultMissName{"__miss__"};
  float m_defaultAmbientRadiance{0.f};

#ifdef USE_MDL
  libmdl::TimeStamp m_mdlPipelineVersion{};
  // A null pipeline is retryable unless a live module failed at this version.
  std::optional<libmdl::TimeStamp> m_failedMdlModuleVersion;
#endif // defined(USE_MDL)
};

OptixPipelineCompileOptions makeVisRTXOptixPipelineCompileOptions();

} // namespace visrtx

VISRTX_ANARI_TYPEFOR_SPECIALIZATION(visrtx::Renderer *, ANARI_RENDERER);
