// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <glm/glm.hpp>
#include "gpu_decl.h"

namespace visrtx {

// Treat invalid bias as isotropic without losing the medium. A delta
// distribution has no finite solid-angle density: regularize the two peaks.
VISRTX_HOST_DEVICE float phaseAsymmetry(float bias)
{
  return bias >= -1.f && bias <= 1.f ? glm::clamp(bias, -.98f, .98f) : 0.f;
}

// Henyey–Greenstein density per steradian; cosine compares two propagation
// directions (or, by reciprocity, their reverses).
VISRTX_HOST_DEVICE float evaluatePhase(float bias, float cosine)
{
  constexpr float invFourPi = .07957747154594767f;
  const float g = phaseAsymmetry(bias);
  const float a = glm::abs(g);
  const float mu = glm::clamp(g < 0.f ? -cosine : cosine, -1.f, 1.f);
  const float d = (1.f - a) * (1.f - a) + 2.f * a * (1.f - mu);
  return invFourPi * (1.f - a) * (1.f + a) / (d * glm::sqrt(d));
}

struct VolumePhaseSample
{
  glm::vec3 direction;
  float pdf;
};

// axis is a unit vector in world space. Draw from the same HG lobe we use
// for light evaluation, so the phase/pdf throughput factor is exactly one.
VISRTX_HOST_DEVICE VolumePhaseSample samplePhase(
    float bias, const glm::vec3 &axis, const glm::vec2 &u)
{
  const float g = phaseAsymmetry(bias);
  const float a = glm::abs(g);
  // Factored inverse HG CDF for 1-cos(theta). No division by g or
  // subtraction of nearly equal squares at small g; valid even at g=0.
  const float t = (1.f - a) + 2.f * a * u.x;
  const float delta =
      (1.f - a) * (1.f - a) * (1.f - u.x) * (1.f + a + t) / (t * t);
  const float mu = glm::clamp(1.f - delta, -1.f, 1.f) * (g < 0.f ? -1.f : 1.f);
  const float sinTheta = glm::sqrt(glm::max(0.f, (1.f - mu) * (1.f + mu)));
  const float azimuth = 6.283185307179586f * u.y;
  const glm::vec3 helper =
      glm::abs(axis.z) < .9f ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0);
  const glm::vec3 x = glm::normalize(glm::cross(helper, axis));
  const glm::vec3 direction = mu * axis
      + sinTheta
          * (glm::cos(azimuth) * x + glm::sin(azimuth) * glm::cross(axis, x));
  return {direction, evaluatePhase(bias, mu)};
}
} // namespace visrtx
