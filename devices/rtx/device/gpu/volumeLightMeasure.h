// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cfloat>
#include <cstddef>
#include <glm/glm.hpp>
#include "gpu_decl.h"

namespace visrtx {
// The proposal is uniform in the *full object box*, not its transformed AABB.
inline double volumeLightMeasure(const glm::mat4 &a, glm::vec3 lo, glm::vec3 hi)
{
  const auto d = glm::dvec3(hi) - glm::dvec3(lo);
  if (!glm::all(glm::greaterThan(d, glm::dvec3(0.))))
    return 0.;
  const double v = glm::abs(glm::determinant(glm::dmat3(a))) * d.x * d.y * d.z;
  // Bounds of the transformed box must be representable by traversal.
  for (int i = 0; i < 3; ++i) {
    double lower = a[3][i], upper = lower;
    for (int k = 0; k < 3; ++k) {
      const double p = double(a[k][i]) * lo[k], q = double(a[k][i]) * hi[k];
      lower += glm::min(p, q);
      upper += glm::max(p, q);
    }
    if (!(lower >= -FLT_MAX && upper <= FLT_MAX))
      return 0.;
  }
  return v > 0. && v <= DBL_MAX ? v : 0.;
}
// A finite separation can have a zero FP32 squared norm. Never replace this
// Jacobian by a clamped radius or discard an epsilon neighborhood.
struct VolumeConnectionGeometry
{
  glm::vec3 direction;
  double distance, squared;
};
VISRTX_HOST_DEVICE VolumeConnectionGeometry volumeConnectionGeometry(
    const glm::vec3 &from, const glm::vec3 &to)
{
  const auto d = glm::dvec3(to) - glm::dvec3(from);
  const double r2 = glm::dot(d, d);
  if (!(r2 > 0. && r2 <= DBL_MAX))
    return {glm::vec3(0.f), 0., 0.};
  const double r = glm::sqrt(r2);
  return {glm::vec3(d / r), r, r2};
}
VISRTX_HOST_DEVICE bool outsideVolumeBox(const glm::mat3x4 &inverse,
    const glm::vec3 &lo,
    const glm::vec3 &hi,
    const glm::vec3 &world)
{
  for (int i = 0; i < 3; ++i) {
    const double local =
        glm::dot(glm::dvec4(inverse[i]), glm::dvec4(world, 1.));
    if (local < lo[i] || local > hi[i])
      return true;
  }
  return false;
}
VISRTX_HOST_DEVICE double volumeConnectionScale(
    size_t count, double volume, double r2)
{
  return r2 > 0. ? double(count) * volume / r2 : 0.;
}
} // namespace visrtx
