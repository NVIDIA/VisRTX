// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#pragma once
#include <cfloat>
#include <glm/glm.hpp>
#include "gpu_decl.h"

namespace visrtx {
using glm::vec3;
namespace detail {
VISRTX_HOST_DEVICE double mdlAddRn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dadd_rn(a, b);
#else
  volatile double result = a + b;
  return result;
#endif
}
VISRTX_HOST_DEVICE double mdlSubRn(double a, double b)
{
#ifdef __CUDA_ARCH__
  return __dsub_rn(a, b);
#else
  volatile double result = a - b;
  return result;
#endif
}
} // namespace detail

VISRTX_HOST_DEVICE bool validMdlVolumeEmission(const vec3 &j)
{
  for (int c = 0; c < 3; ++c)
    if (!(j[c] >= 0.f && j[c] <= FLT_MAX))
      return false;
  return true;
}

// RGB authoring may introduce a few ULPs of cancellation roundoff. This is a
// relative envelope only: tiny but genuinely chromatic extinction is
// unsupported.
VISRTX_HOST_DEVICE bool makeMdlVolumeProperties(const vec3 &absorption,
    const vec3 &scattering,
    float majorant,
    float &extinction,
    vec3 &albedo)
{
  if (!(majorant >= 0.f && majorant <= FLT_MAX))
    return false;
  double lo = DBL_MAX, hi = 0.;
  for (int c = 0; c < 3; ++c) {
    const float a = absorption[c], s = scattering[c];
    if (!(a >= 0.f && a <= FLT_MAX && s >= 0.f && s <= FLT_MAX))
      return false;
    // Error-free TwoSum comparison: even FP64 addition can lose a tiny
    // positive operand. Never hide an observed majorant violation.
    const double t = detail::mdlAddRn(double(a), double(s));
    const double z = detail::mdlSubRn(t, double(a));
    const double residual =
        detail::mdlAddRn(detail::mdlSubRn(double(a), detail::mdlSubRn(t, z)),
            detail::mdlSubRn(double(s), z));
    if (t > double(majorant) || (t == double(majorant) && residual > 0.))
      return false;
    lo = t < lo ? t : lo;
    hi = t > hi ? t : hi;
  }
  if (hi - lo > 4. * FLT_EPSILON * hi)
    return false;
  extinction = float(hi);
  albedo = vec3(0.f);
  if (hi > 0.)
    for (int c = 0; c < 3; ++c)
      albedo[c] = float(double(scattering[c]) / hi);
  return true;
}
} // namespace visrtx
