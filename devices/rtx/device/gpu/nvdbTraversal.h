// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "gpu_math.h"
#include "gpu_objects.h"

namespace visrtx {

// The field bake reserves half a voxel of apron: one quarter for the map
// and one quarter for this ray. Bound displacement in each axis separately.
VISRTX_DEVICE bool nvdbRayFitsApron(const Ray &ray, const UniformGridData &g)
{
  constexpr double eps = std::numeric_limits<float>::epsilon();
  constexpr double ftz = std::numeric_limits<float>::min();
  constexpr double eps64 = std::numeric_limits<double>::epsilon();
  const double t = fmax(fabs(double(ray.t.lower)), fabs(double(ray.t.upper)));
  if (!isfinite(ray.t.lower) || !isfinite(ray.t.upper))
    return false;
  for (int a = 0; a < 3; ++a) {
    const double dir = fabs(double(ray.dir[a]));
    const double travel = dir * t;
    const double magnitude = fabs(double(ray.org[a])) + travel;
    const double width =
        double(g.objectBounds.upper[a]) - g.objectBounds.lower[a];
    // Test the bits: fast-math comparisons can see subnormal input as zero.
    const unsigned dirBits = __float_as_uint(ray.dir[a]) & 0x7fffffffu;
    if ((dirBits && dirBits < 0x800000u) || !isfinite(magnitude)
        || magnitude >= std::numeric_limits<float>::max())
      return false;
    // One narrowing of absolute crossing t (including FTZ). The rounded
    // intervals share that endpoint. A probe can also involve a rounded
    // cell length, relative offset, and two float position multiply-adds.
    // Each operation's absolute error is <= eps * magnitude + ftz; the
    // factor eight covers both probe constructions, including rebasing.
    const double depthError = dir * (eps * t + ftz);
    const double probeError = 8. * (eps * magnitude + ftz * (1. + dir));
    // Entry FMA, subtraction, width, face FMA, reciprocal and product in
    // FP64. Express the t error *along this axis*, so even a grazing ray
    // has no 1/dir singularity. There is no term per visited cell.
    const double faceError = 16. * eps64
        * (magnitude + fabs(double(g.objectBounds.lower[a])) + width);
    const double voxels = double(MACROCELL_SIZE) * g.dims[a];
    if (!((depthError + probeError + faceError) * voxels < .25 * width))
      return false;
  }
  return true;
}

// Prepay the field-dependent part of the volume-only FP32 certificate at
// bake time. In one axis let M = |lo| + width + |org| + 2*|dir|*tEnd.
// This bounds both the absolute ray and its entry-relative reconstruction.
// Budget 32 eps*M for entry, projection and first plane (including fast
// division), 8 eps*width for the delta's relative setup error over at most
// n uses, and 16 eps*M for narrowed/rebased endpoints and probe arithmetic.
// Round the fixed total up to 64 eps*M. Each plane addition contributes at
// most another 4 eps*M: even beyond tEnd, |dir*tFace| is bounded by M plus
// roundoff (n*eps < .001). No reciprocal of a grazing angle in this bound.
// A parallel axis has no plane additions. The aligned bake bounds the voxel
// count by MACROCELL_SIZE*n. Reserve strictly less than the ray's 1/4 voxel.
VISRTX_HOST_DEVICE float nvdbFastRayLimit(const UniformGridData &g)
{
  // A single threshold (the strictest axis) fits in the grid's padding.
  double limit = 0x1p30;
  constexpr double eps = std::numeric_limits<float>::epsilon();
  for (int a = 0; a < 3; ++a) {
    const int n = g.dims[a];
    const double lo = g.objectBounds.lower[a];
    const double width = double(g.objectBounds.upper[a]) - lo;
    // Keep intermediates of float projection, reciprocal and plane steps
    // far from overflow, and FTZ error negligible even on the smallest axis.
    if (n <= 0 || n > 1024 || !(width >= 0x1p-30 && width <= 0x1p30))
      return -1.f;
    const double voxel = width / (MACROCELL_SIZE * n);
    // Leave slack for FP32 rounding of the limit and the per-ray comparison.
    limit = fmin(limit, .24 * voxel / ((64 + 4 * n) * eps) - fabs(lo) - width);
  }
  return float(limit);
}

VISRTX_DEVICE bool nvdbFastVolumeRay(const Ray &ray, const UniformGridData &g)
{
  // Test bits before fast-math comparisons can flush a subnormal start
  // or direction. The clipped FP32 walk takes nonnegative absolute times.
  const unsigned begin = __float_as_uint(ray.t.lower);
  if (!(g.nvdbFastRayLimit > 0.f) || !g.nvdbUnionCell
      || !(ray.t.upper <= 0x1p30f) || (begin && begin < 0x800000u)
      || begin > __float_as_uint(ray.t.upper) || !(ray.t.upper > 0.f))
    return false;
  for (int a = 0; a < 3; ++a) {
    const unsigned bits = __float_as_uint(ray.dir[a]) & 0x7fffffffu;
    if (bits
        && (bits < __float_as_uint(0x1p-30f)
            || bits > __float_as_uint(0x1p30f)))
      return false;
    if (!(fabsf(ray.org[a]) + 2.f * fabsf(ray.dir[a]) * ray.t.upper
            < g.nvdbFastRayLimit))
      return false;
  }
  return true;
}

// Clipped uniform-grid traversal. Face times are offsets from a single
// double entry point. Order faces and step all tied axes in double. Volume
// samplers use float spans; nearest isosurfaces retain the exact face bounds.
template <typename Depth>
class BasicNvdbTraversal
{
 public:
  size_t cellIndex{0};
  Depth tEntry, tExit;
  int crossedAxis{0};

  VISRTX_DEVICE BasicNvdbTraversal(Depth begin,
      Depth end,
      glm::dvec3 entry,
      glm::dvec3 direction,
      glm::dvec3 lo,
      glm::dvec3 width,
      ivec3 dims,
      bool local = true,
      size_t unionCell = 0);
  VISRTX_DEVICE BasicNvdbTraversal(box1 interval,
      glm::dvec3 entry,
      glm::dvec3 direction,
      glm::dvec3 lo,
      glm::dvec3 width,
      ivec3 dims)
      : BasicNvdbTraversal(
            interval.lower, interval.upper, entry, direction, lo, width, dims)
  {}
  VISRTX_DEVICE BasicNvdbTraversal(
      const Ray &ray, const UniformGridData &g, bool local);
  VISRTX_DEVICE static glm::dvec3 entryPoint(const Ray &ray);
  VISRTX_DEVICE bool valid() const;
  VISRTX_DEVICE void next();

 private:
  VISRTX_DEVICE void initialize(glm::dvec3 entry,
      glm::dvec3 direction,
      glm::dvec3 lo,
      glm::dvec3 width,
      ivec3 dims);
  VISRTX_DEVICE void updateFace(int a);
  VISRTX_DEVICE void step();
  VISRTX_DEVICE void findExit();
  Depth m_begin, m_end;
  ivec3 m_dims, m_cell, m_step;
  glm::dvec3 m_entry, m_width, m_invDir, m_face;
};

// Inlined definitions ////////////////////////////////////////////////////////

template <typename Depth>
VISRTX_DEVICE BasicNvdbTraversal<Depth>::BasicNvdbTraversal(Depth begin,
    Depth end,
    glm::dvec3 entry,
    glm::dvec3 direction,
    glm::dvec3 lo,
    glm::dvec3 width,
    ivec3 dims,
    bool local,
    size_t unionCell)
    : tEntry(begin), tExit(local ? begin : end), m_begin(begin), m_end(end)
{
  if (local)
    initialize(entry, direction, lo, width, dims);
  else
    cellIndex = unionCell;
}

template <typename Depth>
VISRTX_DEVICE BasicNvdbTraversal<Depth>::BasicNvdbTraversal(
    const Ray &ray, const UniformGridData &g, bool local)
    : tEntry(ray.t.lower),
      tExit(ray.t.upper),
      m_begin(ray.t.lower),
      m_end(ray.t.upper)
{
  if (local)
    initialize(entryPoint(ray),
        glm::dvec3(ray.dir),
        glm::dvec3(g.objectBounds.lower),
        glm::dvec3(g.objectBounds.upper) - glm::dvec3(g.objectBounds.lower),
        g.dims);
  else
    cellIndex = g.nvdbUnionCell;
}

template <typename Depth>
VISRTX_DEVICE void BasicNvdbTraversal<Depth>::initialize(glm::dvec3 entry,
    glm::dvec3 direction,
    glm::dvec3 lo,
    glm::dvec3 width,
    ivec3 dims)
{
  m_dims = dims;
  for (int a = 0; a < 3; ++a) {
    m_entry[a] = entry[a] - lo[a];
    m_width[a] = width[a] / dims[a];
    const double cell = floor(m_entry[a] / m_width[a]);
    m_cell[a] = int(fmin(fmax(cell, 0.), double(dims[a] - 1)));
    m_step[a] = (direction[a] > 0.) - (direction[a] < 0.);
    m_invDir[a] = m_step[a] ? 1. / direction[a] : 0.;
    updateFace(a);
  }
  findExit();
}

template <typename Depth>
VISRTX_DEVICE glm::dvec3 BasicNvdbTraversal<Depth>::entryPoint(const Ray &ray)
{
  return glm::dvec3(ray.org) + double(ray.t.lower) * glm::dvec3(ray.dir);
}

template <typename Depth>
VISRTX_DEVICE bool BasicNvdbTraversal<Depth>::valid() const
{
  return tEntry < tExit;
}

template <typename Depth>
VISRTX_DEVICE void BasicNvdbTraversal<Depth>::next()
{
  tEntry = tExit;
  if (tEntry < m_end) {
    step();
    findExit();
  }
}

template <typename Depth>
VISRTX_DEVICE void BasicNvdbTraversal<Depth>::updateFace(int a)
{
  const int nextCell = m_cell[a] + m_step[a];
  // Clipping owns both ends, not a reconstructed outer grid face.
  if (!m_step[a] || unsigned(nextCell) >= unsigned(m_dims[a]))
    m_face[a] = std::numeric_limits<double>::infinity();
  else {
    const int face = m_cell[a] + int(m_step[a] > 0);
    m_face[a] = (face * m_width[a] - m_entry[a]) * m_invDir[a];
  }
}

template <typename Depth>
VISRTX_DEVICE void BasicNvdbTraversal<Depth>::step()
{
  crossedAxis = m_face.y < m_face.x ? 1 : 0;
  if (m_face.z < m_face[crossedAxis])
    crossedAxis = 2;
  const double first = m_face[crossedAxis];
  for (int a = 0; a < 3; ++a)
    if (m_face[a] == first) {
      m_cell[a] += m_step[a];
      updateFace(a);
    }
}

template <typename Depth>
VISRTX_DEVICE void BasicNvdbTraversal<Depth>::findExit()
{
  while (tEntry < m_end) {
    const double face = fmin(m_face.x, fmin(m_face.y, m_face.z));
    tExit = Depth(fmin(double(m_end), m_begin + face));
    if (tExit > tEntry) {
      cellIndex = size_t(m_cell.x)
          + size_t(m_dims.x)
              * (size_t(m_cell.y) + size_t(m_dims.y) * size_t(m_cell.z));
      return;
    }
    step();
  }
}

using NvdbTraversal = BasicNvdbTraversal<float>;
using NvdbIsoTraversal = BasicNvdbTraversal<double>;

} // namespace visrtx
