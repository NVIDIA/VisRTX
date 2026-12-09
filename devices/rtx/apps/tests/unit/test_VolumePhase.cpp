// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include "gpu/volumePhase.h"

int main()
{
  using namespace visrtx;
  constexpr double fourPi = 12.56637061435917295;
  constexpr int n = 131072;
  const glm::vec3 axis = glm::normalize(glm::vec3(.3f, -.9f, .2f));
  for (float g : {0.f,
           1e-5f,
           -.0001f,
           .15f,
           -.6f,
           .9f,
           1.f,
           -1.f,
           -1.1f,
           1.1f,
           std::numeric_limits<float>::quiet_NaN(),
           std::numeric_limits<float>::infinity()}) {
    // Invalid biases are isotropic. Singular endpoints use a finite lobe.
    const double mean =
        !(g >= -1 && g <= 1) ? 0. : std::clamp(double(g), -.98, .98);
    double mass = 0., moment = 0.;
    glm::dvec3 direction(0.);
    for (int i = 0; i < n; ++i) {
      const float u = (i + .5f) / n;
      const float p = evaluatePhase(g, 2.f * u - 1.f);
      mass += p * fourPi / n;
      if (mean == 0. && !(std::abs(p * fourPi - 1.) < 1e-6))
        return 1;
      const auto s =
          samplePhase(g, axis, glm::vec2(u, ((i * 127) % 1024 + .5f) / 1024));
      const float cosine = glm::dot(axis, s.direction);
      const float evaluated = evaluatePhase(g, cosine);
      if (!(s.pdf > 0.f && std::abs(s.pdf - evaluated) < .002f * evaluated
              && std::abs(glm::length(s.direction) - 1.f) < 1e-5f))
        return 1;
      moment += cosine / double(n);
      direction += glm::dvec3(s.direction) / double(n);
    }
    if (!(std::abs(mass - 1.) < .001 && std::abs(moment - mean) < 1e-5
            && glm::length(direction - mean * glm::dvec3(axis)) < .001)) {
      fprintf(stderr,
          "g=%g: mass=%g mean=%g (expected %g)\n",
          g,
          mass,
          moment,
          mean);
      return 1;
    }
  }
  puts("phase normalization, sampling moments and PDFs: pass");
}
