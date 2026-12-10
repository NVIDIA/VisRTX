// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "Principled.h"
#include <cmath>

namespace visrtx {

Principled::Principled(DeviceGlobalState *d) : Volume(d), m_densityField(this) {}

void Principled::commitParameters()
{
  Volume::commitParameters();
  auto *field = getParamObject<SpatialField>("density.field");
  if (field && field->deviceState() != deviceState())
    field = nullptr;
  if (m_densityField.get() != field)
    deviceState()->objectUpdates.lastVolumeBLASChange = helium::newTimeStamp();
  m_densityField = field;
  m_density = getParam<float>("density", 1.f);
  m_anisotropy = getParam<float>("anisotropy", 0.f);
  m_scattering = getParam<vec3>("scattering", vec3(1.f));
}

const char *Principled::validate()
{
  if (!m_densityField || !m_densityField->isValid())
    return "requires a valid same-device scalar field 'density.field'";
  if ((hasParam("density") && !hasParam("density", ANARI_FLOAT32))
      || !std::isfinite(m_density) || m_density < 0.f)
    return "density must be a finite nonnegative float";
  if ((hasParam("scattering") && !hasParam("scattering", ANARI_FLOAT32_VEC3))
      || !glm::all(glm::greaterThanEqual(m_scattering, vec3(0.f)))
      || !glm::all(glm::lessThanEqual(m_scattering, vec3(1.f))))
    return "scattering must be a constant RGB value in [0,1]";
  // A failed field bake may not have published a usable domain or sampler.
  bool local = false;
  float maximum = 0.f;
  if (!m_densityField->m_uniformGrid.densityBounds(maximum, local))
    return "field does not provide conservative finite density bounds";
  const box3 box = m_densityField->bounds();
  for (int c = 0; c < 3; ++c) {
    const float extent = box.upper[c] - box.lower[c];
    if (!std::isfinite(extent) || extent <= 0.f)
      return "requires finite nonempty field bounds";
  }
  const float step = m_densityField->stepSize();
  if (!std::isfinite(step) || step <= 0.f)
    return "requires a finite positive field step size";
  if (double(maximum) * m_density > MAX_TRACKABLE_EXTINCTION)
    return "scaled field extinction exceeds the tracking limit (2^102 per world unit)";
  m_globalDensityMax = local ? -1.f : maximum;
  return nullptr;
}

void Principled::finalize()
{
  const char *error = validate();
  const bool valid = error == nullptr;
  if (valid != m_valid)
    deviceState()->objectUpdates.lastVolumeBLASChange = helium::newTimeStamp();
  m_valid = valid;
  if (error)
    reportMessage(ANARI_SEVERITY_WARNING, "principled volume: %s", error);
  else
    upload();
}

bool Principled::isValid() const
{
  return m_valid;
}

VolumeGPUData Principled::gpuData() const
{
  auto data = Volume::gpuData();
  data.type = VolumeType::PRINCIPLED;
  data.field = m_densityField->index();
  data.bounds = m_densityField->bounds();
  data.stepSize = m_densityField->stepSize();
  data.data.principled = {
      m_scattering, m_density, m_globalDensityMax, m_anisotropy};
  return data;
}

} // namespace visrtx
