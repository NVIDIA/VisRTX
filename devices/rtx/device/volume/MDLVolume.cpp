// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "MDLVolume.h"
#include <algorithm>
#include <cmath>
#include <string_view>
#include <typeinfo>

namespace visrtx {
MDLVolume::MDLVolume(DeviceGlobalState *d)
    : Volume(d), m_material(this), m_field(this)
{}
void MDLVolume::commitParameters()
{
  Volume::commitParameters();
  m_error.clear();
  m_auxiliaryFields.clear();
  m_auxiliaryObservers.clear();
  m_material = getParamObject<Material>("material");
  m_field = getParamObject<SpatialField>("value");
  m_fieldName = getParamString("fieldName", "");
  if (!m_material || typeid(*m_material) != typeid(MDL)
      || m_material->deviceState() != deviceState())
    m_error = "mdl Volume requires a same-device mdl Material";
  else if (hasParam("value")
      && (!m_field || m_field->deviceState() != deviceState()))
    m_error = "mdl Volume requires a same-device scalar value field";
  else if (m_field && m_fieldName.empty())
    m_error = "mdl Volume value requires nonempty fieldName";
  else if (m_field && (hasParam("extent") || hasParam("stepSize")))
    m_error = "field-backed mdl Volume uses the field domain and scale";
  else if (!m_field && !getParam("extent", ANARI_FLOAT32_BOX3, &m_extent))
    m_error =
        "mdl Volume without a field requires an ANARI_FLOAT32_BOX3 extent";
  else if (!m_field && hasParam("stepSize")
      && !getParam("stepSize", ANARI_FLOAT32, &m_stepSize))
    m_error = "mdl Volume stepSize must be a float";
  else if (!getParam("extinctionMajorant", ANARI_FLOAT32, &m_majorant)
      || !std::isfinite(m_majorant) || m_majorant < 0.f)
    m_error =
        "mdl Volume requires a finite nonnegative ANARI_FLOAT32 extinctionMajorant";
  else if (m_majorant > MAX_TRACKABLE_EXTINCTION)
    m_error =
        "mdl Volume extinctionMajorant exceeds the tracking limit (2^102 per world unit)";
  if (m_error.empty())
    commitAuxiliaryFields();
  if (m_error.empty() && !m_field && !hasParam("stepSize")) {
    const vec3 sides = m_extent.upper - m_extent.lower;
    m_stepSize = std::min({sides.x, sides.y, sides.z}) / 128.f;
  }
}
void MDLVolume::commitAuxiliaryFields()
{
  constexpr std::string_view prefix = "sceneData.";
  for (const auto &name : paramNames()) {
    if (name.rfind(prefix, 0) != 0)
      continue;
    const auto value = getParamDirect(name);

    const auto fieldName = name.substr(prefix.size());
    if (!m_field || fieldName.empty() || fieldName == m_fieldName) {
      m_error = "mdl Volume sceneData.* requires a primary value and a distinct nonempty name";
      return;
    }

    auto *field = value.type() == ANARI_SPATIAL_FIELD
        ? value.getObject<SpatialField>()
        : nullptr;
    if (!field || field->deviceState() != deviceState()) {
      m_error = "mdl Volume sceneData.* requires a same-device scalar Spatial Field";
      return;
    }

    if (field != m_field.get()
        && std::none_of(m_auxiliaryObservers.begin(),
            m_auxiliaryObservers.end(),
            [field](const auto &observer) { return observer.get() == field; }))
      m_auxiliaryObservers.emplace_back(this, field);
    m_auxiliaryFields.push_back({fieldName, field});
  }
}

void MDLVolume::publishAuxiliaryFields()
{
  // The pointer and count are published together by gpuData(). Never expose
  // an old table (or a null device allocation) after a failed replacement.
  m_numPublishedAuxiliaryFields = 0;
  std::vector<MDLVolumeFieldBinding> bindings;
  if (m_publishedValid && !m_auxiliaryFields.empty()) {
    const auto *material = static_cast<const MDL *>(m_material.get());
    bindings.reserve(m_auxiliaryFields.size());
    for (const auto &entry : m_auxiliaryFields) {
      const uint32_t id = material->volumeFieldId(entry.name);
      if (id != ~0u && entry.field->isValid())
        bindings.push_back({id, entry.field->index()});
    }
  }
  if (bindings.empty())
    return;
  std::sort(bindings.begin(), bindings.end(), [](const auto &a, const auto &b) {
    return a.id < b.id;
  });
  const auto bytes = bindings.size() * sizeof(MDLVolumeFieldBinding);
#ifdef VISRTX_TEST_MDL_AUXILIARY_UPLOAD
  // Private deterministic fault injection: never exhaust real device memory.
  const auto fail = getParam<unsigned>("visrtx.test.auxiliaryUploadFailure", 0u);
  auto status = fail == 1 ? cudaErrorMemoryAllocation
                          : m_auxiliaryFieldBuffer.tryReserve(bytes);
  if (status == cudaSuccess && fail == 2)
    status = cudaErrorInvalidValue;
#else
  auto status = m_auxiliaryFieldBuffer.tryReserve(bytes);
#endif
  if (status == cudaSuccess)
    status = cudaMemcpy(m_auxiliaryFieldBuffer.ptr(),
        bindings.data(), bytes, cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    m_auxiliaryFieldBuffer.reset();
    reportMessage(ANARI_SEVERITY_WARNING,
        "uploading MDL volume auxiliary fields failed: %s",
        cudaGetErrorString(status));
    return;
  }
  m_numPublishedAuxiliaryFields = static_cast<uint32_t>(bindings.size());
}

void MDLVolume::finalize()
{
  if (m_error.empty())
    static_cast<MDL *>(m_material.get())->prepareVolume();
  const auto *error = validationError();
  if (error)
    reportMessage(ANARI_SEVERITY_ERROR, "%s", error);
  // Dependency finalization may change the domain or proposal membership
  // without a volume parameter commit. Resource/argument edits that change
  // neither need only the registry upload, not another acceleration build.
  const bool valid = !error;
  const box3 bounds = valid && m_field ? m_field->bounds() : m_extent;
  const bool source =
      valid && static_cast<const MDL *>(m_material.get())->volumeMayEmit();
  if (valid != m_publishedValid
      || (valid
          && (bounds.lower != m_publishedBounds.lower
              || bounds.upper != m_publishedBounds.upper)))
    deviceState()->objectUpdates.lastVolumeBLASChange = helium::newTimeStamp();
  else if (source != m_publishedEmitter)
    deviceState()->objectUpdates.lastTLASChange = helium::newTimeStamp();
  m_publishedBounds = bounds;
  m_publishedEmitter = source;
  m_publishedValid = valid;
  publishAuxiliaryFields();
  upload();
}
bool MDLVolume::isVolumeEmitter() const
{
  return m_publishedEmitter;
}
bool MDLVolume::isValid() const
{
  return validationError() == nullptr;
}
const char *MDLVolume::validationError() const
{
  if (!m_error.empty())
    return m_error.c_str();
  const auto *material = dynamic_cast<const MDL *>(m_material.get());
  if (!material)
    return "invalid mdl Volume material";
  if (const auto *error = material->volumeError())
    return error;
  if (m_field && !m_field->isValid())
    return "invalid mdl Volume scalar field";
  const auto bounds = m_field ? m_field->bounds() : m_extent;
  const auto sides = bounds.upper - bounds.lower;
  for (int c = 0; c < 3; ++c)
    if (!std::isfinite(bounds.lower[c]) || !std::isfinite(bounds.upper[c])
        || !std::isfinite(sides[c]) || sides[c] <= 0.f)
      return "invalid mdl Volume domain bounds";
  const float step = m_field ? m_field->stepSize() : m_stepSize;
  if (!(step > 0.f) || !std::isfinite(step))
    return "invalid mdl Volume step size";
  return nullptr;
}
VolumeGPUData MDLVolume::gpuData() const
{
  auto data = Volume::gpuData();
  data.type = VolumeType::MDL;
  data.bounds = m_field ? m_field->bounds() : m_extent;
  data.stepSize = m_field ? m_field->stepSize() : m_stepSize;
  data.field = m_field ? m_field->index() : -1;
  const auto *material = dynamic_cast<const MDL *>(m_material.get());
  data.data.mdl.fieldNameId =
      material && m_field ? material->volumeFieldId(m_fieldName) : ~0u;
  data.data.mdl.material = m_publishedValid ? m_material->index() : -1;
  data.data.mdl.extinctionMajorant = m_majorant;
  data.data.mdl.numAuxiliaryFields = m_numPublishedAuxiliaryFields;
  data.data.mdl.auxiliaryFields = m_numPublishedAuxiliaryFields
      ? m_auxiliaryFieldBuffer.ptrAs<const MDLVolumeFieldBinding>()
      : nullptr;
  return data;
}
} // namespace visrtx
