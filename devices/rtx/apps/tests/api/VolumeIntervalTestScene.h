// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "RendererFogSupport.h"

#include <anari/anari_cpp/ext/std.h>
#include <anari/ext/visrtx/makeVisRTXDevice.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>

namespace visrtx::volumetest {

using namespace visrtx::fogtest;
using Box3 = std::array<Vec3, 2>;
using Mat4 = std::array<float, 16>;
constexpr UVec2 SIZE{8, 8};
constexpr Box3 FULL{Vec3{-2.f, -2.f, 2.f}, Vec3{2.f, 2.f, 6.f}};
constexpr Box3 CROP{Vec3{-2.f, -2.f, 3.f}, Vec3{2.f, 2.f, 5.f}};

struct VolumeInstance
{
  explicit VolumeInstance(
      anari::Device device, const char *volumeType = "transferFunction1D");
  ~VolumeInstance();
  VolumeInstance(const VolumeInstance &) = delete;
  VolumeInstance &operator=(const VolumeInstance &) = delete;
  void fieldBounds(Box3 bounds, const Box3 *roi);

  anari::Device d;
  anari::SpatialField field;
  anari::Volume volume;
  anari::Instance instance;
};

struct Scene : VolumeInstance
{
  Scene(anari::Device device,
      const char *type,
      UVec2 size = SIZE,
      const char *volumeType = "transferFunction1D");
  ~Scene();
  Image render();

  UVec2 size;
  anari::World world;
  anari::Camera camera;
  anari::Renderer renderer;
  anari::Frame frame;
};

inline VolumeInstance::VolumeInstance(
    anari::Device device, const char *volumeType)
    : d(device)
{
  field = anari::newObject<anari::SpatialField>(d, "structuredRegular");
  fieldBounds(FULL, nullptr);
  volume = anari::newObject<anari::Volume>(d, volumeType);
  const char *fieldParam =
      std::string(volumeType) == "principled" ? "density.field" : "value";
  anari::setParameter(d, volume, fieldParam, field);
  if (std::string(volumeType) == "transferFunction1D") {
    anari::setParameter(d, volume, "color", Vec3{0.6f, 0.3f, 0.1f});
    anari::setParameter(d, volume, "opacity", 0.25f);
    anari::setParameter(d, volume, "unitDistance", 1.f);
  }
  anari::setParameter(d, volume, "id", 71u);
  anari::commitParameters(d, volume);
  auto group = anari::newObject<anari::Group>(d);
  const ObjectOwner groupOwner(d, group);
  anari::setParameterArray1D(d, group, "volume", &volume, 1);
  anari::commitParameters(d, group);
  instance = anari::newObject<anari::Instance>(d, "transform");
  anari::setParameter(d, instance, "group", group);
  anari::setParameter(d, instance, "id", 93u);
  anari::commitParameters(d, instance);
}

inline Scene::Scene(anari::Device device,
    const char *type,
    UVec2 frameSize,
    const char *volumeType)
    : VolumeInstance(device, volumeType), size(frameSize)
{
  world = anari::newObject<anari::World>(d);
  anari::setParameterArray1D(d, world, "instance", &instance, 1);
  anari::commitParameters(d, world);
  camera = anari::newObject<anari::Camera>(d, "orthographic");
  anari::setParameter(d, camera, "position", Vec3{0.f, 0.f, 0.f});
  anari::setParameter(d, camera, "direction", Vec3{0.f, 0.f, 1.f});
  anari::setParameter(d, camera, "up", Vec3{0.f, 1.f, 0.f});
  anari::setParameter(d, camera, "height", 0.5f);
  anari::commitParameters(d, camera);
  renderer = anari::newObject<anari::Renderer>(d, type);
  anari::setParameter(d, renderer, "denoise", false);
  anari::setParameter(d, renderer, "fireflyFilterMode", "none");
  anari::setParameter(d, renderer, "ambientSamples", 0);
  anari::setParameter(d, renderer, "ambientRadiance", 1.f);
  anari::setParameter(d, renderer, "background", Vec4{});
  anari::setParameter(d, renderer, "pixelSamples", 4096);
  anari::setParameter(d, renderer, "maxRayDepth", 4);
  anari::commitParameters(d, renderer);
  frame = anari::newObject<anari::Frame>(d);
  anari::setParameter(d, frame, "size", size);
  anari::setParameter(d, frame, "channel.color", ANARI_FLOAT32_VEC4);
  anari::setParameter(d, frame, "channel.depth", ANARI_FLOAT32);
  anari::setParameter(d, frame, "channel.normal", ANARI_FLOAT32_VEC3);
  anari::setParameter(d, frame, "channel.albedo", ANARI_FLOAT32_VEC3);
  for (const char *name :
      {"channel.primitiveId", "channel.objectId", "channel.instanceId"})
    anari::setParameter(d, frame, name, ANARI_UINT32);
  anari::setParameter(d, frame, "world", world);
  anari::setParameter(d, frame, "camera", camera);
  anari::setParameter(d, frame, "renderer", renderer);
  anari::commitParameters(d, frame);
}

inline Scene::~Scene()
{
  anari::release(d, frame);
  anari::release(d, renderer);
  anari::release(d, camera);
  anari::release(d, world);
}

inline VolumeInstance::~VolumeInstance()
{
  anari::release(d, instance);
  anari::release(d, volume);
  anari::release(d, field);
}

inline void VolumeInstance::fieldBounds(Box3 bounds, const Box3 *roi)
{
  const unsigned nz = unsigned((bounds[1][2] - bounds[0][2]) * 8) + 1;
  auto data = anari::newArray3D(d, ANARI_FLOAT32, 33, 33, nz);
  const ObjectOwner dataOwner(d, data);
  {
    const ArrayMapping<float> values(d, data);
    std::fill(values.data(), values.data() + 33 * 33 * nz, 0.5f);
  }
  anari::setParameter(d, field, "data", data);
  anari::setParameter(d, field, "origin", bounds[0]);
  anari::setParameter(d, field, "spacing", Vec3{0.125f, 0.125f, 0.125f});
  if (roi)
    anariSetParameter(d, field, "roi", ANARI_FLOAT32_BOX3, roi->data());
  else
    anari::unsetParameter(d, field, "roi");
  anari::commitParameters(d, field);
}

inline Image Scene::render()
{
  anari::render(d, frame);
  anari::wait(d, frame);
  return readImage(d, frame, size);
}

} // namespace visrtx::volumetest
