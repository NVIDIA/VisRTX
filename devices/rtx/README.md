# VisRTX

VisRTX is an experimental, scientific visualization-focused implementation of
the [Khronos ANARI standard](https://www.khronos.org/anari).

VisRTX is designed to track ongoing developments of the ANARI standard and
provide usable extensions where possible. Prospective backend implementors of
ANARI are encouraged to use VisRTX as a much more complete example of a
GPU-accelerated, ray tracing based implementation of ANARI.

Note that the ANARI implementation of VisRTX is a complete rewrite from previous
versions. Please refer to the `v0.1.6` release of VisRTX for the previous
implementation.

## Build + Install

VisRTX is supported on both Linux and Windows.

### Core ANARI Library

Building VisRTX requires the following:

- CMake 3.17+
- C++17 compiler
- NVIDIA Driver 530+
- CUDA 12+
- A GPU of compute capability 5.0 (Maxwell) or newer, or 7.5 (Turing) when
  building with CUDA 13. Set `VISRTX_MIN_ARCH` to raise that floor.
- [ANARI-SDK](https://github.com/KhronosGroup/ANARI-SDK)

Building VisRTX is done through invoking CMake on the source directory from a
stand alone build directory. This might look like

```bash
mkdir build && cd build
cmake -DCMAKE_INSTALL_PREFIX=path/to/desired/install /path/to/visrtx/source
make
make install
```

The OptiX and ANARI-SDK dependencies can be found via placing their installation
locations on `CMAKE_PREFIX_PATH`, either as an environment variable or a CMake
variable.

A successful build results in a single `libanari_library_visrtx` library that
will install to `${CMAKE_INSTALL_PREFIX}/lib`, and is usable with any ANARI app
if either it is installed to the same location as the ANARI-SDK or
`libanari_library_visrtx` is placed on `LD_LIBRARY_PATH` respectively.

# RTX Device Feature Overview

The following sections describes details of VisRTX's ANARI completeness,
provided extensions, and known missing extensions to add in the future.

## Queryable ANARI Extensions

In addition to standard `ANARI_KHR` extensions, the following extensions are
also implemented in the `visrtx` device. Note that all extensions are subject to
change.

#### "ANARI_NV_ARRAY_CUDA" (experimental)

This extension indicates that applications can use pointers to CUDA device
memory when created shared and captured arrays when using VisRTX. All the normal
rules for shared and captured array data still apply. Mapping a CUDA-backed
shared or captured array returns the supplied CUDA pointer, not a host mapping.

#### "ANARI_NV_FRAME_BUFFERS_CUDA"

This extension indicates that raw CUDA GPU buffers from frame objects can be
mapped for applications which are already using CUDA. Each enabled frame
channel has a `CUDA` counterpart that can be mapped:

- `"channel.colorCUDA"`
- `"channel.depthCUDA"`
- `"channel.albedoCUDA"`
- `"channel.normalCUDA"`
- `"channel.primitiveIdCUDA"`
- `"channel.objectIdCUDA"`
- `"channel.instanceIdCUDA"`

GPU pointers returned by `anariMapFrame()` are device pointers intended to be
kept on the device. Applications which desire to copy data from the device back
to the host should instead map the ordinary (non-`CUDA`) channels.

#### ANARI_VISRTX_RENDERER_FOG

Renderer-level camera-surface depth cueing on `fast`, `interactive`/`default`,
and `quality`, disabled by default. Supports linear, exponential, and
exponential-squared curves in world units, view-depth or camera-ray distance,
and constant linear RGB or the visible backdrop as the fog color. Coverage
alpha, misses, lighting transport, and geometric channels keep their existing
semantics. Debug/test Renderers and VisGL are outside this vendor extension.

See the [fog contract and examples](docs/renderer-fog.md) for discovery,
parameters, validation, Commit behavior, and compatibility limits, and the
[conformance matrix](docs/renderer-fog-conformance.md) for executable coverage.

#### VISRTX_CAMERA_RAY_BUFFER

Adds a `rayBuffer` camera whose primary rays are supplied per pixel by the
application. Each component is an optional `ANARI_ARRAY2D` whose dimensions
must match the frame `size`, indexed like the frame channels:

**Parameters:**
- `ray.org` (`FLOAT32_VEC3`): ray origins (default: camera `position`).
- `ray.dir` (`FLOAT32_VEC3`): ray directions, normalized by the device
  (default: camera `direction`).
- `ray.tmin` (`FLOAT32`): start of the ray interval (default: `0`).
- `ray.tmax` (`FLOAT32`): end of the ray interval (default: `FLT_MAX`).

Rays are not jittered and depth of field does not apply; `imageRegion`,
`aspect`, and `up` are ignored. If the buffer dimensions do not match the
frame size, a warning is issued and every ray misses.

#### VISRTX_SAMPLER_SPATIAL_FIELD

The `spatialField` sampler samples an existing spatial field, bound through
`field` (`ANARI_SPATIAL_FIELD`). It uses the field's filtering and region of
interest (ROI).

The sampler can be used with material inputs that accept `ANARI_SAMPLER`.
`inAttribute` (default `attribute0`), `inTransform`, and `inOffset` determine
the sample position in the field's object-space units. The sampler does not
apply another object's instance transform.

A scalar sample `s` is returned as `(s, 0, 0, 1)` before `outTransform` and
`outOffset` are applied. A missing field, a nonfinite position or sample, or a
position outside the field bounds or ROI uses `s = 0`.

#### VISRTX_SPATIAL_FIELD_DATA_CENTERING

The `dataCentering` parameter controls how spatial field data is interpreted
relative to the grid structure.  This extension enables fine-grained control
over whether data values represent quantities at grid vertices (node-centered)
or at the center of grid cells (cell-centered).

**Supported Values:**
- `"node"`: Data is centered at grid vertices (node-centered). Each data value corresponds to a grid point.
- `"cell"`: Data is centered at cell centers. Each data value corresponds to the center of a voxel/cell.

> [!Note]
> The spatial extent of a StructuredRegular volume depends on the `dataCentering` parameter.
> When set to `"node"`, the extent is `[origin, origin + (data.size - 1) × spacing]`.
> When set to `"cell"`, the extent is `[origin, origin + data.size × spacing]`.

The equivalent standardized boolean spelling `cellCentered` from
`KHR_SPATIAL_FIELD_STRUCTURED_REGULAR_CELL_CENTERED` is also supported on
`structuredRegular` fields (`cellCentered=true` is equivalent to
`dataCentering="cell"`). When both parameters are set, `cellCentered` takes
precedence and a status message is emitted if they disagree.

#### VISRTX_SPATIAL_FIELD_REGION_OF_INTEREST

Allows clipping a spatial field to an application-defined box in object space.
Two optional parameters on `structuredRegular` and `nanovdb` fields define the
box; omitting either leaves the bound open.

**Parameters:**
- `roi` (`FLOAT32_BOX3`): the restriction box to apply (default: unbounded).


#### VISRTX_LIGHT_QUAD_SHAPING

Adds `coneAngle` (float half-angle in radians, default pi/2, range [0,pi])
and `coneSoftness` (float fraction, default 0, range [0,1]) to `quad` lights.
Each enabled side emits about its own normal. Softness defines an inner angle
`coneAngle*(1-coneSoftness)` with smoothstep attenuation in angular space up to
the outer cutoff. Zero softness is a hard cutoff. Shaping multiplies radiance
without renormalizing power; the same restriction applies to illumination and
visible/reflected area-light proxies. The uniform area-sampling density is
unchanged. Unset parameters retain existing unshaped behavior.

#### VISRTX_SPATIAL_FIELD_STRUCTURED_RECTILINEAR

The `structuredRectilinear` spatial field type provides efficient sampling of
structured grids with rectilinear (non-uniform) spacing. Unlike
`structuredRegular` which assumes uniform spacing, this type requires explicit
1D coordinate arrays for each axis.

**Parameters:**
- `data` (ARRAY3D): The 3D voxel data
- `coordsX` (ARRAY1D): X-axis coordinates (required)
- `coordsY` (ARRAY1D): Y-axis coordinates (required)
- `coordsZ` (ARRAY1D): Z-axis coordinates (required)
- `filter`: Filtering method (same as structuredRegular)
- `dataCentering`: Cell vs node centering (same as structuredRegular)

The axis coordinate arrays define the actual position of each voxel along that
axis, enabling support for non-uniform grid spacing commonly found in scientific
simulations.

#### VISRTX_SPATIAL_FIELD_NANOVDB_RECTILINEAR

The `nanovdbRectilinear` spatial field type extends NanoVDB support to
rectilinear grids.  It supports all NanoVDB grid types (Fp4, Fp8, Fp16, FpN,
Float) with rectilinear coordinate transforms.

**Parameters:**
- `data` (ARRAY1D): Serialized NanoVDB grid data
- `coordsX` (ARRAY1D): X-axis coordinates (required)
- `coordsY` (ARRAY1D): Y-axis coordinates (required)
- `coordsZ` (ARRAY1D): Z-axis coordinates (required)
- `filter`: Filtering method
- `dataCentering`: Cell vs node centering

This type automatically detects the grid type from the NanoVDB metadata and
routes to the appropriate sampler implementation.

#### VISRTX_MATERIAL_MDL

The `mdl` material type exposes NVIDIA's [Material Definition Language
(MDL)](https://www.nvidia.com/en-us/design-visualization/technologies/material-definition-language/)
as an ANARI surface material. It enables physically based, fully programmable
shading defined in MDL modules, `.mdle` packages, or inline MDL source. This
extension is only available when VisRTX is built with
`VISRTX_ENABLE_MDL_SUPPORT=ON` (which requires the MDL SDK).

**Parameters:**
- `sourceType` (`ANARI_STRING`, default `"module"`): How `source` is
  interpreted. One of:
  - `"module"`: a fully-qualified MDL material name, or a `.mdle` path
  - `"mdle"`: a path to a `.mdle` file
  - `"code"`: inline MDL module source
- `source` (`ANARI_STRING`, default `"::visrtx::default::diffuseWhite"`): The
  MDL content, interpreted per `sourceType`.
- `materialName` (`ANARI_STRING`, optional): Selects the material within
  `source`. For `module`, when set, `source` is treated as a pure module name
  (no `::material` split); for `mdle` it must be `main`; for `code` it defaults
  to `main`.

**MDL material inputs:**

`sourceType`, `source`, and `materialName` only select the material. Every
other parameter set on the object is matched by name against the inputs of the
selected MDL material and used to override its argument block. Parameters whose
name does not correspond to a material input are ignored (with a warning), and
inputs left unset keep their MDL-declared defaults.

The ANARI parameter type must match the MDL input type, following the natural
mapping (e.g. `ANARI_BOOL` → `bool`, `ANARI_FLOAT32` → `float`,
`ANARI_FLOAT32_VEC3` → `float3`/`color`, `ANARI_INT32_VEC2` → `int2`, etc.).

MDL texture inputs accept two forms:
- `ANARI_STRING`: a path to an image file, loaded on demand. An optional
  companion parameter `"<inputName>.colorspace"` (`ANARI_STRING`, one of
  `"srgb"` (default) or `"raw"`) controls how the texels are interpreted.
- `ANARI_SAMPLER`: an existing ANARI sampler object, bound directly to the MDL
  texture input.

#### VISRTX_MDL_SCENE_DATA

With native MDL enabled, `mdl` materials accept dynamic metadata parameters:

- `sceneData.<name>` (`ANARI_STRING`): bind an MDL `scene::data_lookup_*`
  name to `attribute0`, `attribute1`, `attribute2`, `attribute3`, or `color`.

Uniform eligibility is inferred from the effective attribute source. Geometry
and instance constants, including the element selected from an instance array,
are uniform within the rendered instance. Overriding vertex, face-varying or
primitive data makes a uniform lookup invalid. Array contents are not scanned
to infer constancy. No additional uniform metadata parameter is required.

Float, float2/3/4 and color lookups use the existing ANARI attribute interpolation
and padding rules. Values are prepared once per shading hit and shared with MDL
texture coordinates; scene-data lookups retain all four components and `color`.
Geometry constants use `ANARI_FLOAT32_VEC4`; arrays can use supported
scalar/vector attribute types. No geometry array is copied for these
bindings. Names are case-sensitive, material-local and may be chosen by the MDL
author. For example, `sceneData.temperature = "attribute1"` supplies
`scene::data_lookup_float("temperature", default_value)`.

Missing names, absent attributes, invalid slots and nonfinite values return the
shader's default. `scene::data_isvalid` tests only binding and cached attribute
presence; it does not read cached values and ignores their numeric validity.
Integer and matrix lookups continue to return their defaults.
These dynamic metadata names are reserved and are not matched to shader inputs;
they are not enumerated as literal parameter names by the query API. Binding and
argument edits retain the material and compiled code; changing the source builds
a table for that source's string IDs.

#### VISRTX_GEOMETRY_MDL_SCENE_DATA

With native MDL enabled, triangle, quad, sphere, cylinder, cone, curve, SDF and
isosurface geometries accept `sceneData.<name>` (`ANARI_STRING`) aliases to
`attribute0` through `attribute3` or `color`. One material can therefore read the
same name from different slots on different geometries:

```cpp
anariSetParameter(device, geometryA, "sceneData.temperature",
    ANARI_STRING, "attribute0");
anariSetParameter(device, geometryB, "sceneData.temperature",
    ANARI_STRING, "attribute2");
anariCommitParameters(device, geometryA);
anariCommitParameters(device, geometryB);
// Supply the corresponding attribute arrays or constants normally, then share
// an mdl material that calls scene::data_lookup_float("temperature", fallback).
```

A geometry alias overrides a material binding for that exact, case-sensitive
name. Multiple names may select the same slot. If the selected slot has no
effective data, MDL returns its default; it does not retry the material slot.
Unsetting an alias restores material fallback. Empty names, non-string values
and targets other than the five supported slots produce a warning and are
omitted from the committed snapshot, allowing material fallback.

Aliases reuse the existing interpolation and attribute-source precedence,
including instance fallback; they do not turn varying data into uniform data.
Float/color lookups and `data_isvalid` use the same name resolution, including
emission evaluated at geometry-light samples. These aliases add no data slots
and do not affect built-in materials or `state::texture_coordinate` numbering.
They are dynamic metadata and are not enumerated as literal query parameters.
Alias edits keep the compiled material and renderer pipeline. The geometry
preparation path can retain unchanged geometry inputs; the separate alias buffer
retires its previous render consumers before replacement, including on that path.

Names are interned exactly in a synchronized, device-local table. Its strings
and tokens remain allocated until device destruction, so memory use grows with
the number of distinct names seen. Each material string ID carries a token;
each lookup searches the geometry's compact alias list before using material
fallback. Geometries without aliases require no alias-list search.

#### VISRTX_MDL_ANIMATION_TIME

With native MDL enabled, frame `mdl.animationTime` (`ANARI_FLOAT32`, default
`0`) supplies seconds to `state::animation_time()`. Time is local to each frame.
Changing it resets that frame's accumulation, including when the application uses
manual `accumulationVersion`; no material recompilation or geometry upload is
needed. Nonfinite times produce a warning and use zero. Negative finite times
are allowed for callers that need a signed timeline.

## Additional ANARI Parameter and Property Extensions

The following section describes what additional parameters and properties can be
used on various ANARI objects.

#### Device

The device itself can take a single `INT32` parameter `"cudaDevice"` to select
which CUDA GPU should be used for rendering. Once this value has been set _and_
the implementation has initialized CUDA for itself, then changing this to
another value will be ignored (a warning will tell you this if it happens). The
device will initialize CUDA for itself if any object gets created from the
device.

#### Frame

The following properties are available to query on `ANARIFrame`:

| Name           | Type  | Description                                           |
|:---------------|:------|:------------------------------------------------------|
| numSamples     | INT32 | get the number of pixel samples currently accumulated |
| nextFrameReset | BOOL  | query whether the next frame will reset accumulation  |

The `numSamples` property is the lower bound of pixel samples taken when the
`checkerboard` renderer parameter (see below) is enabled because not every pixel
will have the same number of samples accumulated.

The `nextFrameReset` property can give the application feedback for when
accumulation is about to reset in the next frame. When the property is queried
and the current frame is complete, all committed objects since the last
rendering operation will be internally updated (may be expensive).

## List of Implemented ANARI Extensions

The following extensions are either partially or fully implemented by VisRTX:

- `KHR_ARRAY1D_REGION`
- `KHR_CAMERA_DEPTH_OF_FIELD`
- `KHR_CAMERA_ORTHOGRAPHIC`
- `KHR_CAMERA_PERSPECTIVE`
- `KHR_DEVICE_SYNCHRONIZATION`
- `KHR_FRAME_ACCUMULATION`
- `KHR_FRAME_CHANNEL_ALBEDO`
- `KHR_FRAME_CHANNEL_INSTANCE_ID`
- `KHR_FRAME_CHANNEL_NORMAL`
- `KHR_FRAME_CHANNEL_OBJECT_ID`
- `KHR_FRAME_CHANNEL_PRIMITIVE_ID`
- `KHR_FRAME_COMPLETION_CALLBACK`
- `KHR_GEOMETRY_CONE`
- `KHR_GEOMETRY_CURVE`
- `KHR_GEOMETRY_CYLINDER`
- `KHR_GEOMETRY_ISOSURFACE`
- `KHR_GEOMETRY_QUAD`
- `KHR_GEOMETRY_SPHERE`
- `KHR_GEOMETRY_TRIANGLE`
- `KHR_INSTANCE_TRANSFORM`
- `KHR_INSTANCE_TRANSFORM_ARRAY`
- `KHR_LIGHT_DIRECTIONAL`
- `KHR_LIGHT_HDRI`
- `KHR_LIGHT_POINT`
- `KHR_LIGHT_QUAD`
- `KHR_LIGHT_RING`
- `KHR_LIGHT_SPOT`
- `KHR_MATERIAL_MATTE`
- `KHR_MATERIAL_PHYSICALLY_BASED`
- `KHR_RENDERER_AMBIENT_LIGHT`
- `KHR_RENDERER_BACKGROUND_COLOR`
- `KHR_RENDERER_BACKGROUND_IMAGE`
- `KHR_RENDERER_DENOISE`
- `KHR_SAMPLER_IMAGE1D`
- `KHR_SAMPLER_IMAGE2D`
- `KHR_SAMPLER_IMAGE3D`
- `KHR_SAMPLER_IMAGExD_CLAMP_TO_BORDER`
- `KHR_SAMPLER_PRIMITIVE`
- `KHR_SAMPLER_TRANSFORM`
- `KHR_SPATIAL_FIELD_NANOVDB`
- `KHR_SPATIAL_FIELD_STRUCTURED_REGULAR`
- `KHR_SPATIAL_FIELD_STRUCTURED_REGULAR_CELL_CENTERED`
- `KHR_VOLUME_TRANSFER_FUNCTION1D`
- `EXT_SAMPLER_COMPRESSED_IMAGE2D`
- `EXT_SAMPLER_COMPRESSED_FORMAT_BC123`
- `EXT_SAMPLER_COMPRESSED_FORMAT_BC45`
- `EXT_SAMPLER_COMPRESSED_FORMAT_BC67`
- `NV_ARRAY_CUDA`
- `NV_FRAME_BUFFERS_CUDA`
- `VISRTX_CAMERA_RAY_BUFFER`
- `VISRTX_GEOMETRY_NEURAL` (requires `VISRTX_ENABLE_NEURAL`)
- `VISRTX_GEOMETRY_SDF`
- `VISRTX_MATERIAL_MATERIALX` (requires `VISRTX_ENABLE_MATERIALX_SUPPORT`)
- `VISRTX_MATERIAL_MDL` (requires `VISRTX_ENABLE_MDL_SUPPORT`)
- `VISRTX_MDL_SCENE_DATA` (requires `VISRTX_ENABLE_MDL_SUPPORT`)
- `VISRTX_GEOMETRY_MDL_SCENE_DATA` (requires `VISRTX_ENABLE_MDL_SUPPORT`)
- `VISRTX_MDL_ANIMATION_TIME` (requires `VISRTX_ENABLE_MDL_SUPPORT`)
- `VISRTX_RENDERER_DEBUG`
- `VISRTX_RENDERER_DEFAULT`
- `VISRTX_RENDERER_FAST`
- `VISRTX_RENDERER_INTERACTIVE`
- `VISRTX_RENDERER_QUALITY`
- `VISRTX_SAMPLER_SPATIAL_FIELD`
- `VISRTX_SPATIAL_FIELD_DATA_CENTERING`
- `VISRTX_SPATIAL_FIELD_NANOVDB_RECTILINEAR`
- `VISRTX_SPATIAL_FIELD_REGION_OF_INTEREST`
- `VISRTX_SPATIAL_FIELD_STRUCTURED_RECTILINEAR`
- `VISRTX_TRIANGLE_BACK_FACE_CULLING`

For any found bugs in extensions that are implemented, please [open an
issue](https://github.com/NVIDIA/VisRTX/issues/new)!

The `ANARI_VISRTX_LIGHT_QUAD_FOCUS` extension adds quad `focus` (nonnegative exponent, default 0) and `focusTint` (linear RGB, default black). Radiance is multiplied by `mix(focusTint, white, abs(axis dot emissionDirection)^focus)` and the cone cutoff/softness. White tint disables focus. Sampling density stays unchanged, with shared NEE/proxy radiance; no emission power renormalization is applied. `TestQuadLightFocus` covers retained edits, tint/default restoration, illumination and visible proxies in interactive and quality modes.

### Textured quad emission

`ANARI_VISRTX_LIGHT_QUAD_TEXTURE` adds an optional `colorMap` ARRAY2D of
FLOAT32_VEC3 to quad lights. Finite nonnegative linear RGB values multiply
`color * intensity`; their average is not normalized. Array dimensions map
along `edge1` and `edge2` in [0,1]. Bilinear filtering clamps at edges.
Unsetting the map restores untextured emission. Direct and visible/reflected
emission use the same map, retaining sidedness and primary visibility.
When cone/focus extensions are available, their modulation is retained.
Uniform area sampling is retained; small bright features may need more samples.
Image edits refresh resident texels and power-based light selection. Invalid
formats or values warn and use untextured emission. This spatial image is
distinct from angular photometric intensity distributions.
