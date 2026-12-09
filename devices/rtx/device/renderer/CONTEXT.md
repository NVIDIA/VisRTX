# Render Pipeline

Turns committed GPU state into images: per-renderer OptiX pipelines trace rays
and dispatch shading through callables. Covers the frame loop (`../frame/`),
renderers (`./`), and GPU-side shading structures (`../gpu/`).

## Language

**Renderer Pipeline**:
The compiled OptiX pipeline plus its shader binding table for one renderer
subtype. Each renderer subtype has its own.
_Avoid_: renderer (the ANARI object; see the Frontend context)

**Launch**:
One GPU execution of a Renderer Pipeline over the frame.

**Accumulation Frame**:
One Launch's worth of samples, blended into the accumulated result. A
converged image is many Accumulation Frames.
_Avoid_: sub-frame, iteration, pass

**Miss**:
A pixel whose camera ray records no surface or volume hit. A ray shortened
by a clip plane or a ray-buffer `tmax`, or one that never enters the scene,
is a Miss — not a hit at the end of its interval.
_Avoid_: background pixel (the backdrop color is unrelated to hit status)

**Far Limit**:
How far a camera ray may travel: the distance along that ray to the camera's
far clip plane, or the ray's own `tmax` for a ray-buffer camera. With no far
plane set there is no clipping, and the Far Limit is the largest finite
float.
_Avoid_: tfar (not an ANARI parameter; the camera parameter is `far`)

**Miss Depth**:
The depth reported for a Miss: always that pixel's Far Limit, regardless of
what else shortened the ray. Every renderer reports it the same way.

**Callable**:
A GPU function linked into a pipeline but dispatched by index at runtime. The
unit that lets shading change without rebuilding the pipeline.

**Material Shader**:
The set of Callables and packed parameters that implement shading for one
material. Built-in and MDL-compiled Material Shaders are dispatched
identically.
_Avoid_: material (alone)

**Shading Entry Point**:
One of the fixed Callable roles every Material Shader provides (initialize,
shade, evaluate tint/opacity/emission/transmission/normal, next ray).

**Field Sampler**:
The Callable pair (init, sample) through which a spatial field is evaluated
during volume integration.

**Parameter Source**:
Where a material parameter gets its value: an inline constant, a geometry
attribute, or a sampler.

**Light Pick**:
Choosing the one pick candidate — a light instance or the ambient term — a
next-event-estimation (NEE) sample is drawn from. Surface light picks use
Pick Power. The pick probability folds into the light sample's pdf, so
multiple-importance-sampling (MIS) weights see the joint pdf on both
estimator sides. For a physical medium, the World-light proposal mixes a
power pick with a uniform instance pick so no dim light is unreachable.

**Pick Power**:
A scalar estimate of a pick candidate's emitted power, used only to weight
the Light Pick. Any nonzero approximation costs variance, never bias — a
candidate with nonzero contribution must keep nonzero Pick Power. Infinite
candidates (directional, HDRI, ambient) are weighted by irradiance times
the scene bounding-sphere cross-section.
