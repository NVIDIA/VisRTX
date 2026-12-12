# Transfer-function volumes

For `transferFunction1D`, Quality interprets the first accepted event as
appearance rather than scattering: it deposits the local transfer-function
color times incident path throughput and stops. Opacity controls event
probability, not the brightness of a hit. A missed interval transmits the ray;
the volume remains a shadow attenuator, not a candidate for direct light
sampling. The renderer's ambient light does not change this intrinsic RGB or
opacity (nor the interactive transfer-function composite). Other scene
content can still change the image: e.g., a translucent slab can reveal an
ambient-lit surface behind it. Reflected and diffuse rays can see TF color.

Interactive composites each TF sample front to back: its RGB contributes
with weight `T` times step opacity, where `T` is the incoming transmittance.
Even faint intervals that together cover at most 1% now contribute color and
alpha and attenuate what is behind them. The 1% threshold is for first-hit
AOVs (such as depth and object ID), not for radiance or coverage. A volume
need not be a light source for this rule to apply.

# Principled density volumes (experimental)

A `principled` volume takes a required same-device scalar spatial field
(`density.field`), a finite nonnegative `density` multiplier (default 1), and
a constant RGB single-scattering albedo `scattering` in [0,1] (default white).
Extinction per unit **world distance** is `density` times the field sample;
the scattering coefficient is extinction times `scattering`.
A negative or nonfinite **sample** contributes no extinction at that point.
This applies after field interpolation; it does not replace nonfinite voxels
with zeros before filtering. Field ROI, instance transforms and volume
visibility apply as usual. Only non-overlapping volumes are supported.

Quality samples real collisions and uses the same Henyey–Greenstein phase
function for direct lighting and continuation. Set the scalar float
`anisotropy` to favor forward (positive) or backward (negative) scattering.
Zero (default) is isotropic. Values in [-1,1] are limited to ±0.98 to keep
the lobe finite; nonfinite or out-of-range inputs fall back to isotropic.
Forward follows photon propagation: for directions pointing from the vertex
to the camera and to the light, the phase cosine is `dot(toCamera, -toLight)`.
Quality samples the same phase reciprocally around the camera path’s incident
ray for continuation.

Interactive previews single scattering: per visible interval it selects one
position guided by the camera march and one light (including ambient and hidden
HDRIs). The connection includes surface visibility and volume attenuation up
to the sampled light position. Camera attenuation uses the same jittered bins
as the opacity march. Reduce discretization error in varying density with
`volumeSamplingRate` and `volumeSamplingRateShadows`; accumulating camera
samples reduces sampling noise. Scattering albedo is never displayed as
emission. There is no transfer texture, unit distance or material dependency.

For direct single scattering, the callable proposes one point per clipped
physical-medium interval of length `L`, independent of the number of march
steps. A streaming reservoir picks a jittered bin with mass
`T_before * (1 - exp(-sigma_bin * bin_length))`. Within that bin, the
guided proposal samples a truncated exponential. It mixes this proposal
with 1/8 uniform sampling on the **whole** interval (uniform only if there
is no guide mass). Thus even structure missed by the lattice has support.
Once the march is opaque the guide stops growing, but a uniform tail
sample still integrates its full camera prefix. This reuses the camera
march, not an extra field traversal. The callable evaluates `sigma_s` and
phase bias at the actual point, and returns `T_camera * sigma_s / p_position`,
with both mixture densities evaluated there. Camera transmission includes
earlier intervals and the marched prefix up to the selected point. In a
sparse medium, guiding can turn a vacuum sample (no visibility work) into
an actual shadow query. Compare convergence at equal time as well as equal
sample count.

For both principled and MDL media, Quality and Interactive/default interpret
`ambientColor * ambientRadiance` as constant incident radiance from infinity,
like an equal uniform, camera-invisible HDRI. It is not a backdrop or a
medium emission coefficient, adds nothing in a pure absorber, and does not
change extinction or alpha. At a scattering vertex the light is sampled on
the full sphere, weighted by the phase function and shadowed by surfaces and
intervening media. No surface cosine or ambient occlusion is applied there.

For both principled and MDL media, Quality traces the phase continuation and
its light connection from the collision itself, without a world-space offset.
A finite connection includes extinction up to the sampled light position,
not beyond it. A mesh light does not shadow its sampled primitive, but a
separate primitive immediately in front of it still blocks the connection.
Directional and environment shadows traverse to scene exit.

For incident light, both renderers choose between ambient and World light
instances (half each if both exist).
Ambient has conditional density `1/(4π)`. At a medium vertex the physical
light proposal mixes a power pick (15/16) with a uniform instance pick
(1/16); if all pick powers are zero it is entirely uniform. Even a dim
instance on a CDF plateau has support. The PDF includes the uniform mass
and the actual fraction of 32-bit draws in the selected power bin. These
are alternative ways to select **one** light, not two light connections;
surface light sampling and its MIS weights are unchanged.
A physical light contributes
`T_camera * sigma_s * phase * Li * visibility / (p_position * p_pick * p_light)`
to the preview, with unit conditional mass for delta lights. HDRI picks
mix importance-sampled and uniform texels to cover filtered radiance even in
texels with zero pick mass. As with surface lighting, scaled analytic area
lights inherit the approximation described in `gpu/lightGeometry.h`. One logical
connection checks surface visibility and medium transmittance separately;
shadow paths evaluate extinction only. Progressive accumulation reduces sampling
noise, not finite march-step or early-termination bias.

The shared march can track transmittance separately from coverage. Each
interval integrates optical depth and multiplies incoming `T` by `exp(-tau)`.
For example, `1 - exp(-20)` rounds to one in FP32, but `exp(-20)` still
transmits an order-one signal from a source of intensity `exp(20)`. TF steps
use their unit-distance alpha (so alpha one is fully opaque), not the finite
extinction ceiling used for stochastic tracking. Interactive carries this separate
track on camera paths in volume scenes and on connections from a medium to a
light. Quality preserves positive ratio-tracked transmission along these
connections as well. Surface lighting keeps its existing shadow early-outs.

Tracking requires a conservative upper bound on extinction (a majorant).
Built-in voxel range kernels skip nonfinite values when computing extrema;
if a cell has no finite values, its density bound is zero. Regular fields use
per-cell bounds. Regular NanoVDB fields share one scalar range grid with TF
and isosurfaces. Its cells enclose the nearest/linear filter footprint, including
clamped edge values and background. Positive axis-aligned scale and translation
use local ranges when the sampler's float index map and the traversal box agree
to within the bake's error margin. Other maps (including rotation or shear)
use the union of the ranges, rather than using a potentially unrelated index
bin to skip an object-space cell. This also corrects TF skipping on such maps.
Principled tracking can use the global bound for an individual distant ray if
its float boundary times cannot distinguish local cells accurately. A physical
step length on oblique/reflected maps is derived from the affine voxel edges,
not from the signed components of a transformed diagonal. Nonuniform
rectilinear fields still use their global density maximum. Custom
fields must supply conservative per-cell or global ranges, not just point
samples. A provider's `+inf` upper bound is not a vacuum sample: it fails to
establish a finite majorant, so the entire principled volume is invalid until
the bounds are corrected. Invalid parameters, unavailable bounds, or a scaled
maximum extinction above 2^102 also exclude the volume. Above that limit a
single-precision free-flight step can flush to zero.

Quality sums residual free flights in world-ray units relative to the current
cell entry. A positive FP32 flight can be smaller than one spacing of the
accumulated FP32 distance. If FP32 addition would lose the entire flight,
both distance sampling and shadow ratio tracking switch to an upward-rounded
FP64 sum for the rest of that cell rather than discarding the candidate.

# Experimental MDL volumes

MDL-enabled builds accept the directly requested `mdl` Volume subtype. This is
an experimental subset, not a complete advertised MDL volume extension. The
built-in `transferFunction1D` subtype and its transport remain unchanged.
`shaders/visrtx/volume_transfer_function.mdl` shows how a scalar field can drive
scattering albedo and extinction. Unlike TF1D display color, this albedo only
produces radiance when the medium is lit.

## Inputs and supported scene

- `material`: a same-device `mdl` Material.
- Field-backed domain: `value` is the primary same-device scalar Spatial Field
  and `fieldName` names its varying float scene-data lookup. The primary field
  alone supplies bounds, ROI, marching step, and first-hit gradient; `extent`
  and `stepSize` overrides are not supported.
- Optional `sceneData.<name>` parameters on a field-backed Volume bind more
  same-device scalar Spatial Fields. Names are case-sensitive, nonempty, and
  distinct from `fieldName`. For example, set `fieldName = "density"` and
  `sceneData.temperature = temperatureField`, then use
  `scene::data_lookup_float("density", 0.0)` and
  `scene::data_lookup_float("temperature", 0.0)` in the same MDL material.
  All bound fields probe the same world-space point using the Volume instance’s
  transform and each field’s own grid mapping. Auxiliary fields never change
  the primary domain. Missing, out-of-ROI, or nonfinite auxiliary samples use
  the lookup's fallback and report false to `scene::data_isvalid`. Only varying
  scalar lookups read auxiliary fields; uniform and vector lookups do not.
- Procedural domain: omit `value` and provide `extent`, a finite object-space
  `ANARI_FLOAT32_BOX3` with positive side lengths. No `fieldName` is required and
  no scalar is bound. `stepSize` optionally sets a finite positive object-space
  marching step; the default is the shortest side of the extent divided by 128.
- `extinctionMajorant`: a finite nonnegative float bounding total extinction per
  world distance at every position, parameter/resource state and animation time.
  The supported range is [0, 2^102], inclusive, the same tracking limit as
  native principled extinction. Larger rates can flush a sampled FP32 flight
  to zero; the volume is invalid until recommitted with a supported majorant.

Both domain types use the same instance transforms and segment traversal.
Separated MDL/TF1D domains and multiple instances need no special admission
policy. Overlapping-medium composition is not newly supported. `visible=false`
removes a volume from all traversal. Quality and interactive/default are the
intended propagation modes; no MDL-specific World or Renderer gate is added.

The application must provide a conservative majorant. Local guards stop a
segment on an observed violation; they do not prove conservativeness or report
GPU errors to the host. A zero majorant guarantees zero extinction. It can skip
free-flight and shadow work, but not source evaluation on a radiance ray.

## Filtered lookups at an explicit position

Bind a [`spatialField` sampler](../../README.md#visrtx_sampler_spatial_field)
to an MDL `uniform texture_3d` parameter using the ordinary ANARI sampler
binding. The sampler's `field` can be distinct from the Volume's `value` and
need not share its grid. For example:

```mdl
float3 p = state::transform_point(state::coordinate_internal,
    state::coordinate_object, state::position());
float v = tex::lookup_float(fieldTexture, p + float3(0.1, 0.0, 0.0));
```

Filtered 3D lookups take unnormalized object-space positions. The sampler
applies its input and output transforms as usual and inherits the Spatial
Field's filter. A probe outside the field bounds or ROI, or a nonfinite
sample, contributes a raw scalar zero. Field-backed resources do not
implement texture wrapping, cropping, animated frames, integer texel or
resolution queries. Ordinary image textures keep their existing semantics.
This is independent of `scene::data_lookup_float()`, which still supplies
named field values at the current evaluation point. The application still
has to provide a majorant that bounds the resulting extinction, even if the
shader reads fields away from that point.

## Material properties

MDL evaluates RGB absorption and scattering coefficients. Each must be finite
and nonnegative; their sum must be achromatic. For scalar total extinction
`sigma_t`, RGB albedo is `sigma_s / sigma_t`; zero extinction means no collisions. A relative
spread of at most `4*FLT_EPSILON` times the largest channel total is accepted as
FP32 authoring roundoff. The largest channel total supplies scalar extinction;
there is no absolute tolerance at tiny densities and no grayscale averaging of
unsupported chromatic media. Bound checks retain an error-free sum residual so
rounding cannot conceal an observed majorant violation. When authoring separate
absorption and scattering expressions, bound their *evaluated* channel sums,
not just their algebraic sum. The bundled transfer-function example caps the
very top of its density ramp four FP32 epsilons below one so that setting the
majorant equal to `extinction_scale` works even at saturation.

Quality and interactive/default treat the default `vdf()` and unrecognized
scattering graphs (including VDF mixes) as isotropic. This fallback preserves
both the authored coefficients and emission. For `df::anisotropic_vdf`, they evaluate
`directional_bias` at the quality collision or the interactive connection point,
using the same MDL state and field value as the coefficients. If the bias alone
requires unavailable volume state (e.g. surface texture coordinates), evaluation
also falls back to isotropic; this never relaxes validation of the coefficients
or emission. MDL 1.11.1 §21.3 specifies −1 for backward scattering, 0 for
isotropic, and +1 for forward scattering, but does not prescribe an angular PDF.
VisRTX approximates this with the normalized Henyey–Greenstein phase function,
using bias as the mean scattering cosine `g`. To avoid singular delta lobes,
valid bias is limited to `[-0.98, 0.98]`; an out-of-range or nonfinite input
selects isotropic scattering at that point. Forward follows photon propagation:
for directions pointing from the vertex to the camera and to the light, the
phase cosine is `dot(toCamera, -toLight)`. Quality samples the same phase
reciprocally around the camera path’s incident ray for continuation.

The SDK color slot `volume.emission_intensity` (`SLOT_VOLUME_EMISSION_INTENSITY`,
authored as `material_volume(emission_intensity: ...)`) is interpreted by
VisRTX as a finite nonnegative RGB source `j`: radiance added **per unit world
length**, independent of absorption and scattering. It is not a color multiplied
by `sigma_a`, albedo, or extinction. Surface emission is independent. One scene
unit is one meter in MDL state, so a per-meter coefficient or source is used
unchanged. If the application's world units represent another scale, multiply
per-meter `sigma_a`, `sigma_s`, the majorant, and `j` by meters per world unit
before passing them to VisRTX. Instance scale changes the traveled world length,
not these coefficients.

## Propagation and callable boundary

MDL surface and volume callables occupy independent SBT sections after the fixed
callables. Sparse implementation IDs remain stable in each section; the Renderer
publishes its volume-section base with the launch data after any pipeline rebuild.
A Material may provide both roles without coupling their strides or resource tables.

Three material-specific SBT roles each own the complete segment loop:

- `SampleDistance`: quality free-flight sampling, returning RGB albedo and scalar
  extinction and phase bias at an accepted collision, plus separate segment radiance. On a
  clipped segment let `D` be the world distance from entry to the first real
  collision or exit. One uniform point along that flight contributes `D*j`;
  survival already accounts for transmittance. The renderer adds this term
  times incoming throughput before handling a collision, next interval or
  surface, including on reflected and scattered rays.
- `RatioTrackTransmittance`: quality shadow tracking.
- `RayMarchVolume`: interactive/default extinction and single-scattering preview, plus
  opacity-only marching for their shadow rays.

Native volumes and MDL instantiate the same marching/tracking templates with their
existing typed field samplers. TF1D keeps its macrocell opacity bounds; MDL uses
a single-cell view with the application majorant and does not read TF-specific
opacity data. Sampler selection and initialization happen once per segment.
Generated MDL initialization/coefficient expressions are local symbol calls in
the stitched volume module, not individual SBT entries. MDL state is initialized
at every evaluated point. Built-in field values are sampled locally; custom field
hooks may still require their existing nested callables.

Interactive/default use the same single-scattering estimator as `principled`: a
physical light illuminates a sample in the medium, accounting for both surface
visibility and volume transmittance. Each clipped camera bin of world length `h`
adds `T*j*(-expm1(-sigma_t*h))/sigma_t` (limit `T*j*h` at zero extinction).
Emission does not create first-hit metadata or alpha coverage; shadows
evaluate extinction only. Scattering albedo contributes to the albedo AOV, not
to emitted radiance. Renderer primary/shadow sampling rates and the transformed
ray length determine the lattice spacing. A field gradient, when available,
supplies first-hit normals.

The MDL-enabled `TestPhysicalVolumeEquivalence` regression compares native
and MDL transport on the same generated sparse density grid. Its optional
`--disney-cloud PATH` run uses the quarter-resolution Disney cloud, the same
orthographic view and directional light for both volumes, scale 4, white
albedo, and `g=0.877`. Reading the compressed asset requires zlib at build
time. Compare transmission separately from radiance: individual Quality
paths need not agree, even for identical coefficients.

## State, resources and safeguards

The volume target code owns its initializer, argument block, resource/string
indices and state-usage validation separately from surface code. Supported state
includes world-space position, Instance transforms, animation time, Volume ID,
zero normals and one meter per scene unit. Surface texture coordinates/tangents,
motion, direction and other unsupported dependencies are rejected. Explicit-
coordinate texture lookups and ordinary argument/resource edits are supported.

**MDL coordinates:** VisRTX uses the SDK's world-space internal convention for
both surfaces and volumes. `state::position()` is the world-space shading point.
To anchor a pattern to an instance, use
`state::transform_point(state::coordinate_internal, state::coordinate_object, state::position())`.
Volume traversal and field sampling still use object space. Both roles use the
same loaded module; surface and volume target code and argument blocks remain
separate, and volume target code is generated only on first use.

The field binding belongs to the Volume, not its shared Material. A varying float
lookup returns the raw interpolated scalar. `data_isvalid` indicates binding
presence. The current sample is exposed through the generic varying-float
scene-data binding. Unbound, wrong-type and uniform requests use their authored
fallbacks, just as other scene-data inputs do. Evaluated field values must be
finite even if MDL ignores them.

Ordinary object finalization reports invalid material/field/parameter inputs;
invalid volumes are filtered by the existing volume path. Device guards stop a segment on invalid inputs or nonadvancing
steps to avoid invalid arithmetic and nontermination. Images from unsupported
shader inputs are not guaranteed correct. There is no new GPU error-reporting,
frame-failure publication, accumulation-recovery or callback policy; existing
Frame behavior is unchanged.
