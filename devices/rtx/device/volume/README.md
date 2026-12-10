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

For principled media, Quality and Interactive/default interpret
`ambientColor * ambientRadiance` as constant incident radiance from infinity,
like an equal uniform, camera-invisible HDRI. It is not a backdrop or a
medium emission coefficient, adds nothing in a pure absorber, and does not
change extinction or alpha. At a scattering vertex the light is sampled on
the full sphere, weighted by the phase function and shadowed by surfaces and
intervening media. No surface cosine or ambient occlusion is applied there.

Quality traces the phase continuation and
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
