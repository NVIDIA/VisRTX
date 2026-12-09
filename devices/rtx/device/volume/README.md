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

Renderer ambient illuminates scattering points from infinity.
Marching renderers currently provide attenuation only. There is no emission,
transfer texture, unit distance or material dependency.

Quality traces the phase continuation and
its light connection from the collision itself, without a world-space offset.
A finite connection includes extinction up to the sampled light position,
not beyond it. A mesh light does not shadow its sampled primitive, but a
separate primitive immediately in front of it still blocks the connection.
Directional and environment shadows traverse to scene exit.

Quality chooses between ambient and World light instances (half each if both exist).
Ambient has conditional density `1/(4π)`. At a medium vertex the physical
light proposal mixes a power pick (15/16) with a uniform instance pick
(1/16); if all pick powers are zero it is entirely uniform. Even a dim
instance on a CDF plateau has support. The PDF includes the uniform mass
and the actual fraction of 32-bit draws in the selected power bin. These
are alternative ways to select **one** light, not two light connections;
surface light sampling and its MIS weights are unchanged.

Tracking requires a conservative upper bound on extinction (a majorant).
Built-in voxel range kernels skip nonfinite values when computing extrema;
if a cell has no finite values, its density bound is zero. Regular fields use
per-cell bounds; nonuniform and NanoVDB fields use the global maximum. Custom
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
