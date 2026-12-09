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
