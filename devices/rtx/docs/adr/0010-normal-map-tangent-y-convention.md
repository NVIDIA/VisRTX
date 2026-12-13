# Hit-local normal-map tangent frames use glTF Y

ANARI specifies that `normal` and `clearcoatNormal` samplers return tangent-space
normals, but does not specify the direction of tangent-space +Y. On RTX triangle
and quad hits without authored tangents, VisRTX approximates the frame from the
hit primitive's position and texture-coordinate derivatives. T follows +dP/du
and B points toward −dP/dv, matching the glTF normal-map convention.

Native PBR image2D normal samplers use their own input attribute and linear
input transform. On quads, texture coordinates are differentiated bilinearly,
while position derivatives come from the triangle actually hit. Each MDL texture
space uses its corresponding raw attribute; this does not track
arbitrary coordinate remapping inside MDL graphs. Missing or degenerate charts
still use a normal-only orthonormal basis. Authored tangents remain authoritative,
with the supplied handedness in B = w · cross(N, T).

## Considered Options

- **Generate smooth tangents across adjacent faces.** This requires mesh-wide
  preprocessing and generated buffers. The fallback deliberately uses only the
  hit primitive, avoiding both costs.
- **Use only a normal-based frame.** This disregards rotated or mirrored texture
  coordinates even when valid UVs are available.
- **Point B toward increasing V.** This can make glTF normal maps disagree with
  matching authored tangents when the importer omits them or the application
  removes them.

## Consequences

The local approximation is not MikkTSpace and does not smooth across faces.
Applications that require the exact frame used for baking a normal map should
supply matching tangents through the API.

The debug renderer's `tU` and `tV` methods encode the resolved world-space
native PBR base normal-map axes in RGB without sampling the map. The
`tU.handedness` method uses the same frame. These methods show black when
the binding does not apply; they do not display the normal-only hit frame.
