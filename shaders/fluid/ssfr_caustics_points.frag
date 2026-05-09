#version 450

layout(location = 0) in vec4 vColor;
layout(location = 0) out vec4 outColor;

void main() {
    // Flat splat matching PBF's causticsPoint.frag exactly: no falloff,
    // constant colour over the entire point sprite disc.  The separable
    // Gaussian compute blur that follows photon splatting smooths the
    // hard disc edges into continuous caustic curves.  Applying a
    // fragment-level Gaussian on top of a compute-level Gaussian
    // double-smears the result into a hazy wash and is redundant.
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    if (dot(uv, uv) >= 1.0) {
        discard;
    }

    if (vColor.a <= 1e-8 && max(max(vColor.r, vColor.g), vColor.b) <= 1e-8) {
        discard;
    }

    outColor = vColor;
}
