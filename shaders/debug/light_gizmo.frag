#version 450

layout(location = 0) in vec4 outColor;
layout(location = 0) out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r = length(p);
    float aa = max(fwidth(r), 1.0 / 28.0);
    float alpha = 1.0 - smoothstep(0.88 - aa, 0.88 + aa, r);
    if (alpha <= 0.001) {
        discard;
    }

    fragColor = vec4(outColor.rgb, alpha);
}
