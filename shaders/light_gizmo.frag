#version 450

layout(location = 0) in vec4 outColor;
layout(location = 0) out vec4 fragColor;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) {
        discard;
    }

    float r = sqrt(r2);
    float alpha = 1.0 - smoothstep(0.7, 1.0, r);
    fragColor = vec4(outColor.rgb, alpha);
}
