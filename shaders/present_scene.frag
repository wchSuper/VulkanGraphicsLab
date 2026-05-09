#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D inputColor;

vec3 tonemapAces(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec2 uv = fragTexCoord;
    vec4 c = texture(inputColor, uv);
    vec3 rgb = max(c.rgb, vec3(0.0));
    float m = max(rgb.r, max(rgb.g, rgb.b));
    vec3 tm = tonemapAces(rgb);
    float w = smoothstep(1.0, 1.5, m);
    rgb = mix(rgb, tm, w);
    outColor = vec4(clamp(rgb, 0.0, 1.0), c.a);
}
