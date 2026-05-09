#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D inputColor;

vec3 brightPass(vec3 c) {
    float m = max(c.r, max(c.g, c.b));
    float w = smoothstep(1.25, 2.5, m);
    return c * w;
}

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
    vec2 invSize = 1.0 / max(vec2(textureSize(inputColor, 0)), vec2(1.0));
    vec3 glow = brightPass(rgb) * 0.04;
    vec2 r1 = invSize * 3.0;
    vec2 r2 = invSize * 8.0;
    glow += brightPass(texture(inputColor, clamp(uv + vec2( r1.x, 0.0), vec2(0.0), vec2(1.0))).rgb) * 0.025;
    glow += brightPass(texture(inputColor, clamp(uv + vec2(-r1.x, 0.0), vec2(0.0), vec2(1.0))).rgb) * 0.025;
    glow += brightPass(texture(inputColor, clamp(uv + vec2(0.0,  r1.y), vec2(0.0), vec2(1.0))).rgb) * 0.025;
    glow += brightPass(texture(inputColor, clamp(uv + vec2(0.0, -r1.y), vec2(0.0), vec2(1.0))).rgb) * 0.025;
    glow += brightPass(texture(inputColor, clamp(uv + vec2( r2.x,  r2.y), vec2(0.0), vec2(1.0))).rgb) * 0.015;
    glow += brightPass(texture(inputColor, clamp(uv + vec2(-r2.x,  r2.y), vec2(0.0), vec2(1.0))).rgb) * 0.015;
    glow += brightPass(texture(inputColor, clamp(uv + vec2( r2.x, -r2.y), vec2(0.0), vec2(1.0))).rgb) * 0.015;
    glow += brightPass(texture(inputColor, clamp(uv + vec2(-r2.x, -r2.y), vec2(0.0), vec2(1.0))).rgb) * 0.015;
    rgb += glow * 0.35;
    float m = max(rgb.r, max(rgb.g, rgb.b));
    vec3 tm = tonemapAces(rgb);
    float w = smoothstep(1.0, 1.5, m);
    rgb = mix(rgb, tm, w);
    outColor = vec4(clamp(rgb, 0.0, 1.0), c.a);
}
