#version 450

layout(location = 0) in vec4 vColor;
layout(location = 1) in vec2 vDir;
layout(location = 2) in float vStretch;
layout(location = 3) in float vSpeedFade;
layout(location = 0) out vec4 outColor;

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;

    vec2 dir = normalize(vDir);
    vec2 perp = vec2(-dir.y, dir.x);
    float along = dot(uv, dir);
    float across = dot(uv, perp);

    float a = 1.0 + 1.10 * clamp(vStretch, 0.0, 3.0);
    float b = 1.0;
    float r2 = (along * along) / (a * a) + (across * across) / (b * b);

    float alpha = exp(-12.0 * r2);
    float edge = max(0.0, 1.0 - r2);
    alpha *= edge * edge * edge;
    alpha *= clamp(vSpeedFade, 0.0, 1.0);

    float aOut = vColor.a * alpha;
    if (aOut <= 5e-4) {
        discard;
    }
    outColor = vec4(vColor.rgb * aOut, aOut);
}
