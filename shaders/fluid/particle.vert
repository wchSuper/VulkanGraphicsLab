#version 450

layout(location = 0) in vec4 inPos;
layout(location = 1) in vec4 inVel;

layout(binding = 0) uniform ParticleUBO {
    mat4 viewProj;
    vec4 color;
    float pointScale;
    float speedThreshold;
    float speedSoftness;
    float stretchScale;
} ubo;

layout(location = 0) out vec4 vColor;
layout(location = 1) out vec2 vDir;
layout(location = 2) out float vStretch;
layout(location = 3) out float vSpeedFade;

void main() {
    vec4 clip0 = ubo.viewProj * vec4(inPos.xyz, 1.0);
    gl_Position = clip0;

    float speed = length(inVel.xyz);
    float stretch = clamp(speed * ubo.stretchScale, 0.0, 3.0);
    vStretch = stretch;

    float soft = max(ubo.speedSoftness, 1e-6);
    vSpeedFade = smoothstep(ubo.speedThreshold, ubo.speedThreshold + soft, speed);

    vec4 dClip = ubo.viewProj * vec4(inVel.xyz, 0.0);
    float w0 = clip0.w;
    float invW2 = 1.0 / max(w0 * w0, 1e-12);
    vec2 dNdc = (dClip.xy * w0 - clip0.xy * dClip.w) * invW2;
    float ld = length(dNdc);
    vDir = (ld > 1e-8) ? (dNdc / ld) : vec2(0.0, 1.0);

    float stretchVis = smoothstep(0.0005, 0.003, ld);
    vStretch *= stretchVis;

    float invW = 1.0 / max(abs(gl_Position.w), 1e-6);
    float size = ubo.pointScale * invW;
    size *= (1.0 + 0.35 * stretch);
    gl_PointSize = clamp(size, 1.0, 256.0);
    vColor = ubo.color;
}
