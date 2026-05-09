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
    mat4 view;
    mat4 proj;
    vec4 lightDirIntensity;
    vec4 lightColorAmbient;
    float particleRadius;
    float specPower;
    float specIntensity;
    float pad0;
} ubo;

layout(location = 0) flat out float vViewDepth;

void main() {
    vec4 viewPos = ubo.view * vec4(inPos.xyz, 1.0);
    vViewDepth = viewPos.z;

    gl_Position = ubo.proj * viewPos;

    float invW = 1.0 / max(abs(gl_Position.w), 1e-6);
    gl_PointSize = clamp(ubo.pointScale * invW, 2.0, 256.0);
}
