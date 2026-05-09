#version 450

layout(location = 0) in vec4 inPos;
layout(location = 1) in vec4 inVel;

layout(set = 0, binding = 0) uniform ShadowMapPassUbo {
    mat4 lightViewProj;
    mat4 lightView;
    mat4 lightProj;
    vec4 fluidParticleShadowParams;
} ubo;

layout(location = 0) flat out vec3 vLightViewCenter;
layout(location = 1) flat out float vParticleRadius;

void main() {
    vec4 lightViewPos = ubo.lightView * vec4(inPos.xyz, 1.0);
    vLightViewCenter = lightViewPos.xyz;
    vParticleRadius = max(ubo.fluidParticleShadowParams.y, 1e-6);

    gl_Position = ubo.lightProj * lightViewPos;

    float pointScale = abs(ubo.lightProj[1][1]) * vParticleRadius * max(ubo.fluidParticleShadowParams.x, 1.0) * max(ubo.fluidParticleShadowParams.z, 1e-6);
    float invW = 1.0 / max(abs(gl_Position.w), 1e-6);
    gl_PointSize = clamp(pointScale * invW, 1.0, 1024.0);
}
