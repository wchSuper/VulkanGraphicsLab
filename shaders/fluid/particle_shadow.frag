#version 450

layout(set = 0, binding = 0) uniform ShadowMapPassUbo {
    mat4 lightViewProj;
    mat4 lightView;
    mat4 lightProj;
    vec4 fluidParticleShadowParams;
} ubo;

layout(location = 0) flat in vec3 vLightViewCenter;
layout(location = 1) flat in float vParticleRadius;

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) {
        discard;
    }

    float sphereZ = sqrt(max(1.0 - r2, 0.0)) * max(vParticleRadius, 1e-6);
    vec3 lightViewPos = vec3(
        vLightViewCenter.xy + uv * vParticleRadius,
        vLightViewCenter.z - sphereZ
    );

    vec4 clipPos = ubo.lightProj * vec4(lightViewPos, 1.0);
    float depth01 = clipPos.z / max(clipPos.w, 1e-6);
    if (depth01 <= 0.0 || depth01 >= 1.0) {
        discard;
    }

    gl_FragDepth = clamp(depth01, 0.0, 0.999999);
}
