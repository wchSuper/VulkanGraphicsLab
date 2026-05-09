#version 450

layout(location = 0) out float outDepth;
layout(location = 1) out float outThickness;

layout(binding = 0) uniform SSFRUBO {
    mat4 view;
    mat4 proj;
    mat4 invProj;
    mat4 invView;
    float pointScale;
    float particleRadius;
    float thicknessScale;
    uint filterRadius;
    float depthSigma;
    vec2 invScreenSize;
    vec2 pad0;
    vec4 foamParams0;
    vec4 foamParams1;
    vec4 pbfParams0;
    vec4 pbfColorAtten;
    uvec4 ssfrRaymarchU0;
    vec4 ssfrRaymarchF0;
    vec4 pbfCaustics0;
    vec4 pbfCausticsIor;
} ubo;

layout(location = 0) flat in float vViewDepth;

void main() {
    vec2 pointPos = gl_PointCoord - vec2(0.5);
    if (length(pointPos) > 0.5) {
        discard;
    }

    float radius = ubo.particleRadius;
    float distFromCenter = radius * 2.0 * length(pointPos);
    float depthOffset = sqrt(max(radius * radius - distFromCenter * distFromCenter, 0.0));

    float viewDepth = vViewDepth - depthOffset;
    vec4 clipPos = ubo.proj * vec4(0.0, 0.0, viewDepth, 1.0);
    float depth01 = clipPos.z / max(clipPos.w, 1e-6);
    if (depth01 >= 0.99999) {
        discard;
    }
    outDepth = clamp(depth01, 0.0, 0.99999);

    float chordThickness = 2.0 * depthOffset;
    outThickness = ubo.thicknessScale * chordThickness;
}
