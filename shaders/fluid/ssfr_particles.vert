#version 450

layout(location = 0) in vec4 inPos;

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

layout(location = 0) flat out float vViewDepth;

void main() {
    vec4 viewPos = ubo.view * vec4(inPos.xyz, 1.0);
    vViewDepth = viewPos.z;

    gl_Position = ubo.proj * viewPos;
    float invW = 1.0 / max(abs(gl_Position.w), 1e-6);
    gl_PointSize = clamp(ubo.pointScale * invW, 2.0, 256.0);
}
