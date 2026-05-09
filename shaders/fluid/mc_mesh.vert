#version 450

layout(location = 0) in vec4 inPos;
layout(location = 1) in vec4 inNormal;

layout(binding = 0) uniform MeshUBO {
    mat4 viewProj;
    vec4 color;
    vec4 cameraPos;
    mat4 view;
    mat4 proj;
    vec4 screenParams;
    vec4 projectionParams;
    uvec4 raymarchU;
    vec4 raymarchF;
} ubo;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec4 vColor;
layout(location = 2) out vec3 vWorldPos;

void main() {
    gl_Position = ubo.viewProj * vec4(inPos.xyz, 1.0);
    vNormal = normalize(inNormal.xyz);
    vColor = ubo.color;
    vWorldPos = inPos.xyz;
}
