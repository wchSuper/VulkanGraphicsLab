#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;
layout(location = 3) in vec4 inTangent;
layout(location = 4) in vec4 inColor;

layout(location = 0) out vec3 fragWorldPos;
layout(location = 1) out vec3 fragNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out vec4 fragTangent;
layout(location = 4) out vec4 fragColor;
layout(location = 5) out mat3 fragTBN;

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    mat4 mirrorViewProj;
    vec3 cameraPos;
    float enableIBL;
    vec4 mirrorParams;
    vec4 mirrorClipPlane;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 modelMatrix;
} push;

void main() {
    vec4 worldPos = push.modelMatrix * vec4(inPosition, 1.0);
    fragWorldPos = worldPos.xyz;
    
    gl_Position = ubo.proj * ubo.view * worldPos;
    
    mat3 normalMatrix = transpose(inverse(mat3(push.modelMatrix)));
    fragNormal = normalize(normalMatrix * inNormal);
    
    fragTexCoord = inTexCoord;
    fragTangent = inTangent;
    fragColor = inColor;
    
    vec3 T = normalize(normalMatrix * inTangent.xyz);
    vec3 N = fragNormal;
    T = normalize(T - dot(T, N) * N);
    vec3 B = cross(N, T) * inTangent.w;
    fragTBN = mat3(T, B, N);
}
