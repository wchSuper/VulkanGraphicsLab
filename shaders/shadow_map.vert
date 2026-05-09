#version 450

layout(location = 0) in vec3 inPosition;

layout(set = 0, binding = 0) uniform ShadowMapPassUbo {
    mat4 lightViewProj;
} ubo;

layout(push_constant) uniform PushConstants {
    mat4 model;
} pc;

void main() {
    gl_Position = ubo.lightViewProj * pc.model * vec4(inPosition, 1.0);
}
