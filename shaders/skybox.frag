#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SkyboxUBO {
    mat4 invProj;
    mat4 invView;
    float flipVertical;
} ubo;

layout(set = 0, binding = 1) uniform samplerCube skybox;

void main() {
    vec2 uv = fragTexCoord * 0.5;
    vec2 ndc = uv * 2.0 - 1.0;

    vec4 clip = vec4(ndc, 1.0, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    vec3 dirView = normalize(viewPos.xyz / viewPos.w);
    if (ubo.flipVertical > 0.5) {
        dirView.y = -dirView.y;
    }
    vec3 dirWorld = normalize((ubo.invView * vec4(dirView, 0.0)).xyz);

    vec3 color = texture(skybox, dirWorld).rgb;
    outColor = vec4(color, 1.0);
}
