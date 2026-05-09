#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SkyboxUBO {
    mat4 invProj;
    mat4 invView;
    mat4 invSkyboxProj;
    float flipVertical;
} ubo;

layout(set = 0, binding = 1) uniform samplerCube skybox;

void main() {
    // Match the fluid / PBR reflection convention: screen pixel -> real
    // camera ray -> world direction -> sample the cubemap. The previous
    // `fragTexCoord * 0.5` step skewed the screen center off the sky center
    // by half the horizontal FOV, which made fluid reflections look offset
    // relative to the background sky.
    vec2 ndc = fragTexCoord * 2.0 - 1.0;

    vec4 clip = vec4(ndc, 1.0, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    vec3 dirView = normalize(viewPos.xyz / viewPos.w);
    if (ubo.flipVertical > 0.5) {
        dirView.y = -dirView.y;
    }
    vec3 dirWorld = normalize((ubo.invView * vec4(dirView, 0.0)).xyz);

    vec3 color = textureLod(skybox, dirWorld, 0.0).rgb;
    outColor = vec4(color, 1.0);
}
