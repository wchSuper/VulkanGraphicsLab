#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform SkyboxUBO {
    mat4 invProj;
    mat4 invView;
    mat4 invSkyboxProj;
    float flipVertical;
} ubo;

layout(set = 0, binding = 1) uniform sampler2D panorama;

vec2 fluidX3dPanoramaUv(vec3 dirWorld) {
    const float pi = 3.14159265358979323846;
    const float invPi = 1.0 / pi;
    const float invTau = 0.5 / pi;
    vec3 d = normalize(vec3(dirWorld.x, dirWorld.z, dirWorld.y));
    float u = atan(d.x, d.y) * invTau + 0.5;
    float v = 0.5 - asin(clamp(d.z, -1.0, 1.0)) * invPi;
    u -= floor(u);
    v = clamp(v, 0.0, 1.0);
    return vec2(u, v);
}

void main() {
    // Use the real camera inverse projection (same one used by PBR, fluid
    // reflections, IBL, etc.) so the visible sky and any reflection of the sky
    // sample the panorama at the same world-space direction for a given screen
    // pixel. The previous path multiplied fragTexCoord by 0.5 (which shifted
    // the center of the sky off-screen by half the panorama FOV) and used a
    // custom wide `invSkyboxProj`, both of which caused fluid reflections to
    // appear misaligned relative to the background sky.
    vec2 ndc = fragTexCoord * 2.0 - 1.0;

    vec4 clip = vec4(ndc, 1.0, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    vec3 dirView = normalize(viewPos.xyz / viewPos.w);
    if (ubo.flipVertical > 0.5) {
        dirView.y = -dirView.y;
    }
    vec3 dirWorld = normalize((ubo.invView * vec4(dirView, 0.0)).xyz);

    vec3 color = textureLod(panorama, fluidX3dPanoramaUv(dirWorld), 0.0).rgb;
    outColor = vec4(color, 1.0);
}
