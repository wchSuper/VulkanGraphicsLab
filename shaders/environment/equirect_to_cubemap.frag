#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D panorama;

layout(push_constant) uniform PushConstants {
    int faceIndex;
} pc;

vec3 cubemapDirection(int faceIndex, float u, float v) {
    switch (faceIndex) {
        case 0: return normalize(vec3( 1.0, -v, -u));
        case 1: return normalize(vec3(-1.0, -v,  u));
        case 2: return normalize(vec3(  u,  1.0,  v));
        case 3: return normalize(vec3(  u, -1.0, -v));
        case 4: return normalize(vec3(  u, -v,  1.0));
        default: return normalize(vec3( -u, -v, -1.0));
    }
}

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
    vec2 ndc = fragTexCoord * 2.0 - 1.0;
    vec3 dir = cubemapDirection(pc.faceIndex, ndc.x, ndc.y);
    vec2 panoUv = fluidX3dPanoramaUv(dir);
    outColor = texture(panorama, panoUv);
}
