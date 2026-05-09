#version 460
#extension GL_EXT_ray_tracing : require

struct HitPayload {
    vec3 position;
    float t;
    vec3 normal;
    float roughness;
    vec3 baseColor;
    float metallic;
    vec3 emission;
    uint hit;
    float ior;
    float transmission;
    float thickness;
    float refractionStrength;
    vec3 attenuationColor;
    float attenuationDistance;
};

layout(location = 0) rayPayloadInEXT HitPayload payload;

void main() {
    payload.hit = 0u;
    payload.t = gl_RayTmaxEXT;
    payload.position = vec3(0.0);
    payload.normal = vec3(0.0);
    payload.baseColor = vec3(0.0);
    payload.roughness = 1.0;
    payload.metallic = 0.0;
    payload.emission = vec3(0.0);
    payload.ior = 1.0;
    payload.transmission = 0.0;
    payload.thickness = 0.0;
    payload.refractionStrength = 0.0;
    payload.attenuationColor = vec3(1.0);
    payload.attenuationDistance = 0.0;
}
