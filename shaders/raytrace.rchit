#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

struct Vertex {
    vec3 position;
    vec3 normal;
    vec2 texCoord;
    vec4 tangent;
    vec4 color;
};

layout(buffer_reference, scalar) readonly buffer VertexBuffer {
    Vertex vertices[];
};

layout(buffer_reference, scalar) readonly buffer IndexBuffer {
    uint indices[];
};

struct SceneInstanceGpu {
    uint64_t vertexAddress;
    uint64_t indexAddress;
    vec4 baseColorRoughness;
    vec4 emissionMetallic;
    vec4 glassParams;
    vec4 attenuationColorDistance;
};

layout(set = 0, binding = 2, scalar) readonly buffer SceneInstances {
    SceneInstanceGpu instances[];
} sceneInstances;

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

hitAttributeEXT vec2 attribs;

void main() {
    uint instanceIndex = gl_InstanceCustomIndexEXT;
    SceneInstanceGpu instanceData = sceneInstances.instances[instanceIndex];
    VertexBuffer vertexBuffer = VertexBuffer(instanceData.vertexAddress);
    IndexBuffer indexBuffer = IndexBuffer(instanceData.indexAddress);

    uint triBase = gl_PrimitiveID * 3u;
    uint i0 = indexBuffer.indices[triBase + 0u];
    uint i1 = indexBuffer.indices[triBase + 1u];
    uint i2 = indexBuffer.indices[triBase + 2u];

    Vertex v0 = vertexBuffer.vertices[i0];
    Vertex v1 = vertexBuffer.vertices[i1];
    Vertex v2 = vertexBuffer.vertices[i2];

    // 插值hit pos坐标
    vec3 barycentrics = vec3(1.0 - attribs.x - attribs.y, attribs.x, attribs.y);
    vec3 localPos = v0.position * barycentrics.x + v1.position * barycentrics.y + v2.position * barycentrics.z;

    vec3 localNormal = normalize(v0.normal * barycentrics.x + v1.normal * barycentrics.y + v2.normal * barycentrics.z);
    vec3 worldPos = vec3(gl_ObjectToWorldEXT * vec4(localPos, 1.0));
    mat3 normalMatrix = transpose(mat3(gl_WorldToObjectEXT));
    vec3 worldNormal = normalize(normalMatrix * localNormal);
    if (dot(worldNormal, gl_WorldRayDirectionEXT) > 0.0) {
        worldNormal = -worldNormal;
    }

    payload.hit = 1u;
    payload.t = gl_HitTEXT;
    payload.position = worldPos;
    payload.normal = worldNormal;
    payload.baseColor = instanceData.baseColorRoughness.rgb;
    payload.roughness = instanceData.baseColorRoughness.a;
    payload.emission = instanceData.emissionMetallic.rgb;
    payload.metallic = instanceData.emissionMetallic.a;
    payload.ior = instanceData.glassParams.x;
    payload.transmission = instanceData.glassParams.y;
    payload.thickness = instanceData.glassParams.z;
    payload.refractionStrength = instanceData.glassParams.w;
    payload.attenuationColor = instanceData.attenuationColorDistance.rgb;
    payload.attenuationDistance = instanceData.attenuationColorDistance.a;
}
