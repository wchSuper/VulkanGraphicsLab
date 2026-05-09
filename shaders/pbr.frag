#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragTangent;
layout(location = 4) in vec4 fragColor;
layout(location = 5) in mat3 fragTBN;

layout(location = 0) out vec4 outColor;

// Global uniforms
layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    vec3 cameraPos;
    float padding;
} ubo;

struct Light {
    vec4 position;
    vec4 color;
    vec4 direction;
    float intensity;
    float range;
    float innerConeAngle;
    float outerConeAngle;
    int type;
    vec3 padding;
};

layout(set = 0, binding = 1) uniform LightsUBO {
    Light lights[8];
    int numLights;
    vec3 padding;
} lightsUbo;

// IBL textures
layout(set = 0, binding = 2) uniform samplerCube irradianceMap;
layout(set = 0, binding = 3) uniform samplerCube prefilteredMap;
layout(set = 0, binding = 4) uniform sampler2D brdfLUT;
layout(set = 0, binding = 5) uniform samplerCube environmentMap;

// Material uniforms
layout(set = 1, binding = 0) uniform MaterialUBO {
    vec4 baseColorFactor;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    vec3 emissiveFactor;
    float alphaCutoff;
    int hasBaseColorTexture;
    int hasMetallicRoughnessTexture;
    int hasNormalTexture;
    int hasOcclusionTexture;
    int hasEmissiveTexture;
    int alphaMode;
    vec2 padding;
} material;

layout(set = 1, binding = 1) uniform sampler2D baseColorTexture;
layout(set = 1, binding = 2) uniform sampler2D metallicRoughnessTexture;
layout(set = 1, binding = 3) uniform sampler2D normalTexture;
layout(set = 1, binding = 4) uniform sampler2D occlusionTexture;
layout(set = 1, binding = 5) uniform sampler2D emissiveTexture;

const float PI = 3.14159265359;
const float EPSILON = 0.0001;

// PBR functions
float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float NdotH2 = NdotH * NdotH;

    float nom = a2;
    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    denom = PI * denom * denom;

    return nom / max(denom, EPSILON);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = (roughness + 1.0);
    float k = (r * r) / 8.0;

    float nom = NdotV;
    float denom = NdotV * (1.0 - k) + k;

    return nom / max(denom, EPSILON);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = max(dot(N, V), 0.0);
    float NdotL = max(dot(N, L), 0.0);
    float ggx2 = GeometrySchlickGGX(NdotV, roughness);
    float ggx1 = GeometrySchlickGGX(NdotL, roughness);

    return ggx1 * ggx2;
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

// 专治粗糙物体边缘漏光
vec3 fresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
    return F0 + (max(vec3(1.0 - roughness), F0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec2 envBRDFApprox(float NoV, float roughness) {
    vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return vec2(-1.04, 1.04) * a004 + r.zw;
}

vec3 getNormal() {
    vec3 N = normalize(fragNormal);
    
    if (material.hasNormalTexture == 1) {
        vec3 tangentNormal = texture(normalTexture, fragTexCoord).xyz * 2.0 - 1.0;
        tangentNormal.xy *= material.normalScale;
        N = normalize(fragTBN * tangentNormal);
    }
    
    return N;
}

vec3 calculateDirectLight(Light light, vec3 N, vec3 V, vec3 F0, vec3 albedo, float metallic, float roughness) {
    vec3 L;
    float attenuation = 1.0;
    
    if (light.type == 0) {
        // Directional light
        L = normalize(-light.direction.xyz);
    } else if (light.type == 1) {
        // Point light
        vec3 lightVec = light.position.xyz - fragWorldPos;
        float distance = length(lightVec);
        L = normalize(lightVec);
        attenuation = 1.0 / (distance * distance);
        
        if (light.range > 0.0) {
            attenuation *= max(1.0 - pow(distance / light.range, 4.0), 0.0);
        }
    } else {
        // Spot light
        vec3 lightVec = light.position.xyz - fragWorldPos;
        float distance = length(lightVec);
        L = normalize(lightVec);
        
        float theta = dot(L, normalize(-light.direction.xyz));
        float epsilon = light.innerConeAngle - light.outerConeAngle;
        float spotIntensity = clamp((theta - light.outerConeAngle) / epsilon, 0.0, 1.0);
        
        attenuation = spotIntensity / (distance * distance);
    }
    
    vec3 H = normalize(V + L);
    vec3 radiance = light.color.rgb * light.intensity * attenuation;
    
    // Cook-Torrance BRDF
    float NDF = DistributionGGX(N, H, roughness);
    float G = GeometrySmith(N, V, L, roughness);
    vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
    
    vec3 numerator = NDF * G * F;
    float denominator = 4.0 * max(dot(N, V), 0.0) * max(dot(N, L), 0.0) + EPSILON;
    vec3 specular = numerator / denominator;
    
    vec3 kS = F;
    vec3 kD = vec3(1.0) - kS;
    kD *= 1.0 - metallic;
    
    float NdotL = max(dot(N, L), 0.0);
    
    return (kD * albedo / PI + specular) * radiance * NdotL;
}

void main() {
    // Get base color
    vec4 baseColor = material.baseColorFactor * fragColor;
    if (material.hasBaseColorTexture == 1) {
        baseColor *= texture(baseColorTexture, fragTexCoord);
    }
    
    // Alpha handling
    if (material.alphaMode == 1) {
        // Mask mode
        if (baseColor.a < material.alphaCutoff) {
            discard;
        }
    }
    
    vec3 albedo = baseColor.rgb;
    
    // Get metallic and roughness
    float metallic = material.metallicFactor;
    float roughness = material.roughnessFactor;
    if (material.hasMetallicRoughnessTexture == 1) {
        vec4 mrSample = texture(metallicRoughnessTexture, fragTexCoord);
        metallic *= mrSample.b;
        roughness *= mrSample.g;
    }
    roughness = clamp(roughness, 0.04, 1.0);
    
    // Get normal
    vec3 N = getNormal();
    vec3 V = normalize(ubo.cameraPos - fragWorldPos);
    if (dot(N, V) < 0.0) {
        N = -N;
    }
    vec3 R = reflect(-V, N);
    
    // Calculate F0 (reflectance at normal incidence)
    vec3 F0 = vec3(0.04);
    F0 = mix(F0, albedo, metallic);
    
    // Direct lighting
    vec3 Lo = vec3(0.0);
    for (int i = 0; i < lightsUbo.numLights; i++) {
        Lo += calculateDirectLight(lightsUbo.lights[i], N, V, F0, albedo, metallic, roughness);
    }
    
    // Ambient lighting (IBL)
    float NoV = max(dot(N, V), 0.0);
    vec3 F = fresnelSchlickRoughness(NoV, F0, roughness);
    vec3 kS = F;
    vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

    int prefilteredLevels = textureQueryLevels(prefilteredMap);
    float maxMip = float(max(prefilteredLevels - 1, 0));

    vec3 irradiance = textureLod(irradianceMap, N, maxMip).rgb;
    vec3 diffuse = irradiance * albedo;

    vec3 prefilteredColor = textureLod(prefilteredMap, R, roughness * maxMip).rgb;
    vec2 brdf = envBRDFApprox(NoV, roughness);
    vec3 specular = prefilteredColor * (F * brdf.x + brdf.y);

    vec3 ambient = kD * diffuse + specular;
    
    // Apply ambient occlusion
    if (material.hasOcclusionTexture == 1) {
        float ao = texture(occlusionTexture, fragTexCoord).r;
        ambient *= mix(1.0, ao, material.occlusionStrength);
    }
    
    vec3 color = ambient + Lo;
    
    // Add emissive
    vec3 emissive = material.emissiveFactor;
    if (material.hasEmissiveTexture == 1) {
        emissive *= texture(emissiveTexture, fragTexCoord).rgb;
    }
    color += emissive;
    
    // Tone mapping (Reinhard)
    color = color / (color + vec3(1.0));
    
    // Gamma correction
    color = pow(color, vec3(1.0 / 2.2));
    
    outColor = vec4(color, baseColor.a);
}
