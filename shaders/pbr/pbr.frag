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
    mat4 mirrorViewProj;
    vec3 cameraPos;
    float enableIBL;
    vec4 mirrorParams;
    vec4 mirrorClipPlane;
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
    // Scene-wide ambient color. Used as a cheap fill term so surfaces don't go
    // fully black when IBL is disabled.
    vec3 ambientColor;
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
    int materialModel;
    int materialSemantic;
    float ior;
    float transmissionFactor;
    float thickness;
    vec3 attenuationColor;
    float attenuationDistance;
    float refractionStrength;
    vec3 padding;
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
    if (ubo.mirrorParams.y > 0.5 && dot(vec4(fragWorldPos, 1.0), ubo.mirrorClipPlane) < -0.002) {
        discard;
    }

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
    if (material.materialSemantic == 1) {
        metallic = 0.0;
        roughness = min(roughness, 0.35);
    } else if (material.materialSemantic == 2) {
        metallic = 0.0;
        roughness = max(roughness, 0.58);
    } else if (material.materialSemantic == 3) {
        metallic = 1.0;
        roughness = min(roughness, 0.06);
    } else if (material.materialSemantic == 4) {
        metallic = 1.0;
        roughness = min(roughness, 0.12);
    }
    bool isMetalSurface = (material.materialSemantic == 4) || (metallic > 0.55 && roughness < 0.65);
    
    // Get normal
    vec3 N = getNormal();
    vec3 V = normalize(ubo.cameraPos - fragWorldPos);
    // Only flip the shading normal for genuinely back-facing fragments on
    // double-sided materials. The old `dot(N, V) < 0` test used the
    // interpolated smooth normal, which can cross zero in the middle of a
    // front-facing triangle at grazing angles and produce a view-dependent
    // dark band that slides across the surface as the camera moves.
    if (!gl_FrontFacing) {
        N = -N;
    }
    vec3 R = reflect(-V, N);
    
    // Calculate F0 (reflectance at normal incidence)
    vec3 F0 = vec3(0.04);
    F0 = mix(F0, albedo, metallic);
    if (material.materialSemantic == 3) {
        F0 = mix(vec3(0.86), albedo, 0.25);
    } else if (isMetalSurface) {
        F0 = max(F0, mix(vec3(0.74, 0.76, 0.78), albedo, 0.45));
    }
    
    bool iblEnabled = (ubo.enableIBL > 0.5);

    // Direct lighting (point / directional / spot). When IBL is enabled,
    // the environment becomes the sole lighting source for opaque PBR, so
    // analytical lights are skipped entirely.
    vec3 Lo = vec3(0.0);
    if (!iblEnabled || isMetalSurface) {
        for (int i = 0; i < lightsUbo.numLights; i++) {
            Lo += calculateDirectLight(lightsUbo.lights[i], N, V, F0, albedo, metallic, roughness);
        }
    }

    // ---- UE-style split-sum IBL --------------------------------------------
    // Diffuse: pre-convolved cosine-hemisphere irradiance, indexed by N.
    // Specular: pre-filtered GGX environment, roughness -> mip LOD, indexed by R;
    //           multiplied by the precomputed 2D BRDF LUT (DFG1 scale + DFG2 bias).
    float NoV = max(dot(N, V), 0.0);
    vec3 ambient = vec3(0.0);
    vec3 iblSharpReflection = vec3(0.0);
    vec3 iblSpecular = vec3(0.0);
    if (iblEnabled) {
        vec3 F = fresnelSchlickRoughness(NoV, F0, roughness);
        vec3 kS = F;
        vec3 kD = (vec3(1.0) - kS) * (1.0 - metallic);

        vec3 irradiance = texture(irradianceMap, N).rgb;
        vec3 diffuse = irradiance * albedo;

        int prefilteredLevels = textureQueryLevels(prefilteredMap);
        float maxMip = float(max(prefilteredLevels - 1, 0));
        // The sharp reflection path samples the raw environment cubemap, so
        // clamp HDR peaks here too -- otherwise very smooth surfaces surface
        // bright sky spikes as crisp "glyph-like" fireflies that tonemapping
        // compresses into high-contrast blocks. Matches the prefilter clamp.
        vec3 sharpEnvColor = min(textureLod(environmentMap, R, 0.0).rgb, vec3(10.0));
        // Safety clamp on the prefiltered sample -- the compute shader
        // already clamps per-sample radiance but fp16 accumulation and
        // subsequent trilinear interpolation can still produce small
        // overshoots; capping at 1.0 matches the prefilter clamp magnitude
        // and guarantees specular can't spike beyond the fresnel * brdf
        // budget into a visible firefly.
        vec3 prefilteredColor = min(textureLod(prefilteredMap, R, roughness * maxMip).rgb,
                                    vec3(10.0));
        float prefilterBlend = smoothstep(0.0, 0.18, roughness);
        vec3 specularEnv = mix(sharpEnvColor, prefilteredColor, prefilterBlend);

        vec2 brdf = texture(brdfLUT, vec2(NoV, roughness)).rg;
        vec3 specular = specularEnv * (F * brdf.x + brdf.y);
        iblSharpReflection = sharpEnvColor * F;
        iblSpecular = specular;

        ambient = kD * diffuse + specular;
        if (material.materialSemantic == 2) {
            ambient += specular * 0.12;
        } else if (material.materialSemantic == 3) {
            ambient = specular * 1.25;
        } else if (isMetalSurface) {
            ambient = specular * 1.55 + diffuse * 0.025;
        }

        // Apply ambient occlusion
        if (material.hasOcclusionTexture == 1) {
            float ao = texture(occlusionTexture, fragTexCoord).r;
            ambient *= mix(1.0, ao, material.occlusionStrength);
        }
    }

    // IBL on: the environment is the only lighting source. Analytical
    // lights and the fallback scene ambient are both ignored so the
    // result is driven purely by the loaded skybox environment.
    // IBL off: fall back on analytical lights + scene ambient so
    // surfaces with no environment don't render pitch black.
    float hemi = clamp(N.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 hemiTint = mix(vec3(0.82, 0.80, 0.76), vec3(0.92, 0.97, 1.04), hemi);
    vec3 sceneAmbient = lightsUbo.ambientColor * albedo * hemiTint * (1.25 - metallic * 0.75);
    sceneAmbient += lightsUbo.ambientColor * albedo * vec3(0.72, 0.76, 0.82) * (1.0 - metallic) * 0.35;
    vec3 color = iblEnabled ? ambient
                            : (Lo + sceneAmbient);
    if (iblEnabled && isMetalSurface) {
        color += Lo * 0.45;
    }
    if (isMetalSurface) {
        vec3 metalSky = mix(vec3(0.055, 0.06, 0.065), vec3(1.15, 1.12, 1.02), smoothstep(-0.25, 0.75, R.y));
        vec3 metalWall = mix(vec3(0.08, 0.085, 0.09), vec3(0.68, 0.72, 0.76), smoothstep(-0.65, 0.65, R.x));
        float rim = pow(clamp(1.0 - NoV, 0.0, 1.0), 2.0);
        float longHighlightA = pow(max(dot(N, normalize(vec3(-0.35, 0.72, 0.6))), 0.0), 18.0);
        float longHighlightB = pow(max(dot(N, normalize(vec3(0.7, 0.42, -0.55))), 0.0), 28.0);
        float reflectionStripe = pow(1.0 - abs(dot(R, normalize(vec3(0.0, 0.94, 0.34)))), 18.0);
        vec3 chromeReflection = mix(metalWall, metalSky, 0.55) * F0 * 1.65;
        chromeReflection += vec3(1.0, 0.95, 0.82) * longHighlightA * 1.35;
        chromeReflection += vec3(0.62, 0.78, 1.0) * longHighlightB * 0.9;
        chromeReflection += vec3(1.0) * reflectionStripe * 0.32;
        chromeReflection += vec3(0.9, 0.96, 1.0) * rim * 0.7;
        if (iblEnabled) {
            float reflectionBoost = metallic * (0.22 + 0.58 * (1.0 - roughness));
            color = max(color + iblSharpReflection * reflectionBoost + iblSpecular * 0.35, albedo * 0.12);
        } else {
            color = mix(color, chromeReflection + Lo * 0.65, 0.82);
        }
        color = max(color, albedo * 0.18);
    }
    
    // Add emissive
    vec3 emissive = material.emissiveFactor;
    if (material.hasEmissiveTexture == 1) {
        emissive *= texture(emissiveTexture, fragTexCoord).rgb;
    }
    if (material.materialSemantic == 1) {
        emissive += max(albedo * 1.35, material.emissiveFactor * 0.35);
    }
    color += emissive;
    
    // Tone mapping (Reinhard)
    color = color / (color + vec3(1.0));
    
    // Gamma correction
    color = pow(color, vec3(1.0 / 2.2));
    
    outColor = vec4(color, baseColor.a);
}
