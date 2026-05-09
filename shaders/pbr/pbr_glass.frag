#version 450

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragTangent;
layout(location = 4) in vec4 fragColor;
layout(location = 5) in mat3 fragTBN;

layout(location = 0) out vec4 outColor;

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
    vec3 ambientColor;
} lightsUbo;

// Same split-sum IBL textures as the opaque PBR pass.
layout(set = 0, binding = 2) uniform samplerCube irradianceMap;
layout(set = 0, binding = 3) uniform samplerCube prefilteredMap;
layout(set = 0, binding = 4) uniform sampler2D   brdfLUT;
layout(set = 0, binding = 5) uniform samplerCube environmentMap;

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

layout(set = 2, binding = 0) uniform sampler2D sceneColor;
layout(set = 2, binding = 1) uniform sampler2D sceneDepth;
layout(set = 2, binding = 2) uniform sampler2D mirrorReflection;

const float EPSILON = 1e-6;

float deviceDepthToViewZ(float z) {
    float a = ubo.proj[2][2];
    float b = ubo.proj[3][2];
    return b / (z - a);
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

vec3 sampleSceneColorBlur(vec2 uv, vec2 invSize, float radiusPx) {
    float r = max(radiusPx, 0.0);
    if (r < 0.25) {
        return texture(sceneColor, uv).rgb;
    }

    vec2 o = invSize * r;

    vec3 c = texture(sceneColor, uv).rgb * 0.3333333;
    c += texture(sceneColor, clamp(uv + vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(-o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(0.0, -o.y), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    return c;
}

vec2 projectViewToUv(vec3 viewPos) {
    vec4 clip = ubo.proj * vec4(viewPos, 1.0);
    vec2 ndc = clip.xy / max(abs(clip.w), EPSILON);
    return ndc * 0.5 + 0.5;
}

vec3 reconstructViewPos(vec2 uv, float depth01) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth01, 1.0);
    vec4 viewPos = inverse(ubo.proj) * clip;
    return viewPos.xyz / max(abs(viewPos.w), EPSILON);
}

bool traceScreenReflection(vec3 pView, vec3 rView, vec2 invSize, float roughness, out vec3 hitColor) {
    float stride = mix(0.035, 0.11, clamp(roughness * 8.0, 0.0, 1.0));
    float thickness = mix(0.08, 0.18, clamp(roughness * 8.0, 0.0, 1.0));
    vec3 previousP = pView;
    vec2 previousUv = projectViewToUv(previousP);

    for (int i = 1; i <= 36; ++i) {
        vec3 rayP = pView + rView * (stride * float(i));
        vec2 hitUv = projectViewToUv(rayP);
        if (any(lessThan(hitUv, vec2(0.001))) || any(greaterThan(hitUv, vec2(0.999)))) {
            break;
        }

        float sceneZ = texture(sceneDepth, hitUv).r;
        if (sceneZ >= 0.9999) {
            previousP = rayP;
            previousUv = hitUv;
            continue;
        }

        vec3 sceneP = reconstructViewPos(hitUv, sceneZ);
        float dz = rayP.z - sceneP.z;
        if (dz > -thickness && dz < thickness) {
            float fade = smoothstep(0.0, 0.08, min(min(hitUv.x, hitUv.y), min(1.0 - hitUv.x, 1.0 - hitUv.y)));
            hitColor = sampleSceneColorBlur(hitUv, invSize, roughness * roughness * 18.0) * fade;
            return fade > 0.02;
        }

        previousP = rayP;
        previousUv = hitUv;
    }

    hitColor = sampleSceneColorBlur(previousUv, invSize, roughness * roughness * 18.0) * 0.08;
    return false;
}

vec2 computeRefractedUv(vec2 uv, vec3 N, vec3 V, vec3 worldPos, float ior, float opticalDepth) {
    vec3 Iw = normalize(-V);
    mat3 viewBasis = mat3(ubo.view);
    vec3 Iv = normalize(viewBasis * Iw);
    vec3 Nv = normalize(viewBasis * N);
    vec3 Tv = refract(Iv, Nv, 1.0 / max(ior, 1.0));
    if (dot(Tv, Tv) < EPSILON) {
        Tv = Iv;
    }

    float pathLength = clamp(opticalDepth, 0.02, 5.0) * clamp(material.refractionStrength * 16.0, 0.0, 2.5);
    if (pathLength <= EPSILON) {
        return uv;
    }

    vec3 p0 = (ubo.view * vec4(worldPos, 1.0)).xyz;
    vec2 straightUv = projectViewToUv(p0 + Iv * pathLength);
    vec2 bentUv = projectViewToUv(p0 + Tv * pathLength);
    float grazing = 1.0 - clamp(dot(N, V), 0.0, 1.0);
    vec2 offset = (bentUv - straightUv) * mix(0.7, 1.35, grazing);
    return clamp(uv + offset, vec2(0.0), vec2(1.0));
}

void main() {
    if (ubo.mirrorParams.y > 0.5 && dot(vec4(fragWorldPos, 1.0), ubo.mirrorClipPlane) < -0.002) {
        discard;
    }

    vec4 baseColor = material.baseColorFactor * fragColor;
    if (material.hasBaseColorTexture == 1) {
        baseColor *= texture(baseColorTexture, fragTexCoord);
    }

    if (material.alphaMode == 1) {
        if (baseColor.a < material.alphaCutoff) {
            discard;
        }
    }

    vec3 N = getNormal();
    vec3 V = normalize(ubo.cameraPos - fragWorldPos);
    // Mirror the opaque shader: only flip the shading normal for actually
    // back-facing fragments. Flipping based on dot(N, V) causes a
    // discontinuity at the grazing-angle contour that moves with the camera.
    if (!gl_FrontFacing) {
        N = -N;
    }

    ivec2 texSize = textureSize(sceneColor, 0);
    vec2 invSize = 1.0 / max(vec2(texSize), vec2(1.0));
    vec2 uv = gl_FragCoord.xy * invSize;

    vec3 scene = texture(sceneColor, uv).rgb;
    float zGlass = gl_FragCoord.z;
    float viewZGlass = deviceDepthToViewZ(zGlass);
    float zSceneAtUv = texture(sceneDepth, uv).r;
    float viewZSceneAtUv = deviceDepthToViewZ(zSceneAtUv);

    float ior = max(material.ior, 1.0);
    float rough = clamp(material.roughnessFactor, 0.0, 1.0);
    float blurRadiusPx = rough * rough * 12.0;

    float thick = max(material.thickness, 0.0);
    float dzUvForRefraction = max(viewZSceneAtUv - viewZGlass, 0.0);
    float opticalDepth = clamp(max(thick, dzUvForRefraction), 0.02, 5.0);

    vec2 refrUv0 = computeRefractedUv(uv, N, V, fragWorldPos, ior, opticalDepth);
    vec2 offset = refrUv0 - uv;
    float zSceneAtRefr0 = texture(sceneDepth, refrUv0).r;
    float viewZSceneAtRefr0 = deviceDepthToViewZ(zSceneAtRefr0);

    float depthBias = 1e-4;
    float maxOffsetScale = 1.0;
    if (zSceneAtRefr0 < (zGlass - depthBias)) {
        maxOffsetScale = 0.0;
    } else {
        float dzView = max(viewZSceneAtRefr0 - viewZGlass, 0.0);
        maxOffsetScale = clamp(dzView * 0.2, 0.0, 1.0);
    }

    vec2 refrUv = clamp(uv + offset * maxOffsetScale, vec2(0.0), vec2(1.0));
    float zSceneAtRefr = texture(sceneDepth, refrUv).r;
    float viewZSceneAtRefr = deviceDepthToViewZ(zSceneAtRefr);
    vec3 refracted = sampleSceneColorBlur(refrUv, invSize, blurRadiusPx);

    // Reflection: sample the prefiltered environment cubemap at roughness-mapped mip,
    // weighted by the split-sum BRDF LUT. Replaces the old screen-space reflection
    // hack (which was just sceneColor with a tiny 2D offset and had no env awareness).
    vec3 R = reflect(-V, N);
    int prefilteredLevels = textureQueryLevels(prefilteredMap);
    float maxMip = float(max(prefilteredLevels - 1, 0));
    float NoV = clamp(dot(N, V), 0.0, 1.0);
    bool iblEnabled = (ubo.enableIBL > 0.5);

    vec3 F0v = vec3(pow((ior - 1.0) / (ior + 1.0), 2.0));
    // Roughness-aware Fresnel (Schlick + horizon correction).
    vec3 Fv = F0v + (max(vec3(1.0 - rough), F0v) - F0v) * pow(clamp(1.0 - NoV, 0.0, 1.0), 5.0);

    vec3 reflection = vec3(0.0);
    if (iblEnabled) {
        // Clamp HDR peaks in the raw env sample so glass reflections don't
        // show firefly "glyph-like" spots at low roughness. Matches pbr.frag
        // and the prefilter compute's clamp.
        vec3 sharpEnvColor = min(textureLod(environmentMap, R, 0.0).rgb, vec3(10.0));
        vec3 prefilteredColor = textureLod(prefilteredMap, R, rough * maxMip).rgb;
        float prefilterBlend = smoothstep(0.0, 0.18, rough);
        vec3 specularEnv = mix(sharpEnvColor, prefilteredColor, prefilterBlend);
        vec2 brdf2 = texture(brdfLUT, vec2(NoV, rough)).rg;
        reflection = specularEnv * (Fv * brdf2.x + brdf2.y);
    }

    if (material.materialSemantic == 3) {
        vec3 planarMirror = vec3(0.0);
        bool hasPlanarMirror = false;
        if (ubo.mirrorParams.x > 0.5) {
            vec4 mirrorClip = ubo.mirrorViewProj * vec4(fragWorldPos, 1.0);
            vec2 mirrorUv = mirrorClip.xy / max(abs(mirrorClip.w), EPSILON) * 0.5 + 0.5;
            if (all(greaterThanEqual(mirrorUv, vec2(0.0))) && all(lessThanEqual(mirrorUv, vec2(1.0)))) {
                planarMirror = texture(mirrorReflection, mirrorUv).rgb;
                hasPlanarMirror = true;
            }
        }

        vec3 pView = (ubo.view * vec4(fragWorldPos, 1.0)).xyz;
        vec3 Nv = normalize(mat3(ubo.view) * N);
        vec3 incidentView = normalize(pView);
        vec3 rView = normalize(reflect(incidentView, Nv));
        vec3 screenMirror = vec3(0.0);
        bool hasScreenHit = !hasPlanarMirror && traceScreenReflection(pView + Nv * 0.03, rView, invSize, rough, screenMirror);
        vec3 envMirror = iblEnabled ? reflection : vec3(0.0);
        vec3 mirrorTint = clamp(mix(vec3(0.94, 0.975, 1.0), baseColor.rgb, 0.14), vec3(0.0), vec3(1.25));
        vec3 mirrorColor = hasPlanarMirror ? planarMirror : (hasScreenHit ? mix(envMirror, screenMirror, 0.9) : max(envMirror, vec3(0.025)));
        mirrorColor = (mirrorColor - vec3(0.5)) * 1.16 + vec3(0.5);
        mirrorColor = max(mirrorColor, vec3(0.045, 0.052, 0.058));
        mirrorColor *= mirrorTint;

        vec3 glassSpecular = vec3(0.0);
        for (int i = 0; i < lightsUbo.numLights && i < 8; ++i) {
            Light light = lightsUbo.lights[i];
            vec3 L = light.position.xyz - fragWorldPos;
            float dist = length(L);
            L = dist > EPSILON ? L / dist : vec3(0.0, 1.0, 0.0);
            float attenuation = 1.0;
            if (light.range > EPSILON) {
                float d = clamp(dist / light.range, 0.0, 1.0);
                attenuation = (1.0 - d * d) * (1.0 - d * d);
            }
            if (light.type == 1) {
                float cosAngle = dot(normalize(-light.direction.xyz), L);
                float spot = smoothstep(cos(radians(light.outerConeAngle)), cos(radians(light.innerConeAngle)), cosAngle);
                attenuation *= spot;
            }
            vec3 H = normalize(L + V);
            float NoL = clamp(dot(N, L), 0.0, 1.0);
            float NoH = clamp(dot(N, H), 0.0, 1.0);
            float gloss = mix(1024.0, 180.0, rough);
            float highlight = pow(NoH, gloss) * NoL * attenuation * light.intensity;
            glassSpecular += light.color.rgb * highlight;
        }

        float fresnelEdge = pow(clamp(1.0 - NoV, 0.0, 1.0), 2.35);
        vec3 glassLayer = vec3(0.08, 0.16, 0.22) * fresnelEdge + glassSpecular * 0.9;
        mirrorColor += glassLayer;
        mirrorColor = mix(mirrorColor, vec3(dot(mirrorColor, vec3(0.299, 0.587, 0.114))), 0.08);
        mirrorColor = max(mirrorColor, hasPlanarMirror ? planarMirror * 0.9 : mirrorColor);
        outColor = vec4(mirrorColor, 1.0);
        return;
    }

    float attDist = max(material.attenuationDistance, 0.0);
    float dzUv = max(viewZSceneAtUv - viewZGlass, 0.0);
    float dzRefr = max(viewZSceneAtRefr - viewZGlass, 0.0);
    float thicknessFromDepth = clamp(max(dzUv, dzRefr), 0.0, 5.0);
    if (attDist > EPSILON && (thick > 0.0 || thicknessFromDepth > 0.0)) {
        float d = thick + thicknessFromDepth;
        vec3 ac = clamp(material.attenuationColor, vec3(0.0), vec3(1.0));
        vec3 absorption = pow(max(ac, vec3(EPSILON)), vec3(d / attDist));
        refracted *= clamp(absorption, vec3(0.0), vec3(1.0));
    }

    // Physically plausible glass composition:
    //   specular reflection already bakes (Fv * brdf.x + brdf.y) via the split-sum,
    //   transmission is what's left after Fresnel: (1 - Fv) * refracted.
    // This avoids the old bug of applying Fresnel twice.
    vec3 transmitted = (vec3(1.0) - Fv) * refracted;
    vec3 glassColor = reflection + transmitted;
    glassColor *= clamp(baseColor.rgb, vec3(0.0), vec3(4.0));

    float baseAlpha = clamp(baseColor.a, 0.0, 1.0);
    float fresnelAlpha = clamp(max(max(Fv.r, Fv.g), Fv.b) * clamp(material.transmissionFactor, 0.0, 1.0), 0.0, 1.0);
    float coverage = clamp(max(baseAlpha, fresnelAlpha), 0.0, 1.0);

    outColor = vec4(glassColor, coverage);
}
