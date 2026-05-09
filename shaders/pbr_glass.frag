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

layout(set = 0, binding = 2) uniform sampler2D irradianceMap;
layout(set = 0, binding = 3) uniform sampler2D prefilteredMap;
layout(set = 0, binding = 4) uniform sampler2D brdfLUT;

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

float fresnelSchlick(float cosTheta, float F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 sampleSceneColorBlur(vec2 uv, vec2 invSize, float radiusPx) {
    float r = max(radiusPx, 0.0);
    vec2 o = invSize * r;

    vec3 c = texture(sceneColor, uv).rgb * 0.3333333;
    c += texture(sceneColor, clamp(uv + vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(-o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    c += texture(sceneColor, clamp(uv + vec2(0.0, -o.y), vec2(0.0), vec2(1.0))).rgb * 0.1666667;
    return c;
}

void main() {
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
    if (dot(N, V) < 0.0) {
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
    float distort = material.refractionStrength * (ior - 1.0);

    float rough = clamp(material.roughnessFactor, 0.0, 1.0);
    float blurRadiusPx = rough * rough * 12.0;

    vec2 offset = N.xy * distort;
    vec2 refrUv0 = clamp(uv + offset, vec2(0.0), vec2(1.0));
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

    vec3 R = reflect(-V, N);
    vec3 Rv = normalize((ubo.view * vec4(R, 0.0)).xyz);
    vec2 reflUv = clamp(uv + Rv.xy * (0.08 * (1.0 - rough)), vec2(0.0), vec2(1.0));
    vec3 reflection = sampleSceneColorBlur(reflUv, invSize, blurRadiusPx * 0.5);

    float attDist = max(material.attenuationDistance, 0.0);
    float thick = max(material.thickness, 0.0);
    float dzUv = max(viewZSceneAtUv - viewZGlass, 0.0);
    float dzRefr = max(viewZSceneAtRefr - viewZGlass, 0.0);
    float thicknessFromDepth = clamp(max(dzUv, dzRefr), 0.0, 5.0);
    if (attDist > EPSILON && (thick > 0.0 || thicknessFromDepth > 0.0)) {
        float d = thick + thicknessFromDepth;
        vec3 ac = clamp(material.attenuationColor, vec3(0.0), vec3(1.0));
        vec3 absorption = pow(max(ac, vec3(EPSILON)), vec3(d / attDist));
        refracted *= clamp(absorption, vec3(0.0), vec3(1.0));
    }

    float F0 = pow((ior - 1.0) / (ior + 1.0), 2.0);
    float cosTheta = clamp(dot(N, V), 0.0, 1.0);
    float F = fresnelSchlick(cosTheta, F0);

    vec3 glassColor = mix(refracted, reflection, clamp(F, 0.0, 1.0));
    glassColor *= clamp(baseColor.rgb, vec3(0.0), vec3(4.0));

    float transmission = clamp(material.transmissionFactor, 0.0, 1.0);
    float baseAlpha = clamp(baseColor.a, 0.0, 1.0);
    float coverage = clamp(mix(baseAlpha, 1.0, transmission), 0.0, 1.0);

    vec3 finalColor = mix(scene, glassColor, coverage);
    outColor = vec4(finalColor, 1.0);
}
