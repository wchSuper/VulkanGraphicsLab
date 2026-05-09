#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D inputColor;
layout(set = 0, binding = 1) uniform sampler2D inputDepth;

layout(set = 0, binding = 2) uniform SceneShadowUBO {
    mat4 invView;
    mat4 invProj;
    mat4 lightViewProj;
    vec4 cameraPosAndStrength;
    vec4 lightDirAndMaxDistance;
    vec4 shadowParams0;
    uvec4 shadowParams1;
    vec4 shadowMapParams0;
    vec4 shadowMapParams1;
    uvec4 shadowMapParams2;
} ubo;

struct SdfShadowObjectGpu {
    mat4 worldToLocal;
    vec4 gridMin;
    vec4 gridMax;
    vec4 cellSize;
    uvec4 resolutionAndBase;
    vec4 shadowParams;
};

layout(std430, set = 0, binding = 3) readonly buffer SdfShadowObjects {
    SdfShadowObjectGpu objects[];
} sdfObjects;

layout(std430, set = 0, binding = 4) readonly buffer SdfShadowValues {
    float values[];
} sdfValues;

layout(set = 0, binding = 5) uniform sampler2D shadowMap;

struct SceneSdfSample {
    float distance;
    float voxelSize;
    vec4 shadowParams;
    uint insideVolume;
};

const uint SHADOW_MODE_NONE = 0u;
const uint SHADOW_MODE_SDF = 1u;
const uint SHADOW_MODE_PCF = 2u;
const uint SHADOW_MODE_PCSS = 3u;
const int POISSON_SAMPLE_COUNT = 24;
const vec2 kPoissonDisk[POISSON_SAMPLE_COUNT] = vec2[](
    vec2(-0.613392, 0.617481),
    vec2(0.170019, -0.040254),
    vec2(-0.299417, 0.791925),
    vec2(0.645680, 0.493210),
    vec2(-0.651784, 0.717887),
    vec2(0.421003, 0.027070),
    vec2(-0.817194, -0.271096),
    vec2(-0.705374, -0.668203),
    vec2(0.977050, -0.108615),
    vec2(0.063326, 0.142369),
    vec2(0.203528, 0.214331),
    vec2(-0.667531, 0.326090),
    vec2(-0.098422, -0.295755),
    vec2(-0.885922, 0.215369),
    vec2(0.566637, 0.605213),
    vec2(0.039766, -0.396100),
    vec2(0.751946, 0.453352),
    vec2(0.078707, -0.715323),
    vec2(-0.075838, -0.529344),
    vec2(0.724479, -0.580798),
    vec2(0.222999, -0.215125),
    vec2(-0.467574, -0.405438),
    vec2(-0.248268, -0.814753),
    vec2(0.354411, -0.887570)
);

float saturate(float x) {
    return clamp(x, 0.0, 1.0);
}

bool validShadowUv(vec2 uv) {
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}

vec3 worldToShadowCoord(vec3 pWorld) {
    vec4 clip = ubo.lightViewProj * vec4(pWorld, 1.0);
    vec3 ndc = clip.xyz / max(clip.w, 1e-6);
    return vec3(ndc.xy * 0.5 + 0.5, ndc.z);
}

float computeShadowMapBias(vec3 N, vec3 L) {
    float grazing = 1.0 - saturate(dot(N, L));
    float mapResolution = max(ubo.shadowMapParams1.z, 1.0);
    float texelDepthBias = (1.0 + 2.0 * grazing) / mapResolution;
    return max(ubo.shadowMapParams0.x, texelDepthBias);
}

float shadowCompare(vec2 uv, float receiverDepth, float bias) {
    if (!validShadowUv(uv)) {
        return 1.0;
    }
    float closestDepth = texture(shadowMap, uv).r;
    return (receiverDepth - bias) <= closestDepth ? 1.0 : 0.0;
}

float pcfShadowCoord(vec3 shadowCoord, float bias, float radiusTexels, uint sampleCount) {
    if (!validShadowUv(shadowCoord.xy) || shadowCoord.z < 0.0 || shadowCoord.z > 1.0) {
        return 1.0;
    }

    vec2 texelSize = 1.0 / max(vec2(textureSize(shadowMap, 0)), vec2(1.0));
    uint taps = max(sampleCount, 1u);
    float visibility = 0.0;
    for (uint i = 0u; i < uint(POISSON_SAMPLE_COUNT); i++) {
        if (i >= taps) {
            break;
        }
        vec2 offset = kPoissonDisk[int(i)] * radiusTexels * texelSize;
        visibility += shadowCompare(shadowCoord.xy + offset, shadowCoord.z, bias);
    }
    return visibility / float(taps);
}

float pcfShadow(vec3 pWorld, vec3 N, vec3 L) {
    vec3 shadowCoord = worldToShadowCoord(pWorld + N * min(ubo.shadowMapParams0.y, 0.01));
    float bias = computeShadowMapBias(N, L);
    return pcfShadowCoord(shadowCoord, bias, max(ubo.shadowMapParams0.z, 0.5), max(ubo.shadowMapParams2.x, 1u));
}

float findAverageBlockerDepth(vec3 shadowCoord, float bias, float searchRadiusTexels, uint sampleCount, out uint blockerCount) {
    vec2 texelSize = 1.0 / max(vec2(textureSize(shadowMap, 0)), vec2(1.0));
    uint taps = max(sampleCount, 1u);
    float blockerDepthSum = 0.0;
    blockerCount = 0u;
    for (uint i = 0u; i < uint(POISSON_SAMPLE_COUNT); i++) {
        if (i >= taps) {
            break;
        }
        vec2 uv = shadowCoord.xy + kPoissonDisk[int(i)] * searchRadiusTexels * texelSize;
        if (!validShadowUv(uv)) {
            continue;
        }
        float closestDepth = texture(shadowMap, uv).r;
        if (closestDepth < shadowCoord.z - bias) {
            blockerDepthSum += closestDepth;
            blockerCount++;
        }
    }
    return blockerCount > 0u ? blockerDepthSum / float(blockerCount) : 0.0;
}

float pcssShadow(vec3 pWorld, vec3 N, vec3 L) {
    vec3 shadowCoord = worldToShadowCoord(pWorld + N * min(ubo.shadowMapParams0.y, 0.01));
    if (!validShadowUv(shadowCoord.xy) || shadowCoord.z < 0.0 || shadowCoord.z > 1.0) {
        return 1.0;
    }

    float bias = computeShadowMapBias(N, L);
    uint blockerCount = 0u;
    float avgBlockerDepth = findAverageBlockerDepth(
        shadowCoord,
        bias,
        max(ubo.shadowMapParams1.x, 0.5),
        max(ubo.shadowMapParams2.y, 1u),
        blockerCount
    );
    if (blockerCount == 0u) {
        return 1.0;
    }

    float penumbra = max(shadowCoord.z - avgBlockerDepth, 0.0) / max(avgBlockerDepth, 1e-4);
    float filterRadius = clamp(
        max(ubo.shadowMapParams0.z, penumbra * max(ubo.shadowMapParams0.w, 1e-4) * max(ubo.shadowMapParams1.z, 1.0)),
        0.5,
        max(ubo.shadowMapParams1.y, 0.5)
    );
    return pcfShadowCoord(shadowCoord, bias, filterRadius, max(ubo.shadowMapParams2.z, 1u));
}

vec3 reconstructWorldPos(vec2 uv, float depth01) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth01, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    viewPos /= max(viewPos.w, 1e-6);
    vec4 worldPos = ubo.invView * vec4(viewPos.xyz, 1.0);
    return worldPos.xyz / max(worldPos.w, 1e-6);
}

uint flattenIndex(ivec3 p, ivec3 res, uint baseOffset) {
    return baseOffset + uint((p.z * res.y + p.y) * res.x + p.x);
}

float sampleSdfObject(uint objectIndex, vec3 pWorld, out bool insideVolume, out float voxelSize, out vec4 shadowParams) {
    SdfShadowObjectGpu obj = sdfObjects.objects[objectIndex];
    vec3 pLocal = (obj.worldToLocal * vec4(pWorld, 1.0)).xyz;
    vec3 bmin = obj.gridMin.xyz;
    vec3 bmax = obj.gridMax.xyz;
    vec3 cs = max(obj.cellSize.xyz, vec3(1e-6));
    voxelSize = min(cs.x, min(cs.y, cs.z));
    shadowParams = obj.shadowParams;

    vec3 q = max(max(bmin - pLocal, pLocal - bmax), vec3(0.0));
    float outsideDist = length(q);
    if (outsideDist > 0.0) {
        insideVolume = false;
        return outsideDist;
    }

    insideVolume = true;

    ivec3 res = ivec3(max(obj.resolutionAndBase.xyz, uvec3(1u)));
    vec3 g = (pLocal - bmin) / cs - vec3(0.5);
    g = clamp(g, vec3(0.0), vec3(res) - vec3(1.0));

    ivec3 p0 = ivec3(floor(g));
    ivec3 p1 = min(p0 + ivec3(1), res - ivec3(1));
    vec3 f = fract(g);

    uint baseOffset = obj.resolutionAndBase.w;
    float v000 = sdfValues.values[flattenIndex(ivec3(p0.x, p0.y, p0.z), res, baseOffset)];
    float v100 = sdfValues.values[flattenIndex(ivec3(p1.x, p0.y, p0.z), res, baseOffset)];
    float v010 = sdfValues.values[flattenIndex(ivec3(p0.x, p1.y, p0.z), res, baseOffset)];
    float v110 = sdfValues.values[flattenIndex(ivec3(p1.x, p1.y, p0.z), res, baseOffset)];
    float v001 = sdfValues.values[flattenIndex(ivec3(p0.x, p0.y, p1.z), res, baseOffset)];
    float v101 = sdfValues.values[flattenIndex(ivec3(p1.x, p0.y, p1.z), res, baseOffset)];
    float v011 = sdfValues.values[flattenIndex(ivec3(p0.x, p1.y, p1.z), res, baseOffset)];
    float v111 = sdfValues.values[flattenIndex(ivec3(p1.x, p1.y, p1.z), res, baseOffset)];

    float vx00 = mix(v000, v100, f.x);
    float vx10 = mix(v010, v110, f.x);
    float vx01 = mix(v001, v101, f.x);
    float vx11 = mix(v011, v111, f.x);
    float vxy0 = mix(vx00, vx10, f.y);
    float vxy1 = mix(vx01, vx11, f.y);
    return mix(vxy0, vxy1, f.z);
}

SceneSdfSample sampleSceneSdf(vec3 pWorld) {
    uint objectCount = ubo.shadowParams1.x;
    float minOutside = 1e6;
    float minInside = 1e6;
    float outsideVoxelSize = 1e-3;
    float insideVoxelSize = 1e-3;
    vec4 outsideShadowParams = vec4(1.0, ubo.shadowParams0.x, ubo.shadowParams0.y, 0.0);
    vec4 insideShadowParams = outsideShadowParams;
    bool anyInside = false;
    for (uint i = 0u; i < objectCount; i++) {
        if (sdfObjects.objects[i].shadowParams.w <= 0.5) {
            continue;
        }
        bool insideVolume = false;
        float voxelSize = 1e-3;
        vec4 shadowParams = outsideShadowParams;
        float d = sampleSdfObject(i, pWorld, insideVolume, voxelSize, shadowParams);
        if (insideVolume) {
            if (!anyInside || d < minInside) {
                minInside = d;
                insideVoxelSize = voxelSize;
                insideShadowParams = shadowParams;
                anyInside = true;
            }
        } else {
            if (d < minOutside) {
                minOutside = d;
                outsideVoxelSize = voxelSize;
                outsideShadowParams = shadowParams;
            }
        }
    }

    SceneSdfSample sdfSample;
    sdfSample.distance = anyInside ? minInside : minOutside;
    sdfSample.voxelSize = anyInside ? insideVoxelSize : outsideVoxelSize;
    sdfSample.shadowParams = anyInside ? insideShadowParams : outsideShadowParams;
    sdfSample.insideVolume = anyInside ? 1u : 0u;
    return sdfSample;
}

vec3 reconstructSceneNormal(vec2 uv, float centerDepth) {
    vec2 invSize = 1.0 / max(vec2(textureSize(inputDepth, 0)), vec2(1.0));
    vec2 dx = vec2(invSize.x, 0.0);
    vec2 dy = vec2(0.0, invSize.y);

    float dL = texture(inputDepth, clamp(uv - dx, vec2(0.0), vec2(1.0))).r;
    float dR = texture(inputDepth, clamp(uv + dx, vec2(0.0), vec2(1.0))).r;
    float dD = texture(inputDepth, clamp(uv - dy, vec2(0.0), vec2(1.0))).r;
    float dU = texture(inputDepth, clamp(uv + dy, vec2(0.0), vec2(1.0))).r;

    if (dL >= 0.99999) dL = centerDepth;
    if (dR >= 0.99999) dR = centerDepth;
    if (dD >= 0.99999) dD = centerDepth;
    if (dU >= 0.99999) dU = centerDepth;

    vec3 pL = reconstructWorldPos(clamp(uv - dx, vec2(0.0), vec2(1.0)), dL);
    vec3 pR = reconstructWorldPos(clamp(uv + dx, vec2(0.0), vec2(1.0)), dR);
    vec3 pD = reconstructWorldPos(clamp(uv - dy, vec2(0.0), vec2(1.0)), dD);
    vec3 pU = reconstructWorldPos(clamp(uv + dy, vec2(0.0), vec2(1.0)), dU);

    vec3 n = cross(pR - pL, pU - pD);
    float ln = length(n);
    if (ln <= 1e-6) {
        vec3 V = normalize(ubo.cameraPosAndStrength.xyz - reconstructWorldPos(uv, centerDepth));
        return V;
    }
    n /= ln;

    vec3 V = normalize(ubo.cameraPosAndStrength.xyz - reconstructWorldPos(uv, centerDepth));
    if (dot(n, V) < 0.0) {
        n = -n;
    }
    return n;
}

float softShadow(vec3 pWorld, vec3 N, vec3 L) {
    float NdotL = saturate(dot(N, L));
    if (NdotL <= 1e-4) {
        return 1.0;
    }

    uint maxSteps = max(ubo.shadowParams1.y, 1u);
    float maxDistance = max(ubo.lightDirAndMaxDistance.w, 1e-3);
    SceneSdfSample receiverSample = sampleSceneSdf(pWorld);
    float baseBias = max(receiverSample.insideVolume != 0u ? receiverSample.shadowParams.z : ubo.shadowParams0.y, 1e-4);
    float receiverVoxelSize = max(receiverSample.voxelSize, 1e-4);
    float grazing = 1.0 - saturate(dot(N, L));
    float bias = max(baseBias, receiverVoxelSize * (0.1 + 0.5 * grazing));
    float minStep = max(max(bias * 1.5, receiverVoxelSize * 0.25), 0.01);
    float shadow = 1.0;
    float t = minStep;
    vec3 origin = pWorld + N * bias;

    for (uint i = 0u; i < maxSteps && t < maxDistance; i++) {
        vec3 samplePos = origin + L * t;
        SceneSdfSample sdfSample = sampleSceneSdf(samplePos);
        float h = sdfSample.distance;
        float casterStrength = saturate(sdfSample.shadowParams.x);
        float casterSoftness = max(sdfSample.shadowParams.y, 1e-3);
        float casterBias = max(sdfSample.shadowParams.z, 1e-4);
        float hitEpsilon = max(max(0.0015, max(bias, casterBias) * 0.75), max(sdfSample.voxelSize, receiverVoxelSize) * 0.3);
        if (sdfSample.insideVolume != 0u && h < hitEpsilon) {
            return 0.0;
        }
        if (sdfSample.insideVolume != 0u) {
            float attenuatedH = max(h - hitEpsilon * 0.5, 0.0);
            float localShadow = casterSoftness * attenuatedH / max(t, hitEpsilon);
            shadow = min(shadow, mix(1.0, localShadow, casterStrength));
        }
        float localMaxStep = 0.75;
        if (sdfSample.insideVolume != 0u) {
            localMaxStep = max(minStep, max(receiverVoxelSize, sdfSample.voxelSize) * 0.35);
        }
        t += clamp(h, minStep, localMaxStep);
    }

    return saturate(shadow);
}

void main() {
    vec2 uv = fragTexCoord;
    vec4 base = texture(inputColor, uv);
    float depth01 = texture(inputDepth, uv).r;

    uint shadowMode = ubo.shadowParams1.w;
    if (depth01 >= 0.99999 || ubo.shadowParams1.z == 0u || shadowMode == SHADOW_MODE_NONE) {
        outColor = base;
        return;
    }

    if (shadowMode == SHADOW_MODE_SDF && ubo.shadowParams1.x == 0u) {
        outColor = base;
        return;
    }

    vec3 pWorld = reconstructWorldPos(uv, depth01);
    vec3 N = reconstructSceneNormal(uv, depth01);
    vec3 rawL = ubo.lightDirAndMaxDistance.xyz;
    if (dot(rawL, rawL) <= 1e-8) {
        outColor = base;
        return;
    }
    vec3 L = normalize(rawL);
    float NdotL = saturate(dot(N, L));
    float shadow = 1.0;
    if (shadowMode == SHADOW_MODE_SDF) {
        shadow = softShadow(pWorld, N, L);
    } else if (shadowMode == SHADOW_MODE_PCF) {
        shadow = pcfShadow(pWorld, N, L);
    } else if (shadowMode == SHADOW_MODE_PCSS) {
        shadow = pcssShadow(pWorld, N, L);
    }
    float directWeight = smoothstep(0.02, 0.18, NdotL);
    shadow = mix(1.0, shadow, directWeight);
    float preservedAmbient = 0.35 + 0.65 * shadow;
    float shaded = mix(1.0, preservedAmbient, saturate(ubo.cameraPosAndStrength.w));

    outColor = vec4(base.rgb * shaded, base.a);
}
