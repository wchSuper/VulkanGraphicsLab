#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D filteredDepth;
layout(set = 0, binding = 1) uniform sampler2D thicknessTex;
layout(set = 0, binding = 4) uniform sampler2D sceneColor;
layout(set = 0, binding = 5) uniform sampler2D rawDepth;
layout(set = 0, binding = 6) uniform sampler2D rawThickness;
layout(set = 0, binding = 7) uniform sampler2D sceneDepth;
layout(set = 0, binding = 8) uniform samplerCube skybox;
layout(set = 0, binding = 9) uniform sampler2D causticsimage;

layout(set = 0, binding = 2) uniform SSFRUBO {
    mat4 view;
    mat4 proj;
    mat4 invProj;
    mat4 invView;
    float pointScale;
    float particleRadius;
    float thicknessScale;
    uint filterRadius;
    float depthSigma;
    vec2 invScreenSize;
    vec2 pad0;
    vec4 foamParams0;
    vec4 foamParams1;
    vec4 pbfParams0;
    vec4 pbfColorAtten;
    uvec4 ssfrRaymarchU0;
    vec4 ssfrRaymarchF0;
    vec4 pbfCaustics0;
    vec4 pbfCausticsIor;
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

layout(set = 0, binding = 3) uniform LightsUBO {
    Light lights[8];
    int numLights;
    vec3 padding;
} lightsUbo;

layout(set = 0, binding = 10) uniform SceneShadowUBO {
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
} sceneShadowUbo;

struct SdfShadowObjectGpu {
    mat4 worldToLocal;
    vec4 gridMin;
    vec4 gridMax;
    vec4 cellSize;
    uvec4 resolutionAndBase;
    vec4 shadowParams;
};

layout(std430, set = 0, binding = 11) readonly buffer SdfShadowObjects {
    SdfShadowObjectGpu objects[];
} sdfShadowObjects;

layout(std430, set = 0, binding = 12) readonly buffer SdfShadowValues {
    float values[];
} sdfShadowValues;

layout(set = 0, binding = 13) uniform sampler2D shadowMap;

struct SceneSdfShadowSample {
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

const float PI = 3.14159265358979323846;

float saturate(float x) {
    return clamp(x, 0.0, 1.0);
}

ivec2 texelCoordClamped(sampler2D tex, vec2 uv) {
    ivec2 sz = textureSize(tex, 0);
    ivec2 c = ivec2(uv * vec2(sz));
    c = clamp(c, ivec2(0), sz - ivec2(1));
    return c;
}

float fetchR(sampler2D tex, vec2 uv) {
    return texelFetch(tex, texelCoordClamped(tex, uv), 0).r;
}

bool validShadowUv(vec2 uv) {
    return all(greaterThanEqual(uv, vec2(0.0))) && all(lessThanEqual(uv, vec2(1.0)));
}

vec3 worldToShadowCoord(vec3 pWorld) {
    vec4 clip = sceneShadowUbo.lightViewProj * vec4(pWorld, 1.0);
    vec3 ndc = clip.xyz / max(clip.w, 1e-6);
    return vec3(ndc.xy * 0.5 + 0.5, ndc.z);
}

float computeShadowMapBias(vec3 N, vec3 L) {
    float grazing = 1.0 - saturate(dot(N, L));
    float mapResolution = max(sceneShadowUbo.shadowMapParams1.z, 1.0);
    float texelDepthBias = (1.0 + 2.0 * grazing) / mapResolution;
    return max(sceneShadowUbo.shadowMapParams0.x, texelDepthBias);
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
    vec3 shadowCoord = worldToShadowCoord(pWorld + N * min(sceneShadowUbo.shadowMapParams0.y, 0.01));
    float bias = computeShadowMapBias(N, L);
    return pcfShadowCoord(shadowCoord, bias, max(sceneShadowUbo.shadowMapParams0.z, 0.5), max(sceneShadowUbo.shadowMapParams2.x, 1u));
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
    vec3 shadowCoord = worldToShadowCoord(pWorld + N * min(sceneShadowUbo.shadowMapParams0.y, 0.01));
    if (!validShadowUv(shadowCoord.xy) || shadowCoord.z < 0.0 || shadowCoord.z > 1.0) {
        return 1.0;
    }

    float bias = computeShadowMapBias(N, L);
    uint blockerCount = 0u;
    float avgBlockerDepth = findAverageBlockerDepth(
        shadowCoord,
        bias,
        max(sceneShadowUbo.shadowMapParams1.x, 0.5),
        max(sceneShadowUbo.shadowMapParams2.y, 1u),
        blockerCount
    );
    if (blockerCount == 0u) {
        return 1.0;
    }

    float penumbra = max(shadowCoord.z - avgBlockerDepth, 0.0) / max(avgBlockerDepth, 1e-4);
    float filterRadius = clamp(
        max(sceneShadowUbo.shadowMapParams0.z, penumbra * max(sceneShadowUbo.shadowMapParams0.w, 1e-4) * max(sceneShadowUbo.shadowMapParams1.z, 1.0)),
        0.5,
        max(sceneShadowUbo.shadowMapParams1.y, 0.5)
    );
    return pcfShadowCoord(shadowCoord, bias, filterRadius, max(sceneShadowUbo.shadowMapParams2.z, 1u));
}

uint flattenSdfShadowIndex(ivec3 p, ivec3 res, uint baseOffset) {
    return baseOffset + uint((p.z * res.y + p.y) * res.x + p.x);
}

float sampleSdfShadowObject(uint objectIndex, vec3 pWorld, out bool insideVolume, out float voxelSize, out vec4 shadowParams) {
    SdfShadowObjectGpu obj = sdfShadowObjects.objects[objectIndex];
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

    float v000 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p0.x, p0.y, p0.z), res, baseOffset)];
    float v100 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p1.x, p0.y, p0.z), res, baseOffset)];
    float v010 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p0.x, p1.y, p0.z), res, baseOffset)];
    float v110 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p1.x, p1.y, p0.z), res, baseOffset)];
    float v001 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p0.x, p0.y, p1.z), res, baseOffset)];
    float v101 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p1.x, p0.y, p1.z), res, baseOffset)];
    float v011 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p0.x, p1.y, p1.z), res, baseOffset)];
    float v111 = sdfShadowValues.values[flattenSdfShadowIndex(ivec3(p1.x, p1.y, p1.z), res, baseOffset)];

    float vx00 = mix(v000, v100, f.x);
    float vx10 = mix(v010, v110, f.x);
    float vx01 = mix(v001, v101, f.x);
    float vx11 = mix(v011, v111, f.x);
    float vxy0 = mix(vx00, vx10, f.y);
    float vxy1 = mix(vx01, vx11, f.y);
    return mix(vxy0, vxy1, f.z);
}

SceneSdfShadowSample sampleSceneSdfShadow(vec3 pWorld) {
    uint objectCount = sceneShadowUbo.shadowParams1.x;
    float minOutside = 1e6;
    float minInside = 1e6;
    float outsideVoxelSize = 1e-3;
    float insideVoxelSize = 1e-3;
    vec4 outsideShadowParams = vec4(1.0, sceneShadowUbo.shadowParams0.x, sceneShadowUbo.shadowParams0.y, 0.0);
    vec4 insideShadowParams = outsideShadowParams;
    bool anyInside = false;
    for (uint i = 0u; i < objectCount; i++) {
        if (sdfShadowObjects.objects[i].shadowParams.w <= 0.5) {
            continue;
        }
        bool insideVolume = false;
        float voxelSize = 1e-3;
        vec4 shadowParams = outsideShadowParams;
        float d = sampleSdfShadowObject(i, pWorld, insideVolume, voxelSize, shadowParams);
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

    SceneSdfShadowSample sdfSample;
    sdfSample.distance = anyInside ? minInside : minOutside;
    sdfSample.voxelSize = anyInside ? insideVoxelSize : outsideVoxelSize;
    sdfSample.shadowParams = anyInside ? insideShadowParams : outsideShadowParams;
    sdfSample.insideVolume = anyInside ? 1u : 0u;
    return sdfSample;
}

float traceSceneSdfShadow(vec3 pWorld, vec3 nWorld, vec3 lightDirWorld) {
    if (sceneShadowUbo.shadowParams1.z == 0u || sceneShadowUbo.shadowParams1.x == 0u) {
        return 1.0;
    }

    float maxDistance = max(sceneShadowUbo.lightDirAndMaxDistance.w, 1e-3);
    SceneSdfShadowSample receiverSample = sampleSceneSdfShadow(pWorld);
    float baseBias = max(receiverSample.insideVolume != 0u ? receiverSample.shadowParams.z : sceneShadowUbo.shadowParams0.y, 1e-4);
    float receiverVoxelSize = max(receiverSample.voxelSize, 1e-4);
    float grazing = 1.0 - saturate(dot(nWorld, lightDirWorld));
    float bias = max(baseBias, receiverVoxelSize * (0.1 + 0.5 * grazing));
    float minStep = max(max(bias * 1.5, receiverVoxelSize * 0.25), 0.01);
    uint maxSteps = max(sceneShadowUbo.shadowParams1.y, 1u);

    float shadow = 1.0;
    float t = minStep;
    vec3 origin = pWorld + nWorld * bias;

    for (uint i = 0u; i < maxSteps && t < maxDistance; i++) {
        vec3 samplePos = origin + lightDirWorld * t;
        SceneSdfShadowSample sdfSample = sampleSceneSdfShadow(samplePos);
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

float fluidSdfShadow(vec3 posView, vec3 normalView) {
    if (sceneShadowUbo.shadowParams1.z == 0u || sceneShadowUbo.shadowParams1.x == 0u) {
        return 1.0;
    }

    vec3 pWorld = (ubo.invView * vec4(posView, 1.0)).xyz;
    vec3 nWorld = normalize((ubo.invView * vec4(normalView, 0.0)).xyz);
    vec3 lightDirWorld = normalize(sceneShadowUbo.lightDirAndMaxDistance.xyz);
    if (dot(lightDirWorld, lightDirWorld) <= 1e-8) {
        return 1.0;
    }

    return traceSceneSdfShadow(pWorld, nWorld, lightDirWorld);
}

vec3 sampleSkyboxViewDir(vec3 dirView) {
    vec3 dirWorld = normalize((ubo.invView * vec4(dirView, 0.0)).xyz);
    return texture(skybox, dirWorld).rgb;
}

float luminanceApprox(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 limitHighlight(vec3 c, float maxValue) {
    float m = max(c.r, max(c.g, c.b));
    return (m > maxValue) ? c * (maxValue / max(m, 1e-6)) : c;
}

vec3 preferNonBlack(vec3 sampledColor, vec3 fallbackColor) {
    float valid = smoothstep(0.010, 0.050, luminanceApprox(sampledColor));
    return mix(fallbackColor, sampledColor, valid);
}

float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float noise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash12(i + vec2(0.0, 0.0));
    float b = hash12(i + vec2(1.0, 0.0));
    float c = hash12(i + vec2(0.0, 1.0));
    float d = hash12(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

vec3 reconstructViewPos(vec2 uv, float depth01) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth01, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    return viewPos.xyz / max(viewPos.w, 1e-6);
}

vec3 reconstructSceneNormalFromDepth(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    float dL = fetchR(sceneDepth, clamp(uv - dx, vec2(0.0), vec2(1.0)));
    float dR = fetchR(sceneDepth, clamp(uv + dx, vec2(0.0), vec2(1.0)));
    float dD = fetchR(sceneDepth, clamp(uv - dy, vec2(0.0), vec2(1.0)));
    float dU = fetchR(sceneDepth, clamp(uv + dy, vec2(0.0), vec2(1.0)));

    if (dL >= 0.99999) dL = centerDepth;
    if (dR >= 0.99999) dR = centerDepth;
    if (dD >= 0.99999) dD = centerDepth;
    if (dU >= 0.99999) dU = centerDepth;

    vec3 centerPos = reconstructViewPos(uv, centerDepth);
    vec3 pL = reconstructViewPos(clamp(uv - dx, vec2(0.0), vec2(1.0)), dL);
    vec3 pR = reconstructViewPos(clamp(uv + dx, vec2(0.0), vec2(1.0)), dR);
    vec3 pD = reconstructViewPos(clamp(uv - dy, vec2(0.0), vec2(1.0)), dD);
    vec3 pU = reconstructViewPos(clamp(uv + dy, vec2(0.0), vec2(1.0)), dU);

    vec3 n = cross(pR - pL, pU - pD);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -centerPos) < 0.0) {
        n = -n;
    }
    return n;
}

float computeSceneShadowFactorWorld(vec3 pWorld, vec3 nWorld) {
    uint shadowMode = sceneShadowUbo.shadowParams1.w;
    if (sceneShadowUbo.shadowParams1.z == 0u || shadowMode == SHADOW_MODE_NONE) {
        return 1.0;
    }

    vec3 rawL = sceneShadowUbo.lightDirAndMaxDistance.xyz;
    if (dot(rawL, rawL) <= 1e-8) {
        return 1.0;
    }

    vec3 N = normalize(nWorld);
    vec3 L = normalize(rawL);
    float shadow = 1.0;
    if (shadowMode == SHADOW_MODE_SDF) {
        if (sceneShadowUbo.shadowParams1.x == 0u) {
            return 1.0;
        }
        shadow = traceSceneSdfShadow(pWorld, N, L);
    } else if (shadowMode == SHADOW_MODE_PCF) {
        shadow = pcfShadow(pWorld, N, L);
    } else if (shadowMode == SHADOW_MODE_PCSS) {
        shadow = pcssShadow(pWorld, N, L);
    }

    float directWeight = smoothstep(0.02, 0.18, saturate(dot(N, L)));
    shadow = mix(1.0, shadow, directWeight);
    float preservedAmbient = 0.35 + 0.65 * shadow;
    return mix(1.0, preservedAmbient, saturate(sceneShadowUbo.cameraPosAndStrength.w));
}

float computeSceneShadowFactorView(vec3 posView, vec3 normalView) {
    vec3 pWorld = (ubo.invView * vec4(posView, 1.0)).xyz;
    vec3 nWorld = normalize((ubo.invView * vec4(normalView, 0.0)).xyz);
    return computeSceneShadowFactorWorld(pWorld, nWorld);
}

vec3 sampleShadowedSceneColor(vec2 uv) {
    vec3 base = texture(sceneColor, uv).rgb;
    float depth01 = texture(sceneDepth, uv).r;
    if (depth01 >= 0.99999) {
        return base;
    }

    vec3 pView = reconstructViewPos(uv, depth01);
    vec3 nView = reconstructSceneNormalFromDepth(uv, depth01);
    return base * computeSceneShadowFactorView(pView, nView);
}

vec4 sampleStructuredCaustics(vec2 uv) {
    vec2 texel = 1.0 / vec2(textureSize(causticsimage, 0));
    vec2 dx = vec2(texel.x, 0.0);
    vec2 dy = vec2(0.0, texel.y);

    vec4 c0 = texture(causticsimage, uv);
    vec4 cL = texture(causticsimage, clamp(uv - dx, vec2(0.0), vec2(1.0)));
    vec4 cR = texture(causticsimage, clamp(uv + dx, vec2(0.0), vec2(1.0)));
    vec4 cD = texture(causticsimage, clamp(uv - dy, vec2(0.0), vec2(1.0)));
    vec4 cU = texture(causticsimage, clamp(uv + dy, vec2(0.0), vec2(1.0)));
    vec4 cLD = texture(causticsimage, clamp(uv - dx - dy, vec2(0.0), vec2(1.0)));
    vec4 cLU = texture(causticsimage, clamp(uv - dx + dy, vec2(0.0), vec2(1.0)));
    vec4 cRD = texture(causticsimage, clamp(uv + dx - dy, vec2(0.0), vec2(1.0)));
    vec4 cRU = texture(causticsimage, clamp(uv + dx + dy, vec2(0.0), vec2(1.0)));

    vec4 nearAvg = c0 * 0.25 +
        (cL + cR + cD + cU) * 0.125 +
        (cLD + cLU + cRD + cRU) * 0.0625;

    vec4 bL = texture(causticsimage, clamp(uv - dx * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bR = texture(causticsimage, clamp(uv + dx * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bD = texture(causticsimage, clamp(uv - dy * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bU = texture(causticsimage, clamp(uv + dy * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bLD = texture(causticsimage, clamp(uv - dx * 2.0 - dy * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bLU = texture(causticsimage, clamp(uv - dx * 2.0 + dy * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bRD = texture(causticsimage, clamp(uv + dx * 2.0 - dy * 2.0, vec2(0.0), vec2(1.0)));
    vec4 bRU = texture(causticsimage, clamp(uv + dx * 2.0 + dy * 2.0, vec2(0.0), vec2(1.0)));

    vec4 background = (bL + bR + bD + bU + bLD + bLU + bRD + bRU) * 0.125;
    vec3 contrast = max(nearAvg.rgb - background.rgb * 0.96, vec3(0.0));
    vec3 centerPeak = max(c0.rgb - nearAvg.rgb * 0.82, vec3(0.0));
    float energy0 = max(c0.r, max(c0.g, c0.b));
    float contrastEnergy = max(contrast.r, max(contrast.g, contrast.b));
    float peakEnergy = max(centerPeak.r, max(centerPeak.g, centerPeak.b));
    vec3 structured = contrast * 2.8 + centerPeak * 3.4 + c0.rgb * 0.40 + nearAvg.rgb * 0.12;
    float conf = clamp(c0.a * 0.65 + nearAvg.a * 0.35 + max(nearAvg.a - background.a, 0.0) * 1.25, 0.0, 1.0);
    conf *= smoothstep(0.004, 0.030, energy0 + contrastEnergy + peakEnergy);
    return vec4(structured, conf);
}

bool hasExternalProjectedCaustics() {
    return ubo.pbfCaustics0.z > 0.5;
}

bool useProjectedCaustics() {
    // The external caustics texture being bound (`pbfCaustics0.z`) is the real
    // gate here — it's only set when the LightSpaceCausticsRenderer has
    // produced a valid texture for this frame and the matching `lightViewProj`
    // was written into SceneShadowUbo. We additionally verify that
    // `lightViewProj` is non-degenerate: zero-initialised SceneShadowUbo has
    // lightViewProj == 0 which would collapse every receiver to UV (0.5, 0.5)
    // through max(clip.w, 1e-6) inside worldToShadowCoord.
    if (!hasExternalProjectedCaustics()) return false;
    float lvpW = sceneShadowUbo.lightViewProj[3].w;
    return abs(lvpW) > 1e-4;
}

float projectedReceiverValidity(vec3 pWorld) {
    vec3 shadowCoord = worldToShadowCoord(pWorld);
    float uvValid = validShadowUv(shadowCoord.xy) ? 1.0 : 0.0;
    float zValid = step(0.0, shadowCoord.z) * step(shadowCoord.z, 1.0);
    return uvValid * zValid;
}

vec4 sampleProjectedCausticsWorldRawUvOnly(vec3 pWorld) {
    vec3 shadowCoord = worldToShadowCoord(pWorld);
    if (!validShadowUv(shadowCoord.xy)) {
        return vec4(0.0);
    }
    return texture(causticsimage, clamp(shadowCoord.xy, vec2(0.0), vec2(1.0)));
}

vec4 sampleProjectedCausticsWorldRaw(vec3 pWorld) {
    vec3 shadowCoord = worldToShadowCoord(pWorld);
    if (!validShadowUv(shadowCoord.xy) || shadowCoord.z < 0.0 || shadowCoord.z > 1.0) {
        return vec4(0.0);
    }
    return texture(causticsimage, shadowCoord.xy);
}

vec4 sampleProjectedCausticsWorld(vec3 pWorld) {
    // PBF-style caustics: the photons.comp + discard + Gaussian-blur
    // pipeline already produces continuous caustic curves, so we consume
    // the texture directly here (matching PBF's reference shader).  The
    // unsharp-mask version (sampleStructuredCaustics) was designed for
    // procedural/noisy caustics and subtracts ~96% of the local
    // background, which cancels most of a properly-blurred caustics
    // image and leaves only a faint wash on the receiver.
    vec3 shadowCoord = worldToShadowCoord(pWorld);
    if (!validShadowUv(shadowCoord.xy) || shadowCoord.z < 0.0 || shadowCoord.z > 1.0) {
        return vec4(0.0);
    }
    return texture(causticsimage, shadowCoord.xy);
}

vec4 sampleReceiverCausticsRaw(vec2 fallbackUv, vec3 pWorld) {
    if (hasExternalProjectedCaustics()) {
        return useProjectedCaustics() ? sampleProjectedCausticsWorldRaw(pWorld) : vec4(0.0);
    }
    return texture(causticsimage, fallbackUv);
}

vec4 sampleReceiverCaustics(vec2 fallbackUv, vec3 pWorld) {
    // See comment in sampleProjectedCausticsWorld: the PBF-style pipeline
    // already produces continuous caustics, so bypass the unsharp-mask
    // `sampleStructuredCaustics` and sample the texture directly.
    if (hasExternalProjectedCaustics()) {
        return useProjectedCaustics() ? sampleProjectedCausticsWorld(pWorld) : vec4(0.0);
    }
    return texture(causticsimage, fallbackUv);
}

vec3 reconstructNormal(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    vec3 p = reconstructViewPos(uv, centerDepth);

    float dL = fetchR(filteredDepth, uv - dx);
    float dR = fetchR(filteredDepth, uv + dx);
    float dD = fetchR(filteredDepth, uv - dy);
    float dU = fetchR(filteredDepth, uv + dy);

    float rL = fetchR(rawDepth, uv - dx);
    float rR = fetchR(rawDepth, uv + dx);
    float rD = fetchR(rawDepth, uv - dy);
    float rU = fetchR(rawDepth, uv + dy);

    if (rL >= 0.99999 || dL >= 0.99999) dL = centerDepth;
    if (rR >= 0.99999 || dR >= 0.99999) dR = centerDepth;
    if (rD >= 0.99999 || dD >= 0.99999) dD = centerDepth;
    if (rU >= 0.99999 || dU >= 0.99999) dU = centerDepth;

    vec3 pL = reconstructViewPos(uv - dx, dL);
    vec3 pR = reconstructViewPos(uv + dx, dR);
    vec3 pD = reconstructViewPos(uv - dy, dD);
    vec3 pU = reconstructViewPos(uv + dy, dU);

    vec3 n = cross(pR - pL, pU - pD);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -p) < 0.0) {
        n = -n;
    }
    return n;
}

float sampleFilteredDepthWide(vec2 uv, float fallbackDepth) {
    vec2 px = ubo.invScreenSize;
    float sum = 0.0;
    float wsum = 0.0;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 suv = clamp(uv + vec2(float(x), float(y)) * px, vec2(0.0), vec2(1.0));
            float d = fetchR(filteredDepth, suv);
            if (d < 0.99999) {
                float w = (x == 0 && y == 0) ? 4.0 : ((x == 0 || y == 0) ? 2.0 : 1.0);
                sum += d * w;
                wsum += w;
            }
        }
    }
    return (wsum > 0.0) ? (sum / wsum) : fallbackDepth;
}

vec3 reconstructNormalGlassFiltered(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x * 2.0, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y * 2.0);

    vec3 centerPos = reconstructViewPos(uv, centerDepth);
    float dL = sampleFilteredDepthWide(uv - dx, centerDepth);
    float dR = sampleFilteredDepthWide(uv + dx, centerDepth);
    float dD = sampleFilteredDepthWide(uv - dy, centerDepth);
    float dU = sampleFilteredDepthWide(uv + dy, centerDepth);

    vec3 pL = reconstructViewPos(uv - dx, dL);
    vec3 pR = reconstructViewPos(uv + dx, dR);
    vec3 pD = reconstructViewPos(uv - dy, dD);
    vec3 pU = reconstructViewPos(uv + dy, dU);

    vec3 n = cross(pR - pL, pU - pD);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -centerPos) < 0.0) {
        n = -n;
    }
    vec3 upView = normalize((ubo.view * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
    if (dot(upView, -centerPos) < 0.0) upView = -upView;
    float sideKeep = smoothstep(0.18, 0.45, abs(dot(n, upView)));
    return normalize(mix(n, upView, 0.35 * sideKeep));
}

vec3 reconstructNormalStableFiltered(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    // Filtered depth gives the smooth base surface; raw depth (still sphere
    // imposter, just unfiltered laterally) carries sub-particle wavelet
    // detail. Mixing a fraction of the raw sample back into each tap restores
    // that high-frequency variation in the derivative without introducing the
    // particle beading you'd get from using raw alone. kDetail tunes the
    // trade-off between smoothness and crispness — 0.0 = pure filtered (jelly),
    // 1.0 = pure raw (beady).
    const float kDetail = 0.22;

    float fL = fetchR(filteredDepth, uv - dx);
    float fR = fetchR(filteredDepth, uv + dx);
    float fD = fetchR(filteredDepth, uv - dy);
    float fU = fetchR(filteredDepth, uv + dy);

    float rL = fetchR(rawDepth, uv - dx);
    float rR = fetchR(rawDepth, uv + dx);
    float rD = fetchR(rawDepth, uv - dy);
    float rU = fetchR(rawDepth, uv + dy);

    // Track how many neighbors were off-fluid before we patched them. At the
    // silhouette most of the 2r+1 taps in the filter pass miss anyway, so the
    // "filtered" depth there is effectively raw, and neighbor depths are
    // either patched (= flat) or garbage. Use this ratio to blend toward a
    // water-up normal below.
    float silhouetteCount = 0.0;
    if (fL >= 0.99999) { fL = centerDepth; silhouetteCount += 1.0; }
    if (fR >= 0.99999) { fR = centerDepth; silhouetteCount += 1.0; }
    if (fD >= 0.99999) { fD = centerDepth; silhouetteCount += 1.0; }
    if (fU >= 0.99999) { fU = centerDepth; silhouetteCount += 1.0; }
    float silhouetteWeight = smoothstep(1.0, 3.0, silhouetteCount);

    // If the raw tap falls on the far plane (outside the fluid silhouette),
    // fall back to the filtered value so edges don't pick up phantom detail.
    // Also gate on |raw - filtered|: when a raw tap lies on a different
    // particle layer, its depth can differ from the filtered (averaged)
    // depth by far more than any real surface wave — blending that in
    // produces a fake ridge along the layer seam (seen as a dark winding
    // line). seamGate stays at 1.0 when raw and filtered agree, and fades
    // to 0.0 as the gap widens, which preserves fine chop on a single
    // particle layer without injecting cross-layer seams.
    const float seamScale = 0.004;    // NDC depth units above which raw is rejected
    float gL = 1.0 - smoothstep(seamScale * 0.5, seamScale * 1.5, abs(rL - fL));
    float gR = 1.0 - smoothstep(seamScale * 0.5, seamScale * 1.5, abs(rR - fR));
    float gD = 1.0 - smoothstep(seamScale * 0.5, seamScale * 1.5, abs(rD - fD));
    float gU = 1.0 - smoothstep(seamScale * 0.5, seamScale * 1.5, abs(rU - fU));

    float dL = mix(fL, rL, (rL < 0.99999) ? kDetail * gL : 0.0);
    float dR = mix(fR, rR, (rR < 0.99999) ? kDetail * gR : 0.0);
    float dD = mix(fD, rD, (rD < 0.99999) ? kDetail * gD : 0.0);
    float dU = mix(fU, rU, (rU < 0.99999) ? kDetail * gU : 0.0);

    vec3 centerPos = reconstructViewPos(uv, centerDepth);
    vec3 pL = reconstructViewPos(uv - dx, dL);
    vec3 pR = reconstructViewPos(uv + dx, dR);
    vec3 pD = reconstructViewPos(uv - dy, dD);
    vec3 pU = reconstructViewPos(uv + dy, dU);

    vec3 leftDx = centerPos - pL;
    vec3 rightDx = pR - centerPos;
    vec3 topDy = pU - centerPos;
    vec3 bottomDy = centerPos - pD;

    vec3 vx = (abs(leftDx.z) > abs(rightDx.z)) ? rightDx : leftDx;
    vec3 vy = (abs(topDy.z) > abs(bottomDy.z)) ? bottomDy : topDy;

    // Seam detection: a real surface wave presents as a large delta on ONE
    // side (approaching / past the crest) and a small delta on the other.
    // When BOTH sides of the same axis are large, we're straddling a
    // particle-layer discontinuity that the bilateral filter couldn't bridge.
    // Picking min-abs there still leaves the gradient dominated by the jump,
    // which produces a sideways normal that reflects dark scene geometry —
    // that's the dark winding line seen across the fluid. Flatten the z of the
    // selected differential on each offending axis so the normal stays aligned
    // with view-Z (water facing camera) instead of swinging sideways.
    float maxDz = abs(centerPos.z) * 0.012;
    bool seamX = (abs(leftDx.z) > maxDz) && (abs(rightDx.z) > maxDz);
    bool seamY = (abs(topDy.z) > maxDz) && (abs(bottomDy.z) > maxDz);
    if (seamX) vx = vec3(vx.x, vx.y, 0.0);
    if (seamY) vy = vec3(vy.x, vy.y, 0.0);

    vec3 n = cross(vx, vy);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -centerPos) < 0.0) {
        n = -n;
    }

    // Silhouette fallback: when two or more neighbors were missing fluid, the
    // gradient has at most one real differential and the resulting normal is
    // just flipping around that partial axis. Blend toward the view-space
    // water-up normal so edge pixels reflect the sky consistently instead of
    // whatever scene happens to be in the projected direction.
    if (silhouetteWeight > 0.0) {
        vec3 upView = normalize((ubo.view * vec4(0.0, 1.0, 0.0, 0.0)).xyz);
        if (dot(upView, -centerPos) < 0.0) upView = -upView;
        n = normalize(mix(n, upView, silhouetteWeight));
    }
    return n;
}

vec3 reconstructNormalStableRaw(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    float dL = fetchR(rawDepth, uv - dx);
    float dR = fetchR(rawDepth, uv + dx);
    float dD = fetchR(rawDepth, uv - dy);
    float dU = fetchR(rawDepth, uv + dy);

    if (dL >= 0.99999) dL = centerDepth;
    if (dR >= 0.99999) dR = centerDepth;
    if (dD >= 0.99999) dD = centerDepth;
    if (dU >= 0.99999) dU = centerDepth;

    vec3 centerPos = reconstructViewPos(uv, centerDepth);
    vec3 pL = reconstructViewPos(uv - dx, dL);
    vec3 pR = reconstructViewPos(uv + dx, dR);
    vec3 pD = reconstructViewPos(uv - dy, dD);
    vec3 pU = reconstructViewPos(uv + dy, dU);

    vec3 leftDx = centerPos - pL;
    vec3 rightDx = pR - centerPos;
    vec3 topDy = pU - centerPos;
    vec3 bottomDy = centerPos - pD;

    vec3 vx = (abs(leftDx.z) > abs(rightDx.z)) ? rightDx : leftDx;
    vec3 vy = (abs(topDy.z) > abs(bottomDy.z)) ? bottomDy : topDy;

    vec3 n = cross(vx, vy);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -centerPos) < 0.0) {
        n = -n;
    }
    return n;
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0;
}

// World-space wavelet perturbation applied to the reconstructed surface normal.
// SSFR's bilateral-filtered depth only carries per-particle sphere bumps, which
// at typical camera distances are too low-frequency to produce the busy small
// highlights you see on real water (or on the marching-cubes path). We add a
// cheap 2-octave procedural gradient locked to world-space so the pattern
// doesn't shimmer when the camera moves, and we fade it on non-horizontal
// regions so side walls stay smooth instead of picking up fake waves.
vec3 perturbSurfaceMicroWave(vec3 Nview, vec3 Pview, float strength) {
    if (strength <= 1e-4) return Nview;

    vec3 Nw = normalize(mat3(ubo.invView) * Nview);
    vec3 Pw = (ubo.invView * vec4(Pview, 1.0)).xyz;

    // Frequency is in radians per meter; ~12 gives a wavelength of ~0.52 m,
    // then the second octave doubles the frequency for finer chop.
    vec2 p1 = Pw.xz * 12.0;
    vec2 p2 = Pw.xz * 27.7 + vec2(17.3, 11.7);

    vec2 grad = vec2(0.0);
    grad += vec2(sin(p1.x) * cos(p1.y), cos(p1.x) * sin(p1.y));
    grad += 0.55 * vec2(sin(p2.x) * cos(p2.y), cos(p2.x) * sin(p2.y));

    // Fade by horizontal-ness: a vertical side wall has Nw.y ~ 0 and should
    // not gain a horizontal wavelet field pasted on top of it. Use smoothstep
    // with a wide transition band so small Nw.y wobbles near seams don't
    // produce a visible "perturbed vs unperturbed" boundary across the top
    // surface.
    float upness = saturate(Nw.y);
    float fade = smoothstep(0.15, 0.70, upness) * strength;

    vec3 NwP = normalize(vec3(Nw.x - grad.x * fade,
                              Nw.y,
                              Nw.z - grad.y * fade));
    return normalize(mat3(ubo.view) * NwP);
}

float DistributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = saturate(dot(N, H));
    float NdotH2 = NdotH * NdotH;

    float denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
    float NdotV = saturate(dot(N, V));
    float NdotL = saturate(dot(N, L));
    float ggx2 = GeometrySchlickGGX(NdotV, roughness);
    float ggx1 = GeometrySchlickGGX(NdotL, roughness);
    return ggx1 * ggx2;
}

bool projectToUvDepth(vec3 viewPos, out vec2 uv, out float depth01) {
    vec4 clip = ubo.proj * vec4(viewPos, 1.0);
    if (abs(clip.w) < 1e-6) return false;
    vec3 ndc = clip.xyz / clip.w;
    uv = ndc.xy * 0.5 + 0.5;
    depth01 = ndc.z;
    if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0) return false;
    if (depth01 < 0.0 || depth01 > 1.0) return false;
    return true;
}

bool ssfrRaymarchHit(vec3 P, vec3 dir, out vec2 uvHit) {
    uint steps = max(ubo.ssfrRaymarchU0.y, 1u);
    uint refineSteps = ubo.ssfrRaymarchU0.z;
    float maxDist = max(ubo.ssfrRaymarchF0.x, 0.0);
    float depthBias = max(ubo.ssfrRaymarchF0.y, 0.0);
    float startOffset = max(ubo.ssfrRaymarchF0.z, 0.0);

    if (steps == 0u || maxDist <= startOffset) return false;
    if (dir.z <= 1e-6) return false;

    float t0 = startOffset;
    float dt = (maxDist - t0) / float(steps);

    float prevT = t0;
    vec2 prevUv;
    float prevRayDepth = 0.0;
    {
        vec3 prevPos = P + dir * prevT;
        if (!projectToUvDepth(prevPos, prevUv, prevRayDepth)) return false;
    }

    for (uint i = 0u; i < steps; ++i) {
        float t = t0 + dt * float(i + 1u);
        vec3 pos = P + dir * t;
        vec2 uv;
        float rayDepth;
        if (!projectToUvDepth(pos, uv, rayDepth)) break;

        float sceneD = texture(sceneDepth, uv).r;
        if (sceneD < 0.99999) {
            if (rayDepth >= sceneD - depthBias) {
                float a = prevT;
                float b = t;
                vec2 uvBest = uv;
                for (uint r = 0u; r < refineSteps; ++r) {
                    float m = 0.5 * (a + b);
                    vec3 pm = P + dir * m;
                    vec2 uvm;
                    float dm;
                    if (!projectToUvDepth(pm, uvm, dm)) {
                        b = m;
                        continue;
                    }
                    float sd = texture(sceneDepth, uvm).r;
                    if (sd >= 0.99999) {
                        a = m;
                        uvBest = uvm;
                        continue;
                    }
                    if (dm >= sd - depthBias) {
                        b = m;
                        uvBest = uvm;
                    } else {
                        a = m;
                    }
                }
                uvHit = uvBest;
                return true;
            }
        }

        prevT = t;
        prevUv = uv;
        prevRayDepth = rayDepth;
    }

    return false;
}

float computePhotonCaustic(vec2 uvReceiver, vec3 fluidPosView, vec3 fluidPosWorld, vec3 normalWorld, float eta) {
    int lightCount = clamp(lightsUbo.numLights, 0, 8);
    Light light;
    if (lightCount > 0) {
        light = lightsUbo.lights[0];
    }

    vec3 Iw;
    float lightI = 1.0;
    if (lightCount > 0) {
        if (light.type == 0) {
            Iw = normalize(light.direction.xyz);
        } else {
            Iw = normalize(fluidPosWorld - light.position.xyz);
        }
        lightI = clamp(light.intensity, 0.0, 25.0);
    } else {
        Iw = normalize(vec3(0.25, -1.0, 0.20));
        lightI = 6.0;
    }

    vec3 Nw = normalWorld;
    if (dot(Nw, Iw) > 0.0) {
        Nw = -Nw;
    }

    vec3 Rw = refract(Iw, Nw, eta);
    if (dot(Rw, Rw) <= 1e-8) return 0.0;

    vec3 Rv = normalize((ubo.view * vec4(Rw, 0.0)).xyz);

    vec2 uvHit;
    if (!ssfrRaymarchHit(fluidPosView, Rv, uvHit)) {
        vec2 uvFar;
        float depthFar;
        float maxDistFallback = max(ubo.ssfrRaymarchF0.x, 5.0);
        vec3 pFar = fluidPosView + Rv * maxDistFallback;
        if (!projectToUvDepth(pFar, uvFar, depthFar)) return 0.0;
        uvHit = uvFar;
    }

    vec2 screenSize = vec2(textureSize(sceneColor, 0));
    float dist = length((uvHit - uvReceiver) * screenSize);

    float radius = max(ubo.pbfCaustics0.y, 1e-4);
    float denom = max(2.0 * radius * radius, 1e-6);
    return exp(-dist * dist / denom) * lightI * 0.020;
}

vec3 computeCausticsPBF(vec2 uvReceiver, vec2 uvFluidCenter, float depth01, float thickness, vec3 normalViewSpace, vec3 normalWorldSpace) {
    if (depth01 >= 0.99999) return vec3(0.0);
    float causticsIntensity = max(ubo.pbfCaustics0.x, 0.0);
    if (causticsIntensity <= 1e-6) return vec3(0.0);

    vec3 posViewSpace = reconstructViewPos(uvFluidCenter, depth01);
    vec3 posWorldSpace = (ubo.invView * vec4(posViewSpace, 1.0)).xyz;

    vec3 totalCaustics = vec3(0.0);
    int sampleCount = 0;

    const int SAMPLE_RADIUS = 1;
    vec2 texelSize = ubo.invScreenSize;

    vec3 iorRgb = max(ubo.pbfCausticsIor.xyz, vec3(1.0));
    vec3 etaRgb = vec3(1.0) / iorRgb;

    for (int dy = -SAMPLE_RADIUS; dy <= SAMPLE_RADIUS; dy++) {
        for (int dx = -SAMPLE_RADIUS; dx <= SAMPLE_RADIUS; dx++) {
            vec2 sampleUV = uvFluidCenter + vec2(float(dx), float(dy)) * texelSize * 6.0;
            if (sampleUV.x < 0.0 || sampleUV.x > 1.0 || sampleUV.y < 0.0 || sampleUV.y > 1.0) continue;

            float sampleDepth = fetchR(rawDepth, sampleUV);
            if (sampleDepth >= 0.99999) continue;

            vec3 samplePosView = reconstructViewPos(sampleUV, sampleDepth);
            vec3 samplePosWorld = (ubo.invView * vec4(samplePosView, 1.0)).xyz;
            vec3 sampleNormalView = reconstructNormalStableRaw(sampleUV, sampleDepth);
            vec3 sampleNormalWorld = normalize(mat3(ubo.invView) * sampleNormalView);

            float cR = computePhotonCaustic(uvReceiver, samplePosView, samplePosWorld, sampleNormalWorld, etaRgb.r);
            float cG = computePhotonCaustic(uvReceiver, samplePosView, samplePosWorld, sampleNormalWorld, etaRgb.g);
            float cB = computePhotonCaustic(uvReceiver, samplePosView, samplePosWorld, sampleNormalWorld, etaRgb.b);

            totalCaustics += vec3(cR, cG, cB);
            sampleCount++;
        }
    }

    if (sampleCount <= 0) return vec3(0.0);

    totalCaustics = totalCaustics / float(sampleCount) * causticsIntensity;
    return clamp(totalCaustics, vec3(0.0), vec3(1.0));
}

void main() {
    vec2 uv = clamp(fragTexCoord, vec2(0.0), vec2(1.0));

    float d = fetchR(filteredDepth, uv);
    float t = fetchR(thicknessTex, uv);

    float dRaw = fetchR(rawDepth, uv);
    float tRaw = fetchR(rawThickness, uv);

    vec3 sceneBase = sampleShadowedSceneColor(uv);
    vec2 invScene = 1.0 / vec2(textureSize(sceneColor, 0));
    float shadingMode = ubo.pbfParams0.x;
    bool pbfEnabled = (shadingMode > 0.5 && shadingMode < 1.5);
    bool glassEnabled = (shadingMode > 1.5);
    bool causticsEnabled = (ubo.pbfCaustics0.w > 0.5);
    float sceneD0 = texture(sceneDepth, uv).r;

    vec3 sceneBaseWithCaustics = sceneBase;
    if (causticsEnabled && ubo.pbfCaustics0.x > 1e-6 && sceneD0 < 0.99999) {
        vec3 scenePosView = reconstructViewPos(uv, sceneD0);
        vec3 scenePosWorld = (ubo.invView * vec4(scenePosView, 1.0)).xyz;
        vec4 cScene = sampleReceiverCaustics(uv, scenePosWorld);
        // PBF calibration: uPhotonEnergy = 0.002 and discardTooFewPhotons(9)
        // => alpha threshold = 9 * 0.002 = 0.018.  Below that alpha the
        // pixel holds 1..8 photons and PBF zeroes it entirely; above,
        // photons accumulate with Gaussian blur into continuous caustic
        // curves.  Our approximation: smoothstep(0.018, 0.055) which
        // fades in between 9 and ~27 photons, giving the sparse regions
        // a hard black rather than a faint blue wash.
        vec3 cRgbScene = max(cScene.rgb, vec3(0.0));
        float photonDensityGate = smoothstep(0.018, 0.055, max(cScene.a, 0.0));
        if (photonDensityGate > 1e-4 && max(cRgbScene.r, max(cRgbScene.g, cRgbScene.b)) > 1e-6) {
            vec3 sceneNormalView = reconstructSceneNormalFromDepth(uv, sceneD0);
            float receiverShadowScene = computeSceneShadowFactorView(scenePosView, sceneNormalView);
            sceneBaseWithCaustics = sceneBase + sceneBase * cRgbScene * (receiverShadowScene * photonDensityGate);
        }
    }

    uint debugView = ubo.ssfrRaymarchU0.w;
    bool debugEnabled = (debugView != 0u);

    float dPresence = pbfEnabled ? ((d < 0.99999) ? d : dRaw) : d;
    if (!debugEnabled && dPresence >= 0.99999) {
        outColor = vec4(sceneBaseWithCaustics, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    bool occluded = (sceneD0 < 0.99999 && sceneD0 < dPresence - 1e-5);
    if (!debugEnabled && occluded) {
        outColor = vec4(sceneBaseWithCaustics, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    float tCenter = pbfEnabled ? ((t > 1e-6) ? t : tRaw) : t;
    float tMax = tCenter;
    float tSum = 0.0;
    float tCount = 0.0;
    float dMin = 1.0;
    float dCount = 0.0;
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            vec2 uvs = clamp(uv + dx * float(ox) + dy * float(oy), vec2(0.0), vec2(1.0));
            float ttFiltered = fetchR(thicknessTex, uvs);
            float ttRaw = fetchR(rawThickness, uvs);
            float tt = pbfEnabled ? ((ttFiltered > 1e-6) ? ttFiltered : ttRaw) : ttFiltered;
            tMax = max(tMax, tt);
            tSum += tt;
            if (tt > 1e-6) {
                tCount += 1.0;
            }

            float ddFiltered = fetchR(filteredDepth, uvs);
            float ddRaw = fetchR(rawDepth, uvs);
            float dd = pbfEnabled ? ((ddFiltered < 0.99999) ? ddFiltered : ddRaw) : ddFiltered;
            if (dd < 0.99999) {
                dMin = min(dMin, dd);
                dCount += 1.0;
            }
        }
    }

    float tAvg = tSum / 9.0;
    float coveragePre = tCount / 9.0;
    float tFilteredCenter = t;
    float tNeighborSupport = max(tAvg, max(tFilteredCenter, 0.35 * tMax + 0.65 * tAvg));
    float thinEdgeWeight = 1.0 - smoothstep(0.18, 0.55, coveragePre);
    float pbfThicknessSupport = max(tCenter, mix(tCenter, tNeighborSupport, thinEdgeWeight));
    pbfThicknessSupport = max(pbfThicknessSupport, tFilteredCenter * mix(0.20, 0.55, thinEdgeWeight));
    float tAlpha = glassEnabled ? tCenter : (pbfEnabled ? pbfThicknessSupport : ((coveragePre < 0.34) ? min(tCenter, tAvg) : tCenter));
    float tAbsorb = pbfEnabled ? max(tAlpha, mix(tCenter, tNeighborSupport, 0.35 * thinEdgeWeight)) : (tAlpha * coveragePre);
    float dUse = (d < 0.99999) ? d : dMin;
    if (!glassEnabled && !pbfEnabled) {
        dUse = max(dUse, dRaw);
    }

    if (!debugEnabled && tAlpha <= 1e-4) {
        outColor = vec4(sceneBaseWithCaustics, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    float alphaRaw = 1.0 - exp(-tAlpha * (pbfEnabled ? 0.045 : 0.095));
    float alpha0 = smoothstep(0.012, 0.16, alphaRaw);
    alpha0 = clamp(alpha0, 0.0, 0.98);

    float thicknessGateSource = pbfEnabled ? tAlpha : tRaw;
    float thicknessFactorRaw = clamp(1.0 - exp(-thicknessGateSource * 0.060), 0.0, 1.0);
    float thicknessFactorAlpha = clamp(1.0 - exp(-tAlpha * 0.060), 0.0, 1.0);
    float thickGateRaw = smoothstep(0.05, 0.24, thicknessFactorRaw);
    float silhouetteGateRaw = smoothstep(0.08, 0.22, max(thicknessFactorRaw, thicknessFactorAlpha));

    float depthCoverage = dCount / 9.0;
    float depthEdgeSuppress = smoothstep(pbfEnabled ? 0.48 : 0.32, pbfEnabled ? 0.92 : 0.86, depthCoverage);
    float alphaBase = alpha0;
    alphaBase *= depthEdgeSuppress;

    float coverage = tCount / 9.0;
    float edgeSuppress = smoothstep(pbfEnabled ? 0.42 : 0.26, pbfEnabled ? 0.88 : 0.80, coverage);
    alphaBase *= edgeSuppress;

    float centerRel = tCenter / max(tMax, 1e-6);
    float centerSuppress = smoothstep(0.08, 0.45, centerRel);
    if (pbfEnabled) {
        centerSuppress = mix(0.82, 1.0, smoothstep(0.04, 0.32, centerRel));
    }
    if (glassEnabled) {
        centerSuppress = 1.0;
    }
    alphaBase *= centerSuppress;

    float neighborhood = tAvg / max(tMax, 1e-6);
    float spraySuppress = smoothstep(0.12, 0.45, neighborhood);
    if (pbfEnabled) {
        spraySuppress = mix(0.84, 1.0, smoothstep(0.08, 0.32, neighborhood));
    }
    if (glassEnabled) {
        spraySuppress = 1.0;
    }
    alphaBase *= spraySuppress;
    if (pbfEnabled) {
        alphaBase *= silhouetteGateRaw;
    }

    float alphaBlend = alpha0;
    if (!glassEnabled) {
        float thicknessFactorBlend = clamp(1.0 - exp(-(pbfEnabled ? tAlpha : tAlpha) * 0.070), 0.0, 1.0);
        float thinGateBlend = smoothstep(pbfEnabled ? 0.008 : 0.02, pbfEnabled ? 0.06 : 0.10, thicknessFactorBlend);
        float rawPresence = pbfEnabled ? step(1e-6, tAlpha) : max(step(1e-6, tRaw), step(1e-6, tAlpha));
        alphaBlend *= mix(0.40, 1.0, edgeSuppress * depthEdgeSuppress) * mix(0.55, 1.0, thinGateBlend) * rawPresence;
        if (pbfEnabled) {
            alphaBlend = max(alphaBlend, (0.05 + 0.18 * thickGateRaw) * alpha0 * rawPresence);
        }
    }
    if (pbfEnabled) {
        alphaBlend *= mix(0.65, 1.0, silhouetteGateRaw);
    }
    float edgeMask = edgeSuppress * centerSuppress * depthEdgeSuppress;
    edgeMask = mix(edgeMask, sqrt(clamp(edgeMask, 0.0, 1.0)), pbfEnabled ? 0.55 : 0.70);
    float alpha = alphaBase * edgeMask;

    if (!glassEnabled && !pbfEnabled) {
        alpha *= alpha;
    }

    if (glassEnabled) {
        alpha = clamp(alpha * 1.65, 0.0, 0.995);
    }
    if (!debugEnabled && alphaBlend <= 1e-6) {
        outColor = vec4(sceneBaseWithCaustics, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    float shadeDepth = pbfEnabled ? ((d < 0.99999) ? d : dRaw) : dUse;

    vec3 P = reconstructViewPos(uv, shadeDepth);
    vec3 V = normalize(-P);
    vec3 N;
    if (glassEnabled) {
        N = reconstructNormalGlassFiltered(uv, dUse);
    } else if (pbfEnabled) {
        N = reconstructNormalStableFiltered(uv, dUse);
    } else {
        N = reconstructNormal(uv, dUse);
    }

    // Micro-wavelet perturbation: only add it for PBF / Glass paths because
    // Classic mode is meant to stay close to the raw filtered normal. Strength
    // is modest — just enough to break the mirror-smooth look without
    // competing with real surface structure.
    if (pbfEnabled) {
        N = perturbSurfaceMicroWave(N, P, 0.012);
    }
    float normalFootprint = clamp(length(fwidth(N)) * 2.0, 0.0, 0.32);
    float reflectionCoherence = glassEnabled
        ? (1.0 - smoothstep(0.025, 0.14, normalFootprint))
        : (1.0 - smoothstep(0.05, 0.24, normalFootprint));

    float sceneShadowTint = computeSceneShadowFactorView(P, N);

    float thicknessFactor = clamp(1.0 - exp(-(pbfEnabled ? tAlpha : tAlpha) * 0.060), 0.0, 1.0);
    float thickGate = smoothstep(0.08, 0.30, thicknessFactor);
    float offsetGate = thickGate * thickGate;

    float offsetGateRaw = thickGateRaw * thickGateRaw;
    float offsetGateUse = glassEnabled ? offsetGate : min(offsetGate, offsetGateRaw);

    if (debugEnabled && debugView != 13u && debugView != 14u) {
        float v = 0.0;
        if (debugView == 1u) {
            v = alphaBlend;
        } else if (debugView == 2u) {
            v = edgeMask;
        } else if (debugView == 3u) {
            v = thicknessFactor;
        } else if (debugView == 4u) {
            v = thickGate;
        } else if (debugView == 5u) {
            v = coverage;
        } else if (debugView == 6u) {
            v = depthEdgeSuppress;
        } else if (debugView == 7u) {
            v = occluded ? 1.0 : 0.0;
        } else if (debugView == 8u || debugView == 9u || debugView == 10u) {
            vec3 dirReflect0 = normalize(reflect(-V, N));
            float thickGateG = smoothstep(0.10, 0.35, thicknessFactor);
            float baseMaskG = thickGateG * edgeMask;
            float mask = glassEnabled ? baseMaskG : edgeMask;
            float reflectPxDbg = 2.0;
            vec2 uvReflectDbg = clamp(uv + dirReflect0.xy * reflectPxDbg * invScene * mask, vec2(0.001), vec2(0.999));
            if (debugView == 8u) {
                vec3 reflectDbg = sampleShadowedSceneColor(uvReflectDbg);
                v = length(reflectDbg - sceneBase);
            } else if (debugView == 9u) {
                float pxOff = length((uvReflectDbg - uv) / max(invScene, vec2(1e-6)));
                v = pxOff / 16.0;
            } else if (debugView == 10u) {
                float sceneDReflect = texture(sceneDepth, uvReflectDbg).r;
                v = smoothstep(0.0, 0.002, sceneDReflect - (dUse - 1e-4));
            }
        } else if (debugView == 11u) {
            v = saturate((dPresence - sceneD0) * 500.0);
        } else if (debugView == 12u) {
            v = texture(causticsimage, uv).r;
        }
        v = clamp(v, 0.0, 1.0);
        float vis;
        if (debugView == 12u) {
            vis = clamp(v * 4.0, 0.0, 1.0);
            outColor = vec4(vec3(vis), 1.0);
        } else {
            vis = clamp(1.0 - exp(-v * 8.0), 0.0, 1.0);
            outColor = vec4(mix(sceneBase, vec3(1.0, 0.0, 0.0), vis), 1.0);
        }
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    if (!glassEnabled) {
        if (silhouetteGateRaw > 0.0) {
            edgeMask *= thickGate;
            if (!debugEnabled && alphaBlend <= 1e-6) {
                outColor = vec4(sceneBaseWithCaustics, 1.0);
                gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
                return;
            }
        }
    }
    float pbfAlphaBlend = pbfEnabled ? clamp(alphaBlend, 0.0, 1.0) : alphaBlend;
    float pbfAlphaShade = pbfEnabled ? clamp(alpha, 0.0, 1.0) : alpha;
    vec3 thinGlassColor = vec3(0.88, 0.96, 1.00);
    vec3 mediumGlassColor = vec3(0.55, 0.78, 0.98);
    vec3 thickGlassColor = vec3(0.12, 0.35, 0.85);
    vec3 glassColor = mix(thinGlassColor, mediumGlassColor, clamp(thicknessFactor / 0.30, 0.0, 1.0));
    glassColor = mix(glassColor, thickGlassColor, clamp((thicknessFactor - 0.30) / 0.70, 0.0, 1.0));

    if (glassEnabled) {
        float alphaGBlend = clamp(alphaBlend, 0.0, 1.0);
        float alphaGShade = clamp(alpha, 0.0, 1.0);
        float NdV = saturate(dot(N, V));
        float thickGateG = smoothstep(0.10, 0.35, thicknessFactor);
        float baseMaskG = thickGateG * edgeMask;
        float fade = clamp(alphaGBlend * 2.2, 0.0, 1.0) * baseMaskG;
        float viewGateG = smoothstep(0.10, 0.35, NdV);

        float refractionIor = max(ubo.pbfParams0.y, 1.0);
        float eta = 1.0 / refractionIor;
        vec3 T = refract(-V, N, eta);

        float refractStrength = ubo.pbfParams0.z * (0.08 + 0.25 * thicknessFactor) * (0.18 + 0.25 * (1.0 - NdV));
        refractStrength = clamp(refractStrength, -0.045, 0.045);
        vec2 uvOffG = T.xy * refractStrength;
        uvOffG *= mix(0.55, 1.0, baseMaskG);
        vec2 pxOffG = uvOffG / max(invScene, vec2(1e-6));
        float pxLenG = length(pxOffG);
        if (pxLenG > 0.85) {
            uvOffG *= 0.85 / max(pxLenG, 1e-6);
        }
        vec2 uvRefractG = clamp(uv + uvOffG, vec2(0.001), vec2(0.999));

        float sceneDRefract = texture(sceneDepth, uvRefractG).r;
        float validRefract = (sceneDRefract < 0.99999) ? 1.0 : 0.0;
        float allow = validRefract * smoothstep(0.0, 0.003, sceneDRefract - (dUse - 1e-4));
        uvRefractG = mix(uv, uvRefractG, allow);

        if ((ubo.ssfrRaymarchU0.x & 1u) != 0u && abs(ubo.pbfParams0.z) > 1e-5) {
            vec2 uvHit;
            vec3 dir = normalize(T);
            if (ssfrRaymarchHit(P, dir, uvHit)) {
                float sceneDHit = texture(sceneDepth, uvHit).r;
                float validHit = (sceneDHit < 0.99999) ? 1.0 : 0.0;
                float allowHit = validHit * smoothstep(0.0, 0.003, sceneDHit - (dUse - 1e-4));
                uvRefractG = mix(uvRefractG, uvHit, allowHit);
            }
        }

        vec3 sceneCol = sampleShadowedSceneColor(uvRefractG);

        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        float attenScale = max(ubo.pbfColorAtten.w, 0.0);
        vec3 transmittance = exp(-(vec3(1.0) - fluidColor) * tAlpha * attenScale * 0.65);
        float attenW = smoothstep(0.10, 0.45, thicknessFactor) * baseMaskG;
        vec3 refractColorG = sceneCol * mix(vec3(1.0), transmittance, attenW);

        vec3 dirReflect0 = normalize(reflect(-V, N));
        vec3 reflectSky = preferNonBlack(sampleSkyboxViewDir(dirReflect0), sceneBase);
        reflectSky = limitHighlight(reflectSky, 1.20);
        reflectSky = mix(sceneBase, reflectSky, 0.22 * reflectionCoherence);
        float reflectPxG = 0.42;
        vec2 uvReflectG = clamp(uv + dirReflect0.xy * reflectPxG * invScene * baseMaskG, vec2(0.001), vec2(0.999));
        float ssrHitW = 0.0;
        if ((ubo.ssfrRaymarchU0.x & 2u) != 0u) {
            vec2 uvHit;
            vec3 dir = dirReflect0;
            if (ssfrRaymarchHit(P, dir, uvHit)) {
                uvReflectG = uvHit;
                ssrHitW = 1.0;
            }
        }
        vec3 reflectSsr = sampleShadowedSceneColor(uvReflectG);
        float sceneDReflect = texture(sceneDepth, uvReflectG).r;
        float validReflect = (sceneDReflect < 0.99999) ? 1.0 : 0.0;
        float allowReflect = validReflect * smoothstep(0.0, 0.003, sceneDReflect - (dUse - 1e-4));
        reflectSsr = mix(sceneBase, reflectSsr, allowReflect);
        float ssrMix = ((ubo.ssfrRaymarchU0.x & 2u) != 0u) ? (ssrHitW * 0.45) : 0.04;
        vec3 reflectColG = limitHighlight(mix(reflectSky, reflectSsr, ssrMix), 0.92);

        vec3 F0 = vec3(0.04);
        vec3 Fv = fresnelSchlick(NdV, F0);
        float reflectWeight = clamp(ubo.pbfParams0.w, 0.0, 1.0);
        float shadeMaskG = alphaGShade * thickGateG * edgeMask * viewGateG;
        vec3 reflectW = clamp(Fv * (0.60 + 0.10 * thicknessFactor) * reflectWeight * 0.38 * shadeMaskG * reflectionCoherence, vec3(0.0), vec3(1.0));

        // Roughness 0.02 (near mirror) produced a single slick reflection over
        // the whole surface — reads as jelly. 0.08 spreads the GGX lobe enough
        // that the per-wave normal variation breaks highlights into many small
        // sparkles, which matches how real water looks at rest.
        float roughnessG = clamp(0.32 + normalFootprint, 0.32, 0.65);
        vec3 LoG = vec3(0.0);
        int lightCount = clamp(lightsUbo.numLights, 0, 8);
        for (int i = 0; i < lightCount; i++) {
            Light light = lightsUbo.lights[i];

            vec3 L;
            float attenuation = 1.0;

            if (light.type == 0) {
                vec3 dirWorld = normalize(-light.direction.xyz);
                L = normalize((ubo.view * vec4(dirWorld, 0.0)).xyz);
            } else {
                vec3 lightPosView = (ubo.view * vec4(light.position.xyz, 1.0)).xyz;
                vec3 lightVec = lightPosView - P;
                float dist = length(lightVec);
                L = lightVec / max(dist, 1e-6);
                attenuation = 1.0 / max(dist * dist, 1e-6);

                if (light.range > 0.0) {
                    attenuation *= max(1.0 - pow(dist / light.range, 4.0), 0.0);
                }

                if (light.type == 2) {
                    vec3 spotDirView = normalize((ubo.view * vec4(-light.direction.xyz, 0.0)).xyz);
                    float theta = dot(L, spotDirView);
                    float epsilon = light.innerConeAngle - light.outerConeAngle;
                    float spotIntensity = clamp((theta - light.outerConeAngle) / max(epsilon, 1e-6), 0.0, 1.0);
                    attenuation *= spotIntensity;
                }
            }

            float NdotL = saturate(dot(N, L));
            if (NdotL <= 1e-6) {
                continue;
            }

            vec3 H = normalize(V + L);
            vec3 radiance = light.color.rgb * light.intensity * attenuation;
            if (light.type == 0) {
                radiance *= sceneShadowTint;
            }

            float NDF = DistributionGGX(N, H, roughnessG);
            float G = GeometrySmith(N, V, L, roughnessG);
            vec3 F = fresnelSchlick(saturate(dot(H, V)), F0);

            vec3 numerator = NDF * G * F;
            float denom = max(4.0 * NdV * NdotL, 1e-6);
            vec3 specular = min((numerator / denom), vec3(0.08));

            LoG += specular * radiance * NdotL * 0.12;
        }

        vec3 transW = clamp(vec3(1.0) - 0.65 * Fv, vec3(0.0), vec3(1.0));
        refractColorG *= transW;
        vec3 base = mix(refractColorG, reflectColG, reflectW);
        vec3 baseBlend = mix(sceneBase, base, fade);
        vec3 highlight = min(LoG * shadeMaskG, vec3(0.055));
        vec3 color = baseBlend + highlight * fade;
        color = mix(color, color * sceneShadowTint, 0.35 * fade);

        gl_FragDepth = clamp(dUse, 0.0, 0.99999);
        outColor = vec4(color, 1.0);
        return;
    }

    vec2 uvRefract;
    bool refractFromSky = false;
    vec3 refractSky = vec3(0.0);
    if (pbfEnabled) {
        float refractionIor = max(ubo.pbfParams0.y, 1.0);
        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        float eta = 1.0 / refractionIor;
        vec3 R = refract(-V, N, eta);

        float refractStrength = (R.y * ubo.pbfParams0.z) * pbfAlphaShade;
        refractStrength *= mix(0.45, 1.0, thickGateRaw);
        refractStrength = clamp(refractStrength, -0.075, 0.075);
        vec2 uvOff = N.xy * refractStrength * edgeMask * offsetGateUse * mix(0.35, 1.0, thickGateRaw * silhouetteGateRaw);
        vec2 pxOff = uvOff / max(invScene, vec2(1e-6));
        float pxLen = length(pxOff);
        if (pxLen > 2.0) {
            uvOff *= 2.0 / max(pxLen, 1e-6);
        }
        uvRefract = clamp(uv + uvOff, vec2(0.001), vec2(0.999));

        float sceneDRefract = texture(sceneDepth, uvRefract).r;
        float validRefract = (sceneDRefract < 0.99999) ? 1.0 : 0.0;
        float allow = validRefract * smoothstep(0.0, 0.003, sceneDRefract - (dUse - 1e-4));
        uvRefract = mix(uv, uvRefract, allow * mix(0.50, 1.0, thickGateRaw));

        if ((ubo.ssfrRaymarchU0.x & 1u) != 0u && abs(ubo.pbfParams0.z) > 1e-5) {
            vec2 uvHit;
            vec3 dir = normalize(R);
            if (ssfrRaymarchHit(P, dir, uvHit)) {
                float sceneDHit = texture(sceneDepth, uvHit).r;
                float validHit = (sceneDHit < 0.99999) ? 1.0 : 0.0;
                float allowHit = validHit * smoothstep(0.0, 0.003, sceneDHit - (dUse - 1e-4));
                uvRefract = mix(uvRefract, uvHit, allowHit * mix(0.50, 1.0, thickGateRaw));
            } else {
                refractFromSky = true;
                refractSky = preferNonBlack(sampleSkyboxViewDir(dir), sceneBase);
                refractSky = mix(sceneBase, refractSky, clamp(thicknessFactorRaw * edgeMask, 0.0, 1.0));
                uvRefract = uv;
            }
        }

    } else {
        vec3 dir0 = normalize(refract(-V, N, 1.0 / 1.333));
        float refractPx = 1.6 * (1.0 + thicknessFactorRaw * 0.25) * edgeMask * offsetGateUse;
        uvRefract = clamp(uv + dir0.xy * refractPx * invScene, vec2(0.001), vec2(0.999));

        if ((ubo.ssfrRaymarchU0.x & 1u) != 0u) {
            vec2 uvHit;
            vec3 dir = dir0;
            if (ssfrRaymarchHit(P, dir, uvHit)) {
                float sceneDHit = texture(sceneDepth, uvHit).r;
                float validHit = (sceneDHit < 0.99999) ? 1.0 : 0.0;
                float allowHit = validHit * smoothstep(0.0, 0.002, sceneDHit - (dUse - 1e-4));
                uvRefract = mix(uvRefract, uvHit, allowHit);
            } else {
                refractFromSky = true;
                refractSky = preferNonBlack(sampleSkyboxViewDir(dir), sceneBase);
                refractSky = mix(sceneBase, refractSky, clamp(thicknessFactorRaw * edgeMask, 0.0, 1.0));
                uvRefract = uv;
            }
        }
    }

    if (!pbfEnabled && !refractFromSky) {
        float sceneDRefract = texture(sceneDepth, uvRefract).r;
        float validRefract = (sceneDRefract < 0.99999) ? 1.0 : 0.0;
        float allow = validRefract * smoothstep(0.0, 0.002, sceneDRefract - (dUse - 1e-4));
        uvRefract = mix(uv, uvRefract, allow);
    }

    float receiverWDbg = 0.0;
    float causticsEDbg = 0.0;
    vec3 causticsAdd = vec3(0.0);
    bool rawCausticsDebug = (debugView == 13u || debugView == 14u);

    vec3 sceneCol = refractFromSky ? refractSky : sampleShadowedSceneColor(uvRefract);
    if (causticsEnabled && ubo.pbfCaustics0.x > 1e-6 && !refractFromSky) {
        float refractSceneDepth = texture(sceneDepth, uvRefract).r;
        vec4 c = vec4(0.0);
        if (refractSceneDepth < 0.99999) {
            vec3 receiverPosView = reconstructViewPos(uvRefract, refractSceneDepth);
            vec3 receiverPosWorld = (ubo.invView * vec4(receiverPosView, 1.0)).xyz;
            if (rawCausticsDebug && hasExternalProjectedCaustics()) {
                receiverWDbg = projectedReceiverValidity(receiverPosWorld);
                c = (debugView == 14u)
                    ? sampleProjectedCausticsWorldRawUvOnly(receiverPosWorld)
                    : sampleProjectedCausticsWorldRaw(receiverPosWorld);
            } else {
            // Always use raw sampling so the fluid-body shading sees the
            // full PBF-blurred caustics, not an unsharp-masked remnant.
            c = sampleReceiverCausticsRaw(uvRefract, receiverPosWorld);
            }
        } else if (!hasExternalProjectedCaustics()) {
            c = texture(causticsimage, uvRefract);
        }
        causticsEDbg = max(c.r, max(c.g, c.b));
        float receiverMask = 1.0 - exp(-max(c.a, 0.0) * 1.5);
        if (!(rawCausticsDebug && hasExternalProjectedCaustics())) {
            receiverWDbg = rawCausticsDebug ? max(c.a, 0.0) : receiverMask;
        }

        // PBF calibration (fluid-refracted path): same 9-photon threshold
        // as the scene-only path -- alpha < 9*uPhotonEnergy = 0.018 means
        // this pixel has fewer than 9 photons and should be considered
        // empty caustics, not faint caustics.
        vec3 cRgb = max(c.rgb, vec3(0.0));
        float photonDensityGateFluid = smoothstep(0.018, 0.055, max(c.a, 0.0));
        float receiverShadow = 1.0;
        if (refractSceneDepth < 0.99999) {
            vec3 receiverPosView = reconstructViewPos(uvRefract, refractSceneDepth);
            vec3 receiverNormalView = reconstructSceneNormalFromDepth(uvRefract, refractSceneDepth);
            receiverShadow = computeSceneShadowFactorView(receiverPosView, receiverNormalView);
        }
        causticsAdd = clamp(cRgb * (receiverShadow * photonDensityGateFluid), vec3(0.0), vec3(8.0));
        sceneCol += sceneCol * causticsAdd;
        causticsAdd = vec3(0.0);
    }

    if (debugView == 13u) {
        float vis = clamp(receiverWDbg, 0.0, 1.0);
        outColor = vec4(0.0, vis, 0.0, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }
    if (debugView == 14u) {
        float e = clamp(causticsEDbg, 0.0, 1.0);
        float vis = clamp(e * 25.0, 0.0, 1.0);
        outColor = vec4(vis, vis, 0.0, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    vec3 refractColor;
    if (pbfEnabled) {
        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        float attenScale = max(ubo.pbfColorAtten.w, 0.0);
        float k = attenScale * 20.0;
        vec3 attenuationFactor = exp(-(vec3(1.0) - fluidColor) * (tAbsorb * k));
        refractColor = sceneCol * attenuationFactor;

        // PBF composite formula: refractColor += refractColor * caustics * T
        // Multiplicative: caustics brighten the refracted scene colour (which
        // is already tinted by absorption).  This matches the PBF reference
        // project's `color + scene * caustics.rgb` behaviour.
        vec3 causticsTransmittance = max(attenuationFactor, vec3(0.15));
        refractColor += refractColor * causticsAdd * causticsTransmittance;
    } else {
        vec3 absorptionCoeff = vec3(4.0, 1.5, 0.6);
        vec3 transmittance = exp(-absorptionCoeff * tAbsorb * 0.010);
        refractColor = sceneCol * transmittance;
        // Same PBF-style multiplicative brightening for the glass/default path
        refractColor += refractColor * causticsAdd * max(transmittance, vec3(0.25));
    }
    if (!pbfEnabled) {
        refractColor = mix(refractColor, refractColor * glassColor, 0.28 * thicknessFactor);
    }

    if (pbfEnabled) {
        vec3 dirReflectV = normalize(reflect(-V, N));
        vec3 reflectCol = limitHighlight(sampleSkyboxViewDir(dirReflectV), 1.15);
        vec3 color = refractColor + reflectCol * (0.14 * thickGate * edgeMask * alpha * smoothstep(0.10, 0.35, saturate(dot(N, V))) * reflectionCoherence);
        gl_FragDepth = clamp(shadeDepth, 0.0, 0.99999);
        outColor = vec4(color, 1.0);
        return;
    }

    float roughness = clamp(0.18 + normalFootprint, 0.18, 0.50);
    vec3 F0 = vec3(0.04);

    float shadeSuppress = edgeSuppress * centerSuppress;
    shadeSuppress *= depthEdgeSuppress;
    float NdV = saturate(dot(N, V));
    float viewGate = smoothstep(0.10, 0.35, NdV);
    float thinSuppress = thickGate * shadeSuppress * viewGate;

    vec3 Lo = vec3(0.0);
    int lightCount = clamp(lightsUbo.numLights, 0, 8);
    for (int i = 0; i < lightCount; i++) {
        Light light = lightsUbo.lights[i];

        vec3 L;
        float attenuation = 1.0;

        if (light.type == 0) {
            vec3 dirWorld = normalize(-light.direction.xyz);
            L = normalize((ubo.view * vec4(dirWorld, 0.0)).xyz);
        } else {
            vec3 lightPosView = (ubo.view * vec4(light.position.xyz, 1.0)).xyz;
            vec3 lightVec = lightPosView - P;
            float dist = length(lightVec);
            L = lightVec / max(dist, 1e-6);
            attenuation = 1.0 / max(dist * dist, 1e-6);

            if (light.range > 0.0) {
                attenuation *= max(1.0 - pow(dist / light.range, 4.0), 0.0);
            }

            if (light.type == 2) {
                vec3 spotDirView = normalize((ubo.view * vec4(-light.direction.xyz, 0.0)).xyz);
                float theta = dot(L, spotDirView);
                float epsilon = light.innerConeAngle - light.outerConeAngle;
                float spotIntensity = clamp((theta - light.outerConeAngle) / max(epsilon, 1e-6), 0.0, 1.0);
                attenuation *= spotIntensity;
            }
        }

        float NdotL = saturate(dot(N, L));
        if (NdotL <= 1e-6) {
            continue;
        }

        vec3 H = normalize(V + L);
        vec3 radiance = light.color.rgb * light.intensity * attenuation;
        if (light.type == 0) {
            radiance *= sceneShadowTint;
        }

        float NDF = DistributionGGX(N, H, roughness);
        float G = GeometrySmith(N, V, L, roughness);
        vec3 F = fresnelSchlick(saturate(dot(H, V)), F0);

        vec3 numerator = NDF * G * F;
        float denom = max(4.0 * saturate(dot(N, V)) * NdotL, 1e-6);
        vec3 specular = min((numerator / denom), vec3(0.18)) * thinSuppress;

        vec3 kS = F;
        vec3 kD = vec3(1.0) - kS;

        vec3 diffuse = (kD * glassColor) / PI * (0.08 * thicknessFactor) * shadeSuppress;

        Lo += (diffuse + specular * 0.25) * radiance * NdotL;
    }

    vec3 ambient = glassColor * 0.01;
    vec3 Fv = fresnelSchlick(saturate(dot(N, V)), F0);
    vec3 dirReflect0 = normalize(reflect(-V, N));
    float reflectPx = 1.25;
    vec2 uvReflect = clamp(uv + dirReflect0.xy * reflectPx * invScene * (edgeMask * offsetGateUse), vec2(0.001), vec2(0.999));
    bool reflectFromSky = false;
    vec3 reflectSky = vec3(0.0);
    if ((ubo.ssfrRaymarchU0.x & 2u) != 0u) {
        vec2 uvHit;
        vec3 dir = dirReflect0;
        if (ssfrRaymarchHit(P, dir, uvHit)) {
            uvReflect = uvHit;
        } else {
            reflectFromSky = true;
            reflectSky = preferNonBlack(sampleSkyboxViewDir(dir), sceneBase);
            reflectSky = limitHighlight(reflectSky, 1.15);
            reflectSky = mix(sceneBase, reflectSky, clamp(thicknessFactorRaw * edgeMask * reflectionCoherence, 0.0, 0.45));
            uvReflect = uv;
        }
    }
    vec3 reflectCol = reflectFromSky ? reflectSky : sampleShadowedSceneColor(uvReflect);
    reflectCol = limitHighlight(reflectCol, 1.20);
    reflectCol = mix(reflectCol, reflectCol * glassColor, 0.06);

    vec3 reflectW = clamp(Fv * 0.70, vec3(0.0), vec3(1.0));
    float reflectThickness = smoothstep(0.08, 0.35, thicknessFactor);
    reflectW *= reflectThickness;
    reflectW *= edgeMask;
    reflectW *= (alpha * viewGate * reflectionCoherence);

    float reflectWeightParam = pbfEnabled ? clamp(ubo.pbfParams0.w, 0.0, 1.0) : 1.0;

    vec3 refractW = pbfEnabled
        ? clamp(vec3(1.0) - Fv * reflectWeightParam, vec3(0.0), vec3(1.0))
        : clamp(vec3(1.0) - 0.55 * Fv, vec3(0.0), vec3(1.0));
    vec3 refractColorE = refractColor * refractW;
    vec3 base;
    if (pbfEnabled) {
        base = mix(refractColorE, reflectCol, reflectW * reflectWeightParam);
    } else {
        base = mix(refractColorE, reflectCol, reflectW);
    }

    vec3 envSpec = vec3(0.10, 0.12, 0.14);
    vec3 color = base + ambient + Lo * reflectWeightParam + envSpec * (Fv * (reflectThickness * edgeMask * alpha * thickGate * viewGate) * reflectWeightParam);

    color = mix(sceneBaseWithCaustics, color, alphaBlend);
    color = mix(color, color * sceneShadowTint, 0.35 * alphaBlend);

    gl_FragDepth = clamp(dUse, 0.0, 0.99999);
    outColor = vec4(color, 1.0);
}
