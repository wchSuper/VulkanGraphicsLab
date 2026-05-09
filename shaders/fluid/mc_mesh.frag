#version 450

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec4 vColor;
layout(location = 2) in vec3 vWorldPos;

layout(binding = 0) uniform MeshUBO {
    mat4 viewProj;
    vec4 color;
    vec4 cameraPos;
    mat4 view;
    mat4 proj;
    vec4 screenParams;
    vec4 projectionParams;
    uvec4 raymarchU;
    vec4 raymarchF;
} ubo;

layout(binding = 1) uniform sampler2D sceneColor;
layout(binding = 2) uniform sampler2D sceneDepth;
layout(binding = 3) uniform samplerCube environmentMap;

layout(location = 0) out vec4 outColor;

const float PI = 3.14159265358979323846;

float sat(float x) {
    return clamp(x, 0.0, 1.0);
}

float deviceDepthToViewZ(float z) {
    float a = ubo.projectionParams.x;
    float b = ubo.projectionParams.y;
    return b / (z - a);
}

vec3 sampleSceneColorBlur(vec2 uv, vec2 invSize, float radiusPx) {
    vec2 uvClamped = clamp(uv, vec2(0.0), vec2(1.0));
    vec2 o = invSize * max(radiusPx, 0.0);

    vec3 c = texture(sceneColor, uvClamped).rgb * 0.36;
    c += texture(sceneColor, clamp(uvClamped + vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(uvClamped - vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(uvClamped + vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(uvClamped - vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.16;
    return c;
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float distributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float nh2 = NdotH * NdotH;
    float denom = nh2 * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float geometrySmith(float NdotV, float NdotL, float roughness) {
    return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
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
    uint steps = max(ubo.raymarchU.y, 1u);
    uint refineSteps = ubo.raymarchU.z;
    float maxDist = max(ubo.raymarchF.x, 0.0);
    float depthBias = max(ubo.raymarchF.y, 0.0);
    float startOffset = max(ubo.raymarchF.z, 0.0);

    if (maxDist <= startOffset) return false;
    if (dir.z <= 1e-6) return false;

    float t0 = startOffset;
    float dt = (maxDist - t0) / float(steps);
    float prevT = t0;

    vec2 prevUv;
    float prevDepth;
    if (!projectToUvDepth(P + dir * prevT, prevUv, prevDepth)) {
        return false;
    }

    for (uint i = 0u; i < steps; ++i) {
        float t = t0 + dt * float(i + 1u);
        vec3 pos = P + dir * t;
        vec2 uv;
        float rayDepth;
        if (!projectToUvDepth(pos, uv, rayDepth)) break;

        float sceneD = texture(sceneDepth, uv).r;
        if (sceneD < 0.99999 && rayDepth >= sceneD - depthBias) {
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
                if (sd < 0.99999 && dm >= sd - depthBias) {
                    b = m;
                    uvBest = uvm;
                } else {
                    a = m;
                }
            }
            uvHit = uvBest;
            return true;
        }

        prevT = t;
        prevUv = uv;
        prevDepth = rayDepth;
    }

    uvHit = prevUv;
    return false;
}

vec3 skyColor(vec3 dir) {
    vec3 d = normalize(dir);
    float up = sat(d.y * 0.5 + 0.5);
    vec3 nadir = vec3(0.015, 0.025, 0.045);
    vec3 horizon = vec3(0.30, 0.42, 0.60);
    vec3 zenith = vec3(0.58, 0.76, 0.98);
    vec3 sky = mix(mix(nadir, horizon, sqrt(up)), zenith, up * up);

    vec3 sunDir = normalize(vec3(0.35, 0.88, 0.18));
    float sunGlow = pow(sat(dot(d, sunDir)), 96.0);
    float sunHalo = pow(sat(dot(d, sunDir)), 12.0);
    sky += vec3(1.0, 0.82, 0.62) * (1.2 * sunGlow + 0.18 * sunHalo);
    return sky;
}

vec3 sampleEnvironment(vec3 dir) {
    vec3 env = texture(environmentMap, normalize(dir)).rgb;
    float envEnergy = max(env.r, max(env.g, env.b));
    vec3 sky = skyColor(dir);
    vec3 envBlueBiased = max(env, sky * vec3(0.78, 0.92, 1.10));
    return mix(sky * vec3(1.00, 1.03, 1.08), envBlueBiased, smoothstep(0.01, 0.16, envEnergy));
}

void main() {
    vec2 invSize = ubo.screenParams.xy;
    vec2 uv = gl_FragCoord.xy * invSize;
    vec2 uvClamped = clamp(uv, vec2(0.001), vec2(0.999));
    vec3 sceneBase = texture(sceneColor, uvClamped).rgb;
    float sceneDepthAtUv = texture(sceneDepth, uvClamped).r;
    float viewZFluid = deviceDepthToViewZ(gl_FragCoord.z);
    float viewZSceneAtUv = deviceDepthToViewZ(sceneDepthAtUv);

    vec3 base = clamp(vColor.rgb, vec3(0.0), vec3(1.0));
    // Blue-dominant palette (matches SoftRT).  B >> G > R keeps a faint cyan cast
    // without going teal/mercury.
    vec3 waterTint = mix(vec3(0.08, 0.30, 0.80), base, 0.008);
    vec3 shallowTint = mix(vec3(0.30, 0.55, 0.95), waterTint, 0.22);
    vec3 deepTint = mix(waterTint, vec3(0.02, 0.10, 0.35), 0.54);

    vec3 upW = vec3(0.0, 1.0, 0.0);
    vec3 geomNw = normalize(vNormal);
    vec3 Vw = normalize(ubo.cameraPos.xyz - vWorldPos);
    if (dot(geomNw, Vw) < 0.0) {
        geomNw = -geomNw;
    }
    vec3 dpdx = dFdx(vWorldPos);
    vec3 dpdy = dFdy(vWorldPos);
    vec3 derivNw = cross(dpdx, dpdy);
    if (length(derivNw) > 1e-6) {
        derivNw = normalize(derivNw);
    } else {
        derivNw = geomNw;
    }
    if (dot(derivNw, Vw) < 0.0) {
        derivNw = -derivNw;
    }
    float topFacingGeom = sat(dot(geomNw, upW));
    float derivTopFacing = sat(dot(derivNw, upW));
    float calmSurface = topFacingGeom * smoothstep(0.28, 0.92, sat(dot(geomNw, Vw)));
    float normalNoise = sat(length(geomNw - derivNw) * (0.70 + 0.55 * topFacingGeom));
    vec3 reconstructedNw = normalize(mix(geomNw, derivNw, 0.38 * topFacingGeom + 0.24 * calmSurface));
    vec3 stabilizedNw = normalize(mix(reconstructedNw, upW, (0.08 + 0.24 * calmSurface) * (0.72 + 0.28 * derivTopFacing)));
    vec3 Nw = normalize(mix(reconstructedNw, stabilizedNw, 0.30 * topFacingGeom + 0.18 * calmSurface));
    if (dot(Nw, Vw) < 0.0) {
        Nw = -Nw;
    }

    vec3 P = (ubo.view * vec4(vWorldPos, 1.0)).xyz;
    vec3 N = normalize(mat3(ubo.view) * Nw);
    vec3 V = normalize(-P);
    vec3 Lw = normalize(vec3(0.35, 0.88, 0.18));
    vec3 L = normalize((ubo.view * vec4(Lw, 0.0)).xyz);
    vec3 H = normalize(V + L);

    float NdotV = sat(dot(N, V));
    float NdotL = sat(dot(N, L));
    float NdotH = sat(dot(N, H));
    float edgeThickness = pow(1.0 - NdotV, 1.4);
    float topFacing = sat(dot(Nw, upW));
    float topSurfaceWeight = topFacing * smoothstep(0.42, 0.96, NdotV);

    float ior = 1.333;
    vec3 F0 = vec3(0.02037318784);
    vec3 F = fresnelSchlick(NdotV, F0);

    vec3 reflectDirV = normalize(reflect(-V, N));
    vec3 reflectDirW = normalize(reflect(-Vw, Nw));
    vec3 refractDirV = refract(-V, N, 1.0 / ior);
    if (length(refractDirV) <= 1e-6) {
        refractDirV = reflectDirV;
    } else {
        refractDirV = normalize(refractDirV);
    }
    vec3 refractDirW = refract(-Vw, Nw, 1.0 / ior);
    if (length(refractDirW) <= 1e-6) {
        refractDirW = reflectDirW;
    } else {
        refractDirW = normalize(refractDirW);
    }

    float roughness = mix(0.010, 0.028, edgeThickness);
    float topRoughness = mix(roughness * 0.54, roughness * 0.90 + 0.014 * normalNoise, normalNoise);
    roughness = mix(roughness, topRoughness, topSurfaceWeight);
    float refractBlurPx = mix(0.015, 0.38, edgeThickness);
    float reflectBlurPx = mix(0.015, 0.18, edgeThickness);

    vec2 refrUv = uvClamped;
    float refractScale = (ior - 1.0) * (0.010 + 0.015 * edgeThickness);
    vec2 refrUvFallback = clamp(uvClamped + refractDirV.xy * refractScale, vec2(0.001), vec2(0.999));
    float sceneDepthAtRefr = texture(sceneDepth, refrUvFallback).r;
    float allowRefract = smoothstep(0.0, 0.002, sceneDepthAtRefr - (gl_FragCoord.z - 1e-4));
    refrUv = mix(uvClamped, refrUvFallback, allowRefract);
    if ((ubo.raymarchU.x & 1u) != 0u) {
        vec2 uvHit;
        if (ssfrRaymarchHit(P, refractDirV, uvHit)) {
            refrUv = clamp(uvHit, vec2(0.001), vec2(0.999));
        }
    }

    vec3 sceneRefracted = vec3(
        sampleSceneColorBlur(refrUv, invSize, refractBlurPx).r,
        sampleSceneColorBlur(refrUv, invSize, refractBlurPx + 0.03).g,
        sampleSceneColorBlur(refrUv, invSize, refractBlurPx + 0.06).b);
    float sceneDepthAtRefrHit = texture(sceneDepth, refrUv).r;
    float viewZSceneAtRefr = deviceDepthToViewZ(sceneDepthAtRefrHit);

    vec2 reflectUv = clamp(uvClamped + reflectDirV.xy * (0.004 + 0.008 * edgeThickness), vec2(0.001), vec2(0.999));
    float reflectHitW = 0.0;
    if ((ubo.raymarchU.x & 2u) != 0u) {
        vec2 uvHit;
        if (ssfrRaymarchHit(P, reflectDirV, uvHit)) {
            reflectUv = clamp(uvHit, vec2(0.001), vec2(0.999));
            reflectHitW = 1.0;
        }
    }
    vec3 reflectScene = sampleSceneColorBlur(reflectUv, invSize, reflectBlurPx);
    float sceneDepthReflect = texture(sceneDepth, reflectUv).r;
    float allowReflect = smoothstep(0.0, 0.002, sceneDepthReflect - (gl_FragCoord.z - 1e-4));
    reflectScene = mix(sceneBase, reflectScene, allowReflect);
    vec3 reflectEnv = sampleEnvironment(reflectDirW);
    float grazing = pow(1.0 - NdotV, 1.35);
    // Scene SSR blended in only when it actually hit something; no top-surface boost.
    float sceneReflectWeight = mix(0.15, 0.55, reflectHitW);
    sceneReflectWeight *= mix(1.0, 0.55, topSurfaceWeight);
    // Tint both sources with water color so reflected sky/clouds pick up a blue cast
    // rather than reading as a silver mirror. This is the key anti-mercury move.
    vec3 waterReflectTint = vec3(0.60, 0.82, 1.08);
    vec3 reflectEnvTinted = reflectEnv * waterReflectTint;
    vec3 reflectSceneTinted = reflectScene * mix(vec3(1.0), waterReflectTint, 0.55);
    vec3 reflectColor = mix(reflectEnvTinted, reflectSceneTinted, sceneReflectWeight);

    float depthGapUv = (sceneDepthAtUv < 0.99999) ? max(viewZSceneAtUv - viewZFluid, 0.0) : 0.0;
    float depthGapRefr = (sceneDepthAtRefrHit < 0.99999) ? max(viewZSceneAtRefr - viewZFluid, 0.0) : 0.0;
    float depthGapRaw = max(depthGapUv, depthGapRefr);
    float depthGapCompressed = min(pow(depthGapRaw, 0.55), 2.0);
    float thinSheetWeight = 1.0 - smoothstep(0.05, 0.42, depthGapRaw + 0.10 * edgeThickness);
    thinSheetWeight *= mix(1.0, 0.82, topSurfaceWeight);
    float backgroundThicknessWeight = mix(0.14, 0.52, NdotV);
    float opticalDepth = 0.008 + depthGapCompressed * 0.070 * backgroundThicknessWeight + edgeThickness * 0.030;
    // Keep a small floor so even thin fluid still has a visible blue tint and
    // never reads as chrome, but lower than before so the fluid feels glassy:
    // scene/sky should be clearly visible through thin parts.
    opticalDepth = max(opticalDepth * mix(1.0, 0.65, thinSheetWeight), 0.22);
    float depthTintWeight = smoothstep(0.04, 1.40, depthGapRaw);
    float thickVolumeWeight = smoothstep(0.18, 1.10, depthGapRaw);
    // Absorb red hardest, green moderately, blue barely -> transmitted light
    // turns blue with a faint cyan hint (matches the SoftRT path).
    vec3 sigmaA = vec3(0.55, 0.22, 0.045) + (vec3(1.0) - waterTint) * vec3(0.05, 0.02, 0.008);
    vec3 transmittance = exp(-sigmaA * opticalDepth);
    // Deep-water tint converges toward blue with a faint cyan hint (matches SoftRT).
    vec3 absorptionColor = mix(vec3(0.10, 0.32, 0.78), waterTint * vec3(0.95, 1.00, 1.04), 0.45);
    absorptionColor = mix(absorptionColor, deepTint * vec3(0.85, 0.95, 1.08), 0.28 + 0.34 * thickVolumeWeight);
    vec3 refractEnv = sampleEnvironment(refractDirW);
    // Cap how much of the raw refracted scene we let through — too much of this is what
    // lets bright sky leak straight through the fluid and produces the mercury look.
    float sceneTransmissionWeight = mix(0.75, 0.32, grazing);
    sceneTransmissionWeight *= mix(1.0, 0.70, smoothstep(0.6, 2.2, depthGapRaw));
    sceneTransmissionWeight *= mix(1.0, 0.80, topSurfaceWeight);
    float sceneRefractedLuma = dot(sceneRefracted, vec3(0.2126, 0.7152, 0.0722));
    float brightReceiverSuppress = smoothstep(0.72, 1.05, sceneRefractedLuma)
        * smoothstep(0.45, 0.95, NdotV)
        * smoothstep(0.05, 1.20, depthGapRaw);
    sceneTransmissionWeight *= (1.0 - 0.60 * brightReceiverSuppress);
    vec3 transmissionBase = mix(refractEnv, sceneRefracted, sceneTransmissionWeight);
    vec3 transmissionColor = mix(absorptionColor, transmissionBase, transmittance);
    vec3 bodyTint = mix(shallowTint, deepTint, 0.26 * depthTintWeight + 0.74 * thickVolumeWeight);
    transmissionColor = mix(transmissionColor, transmissionColor * bodyTint, 0.10 + 0.15 * thickVolumeWeight + 0.05 * edgeThickness);

    vec3 Fh = fresnelSchlick(sat(dot(H, V)), F0);
    float D = distributionGGX(NdotH, roughness);
    float G = geometrySmith(NdotV, NdotL, roughness);
    vec3 specBrdf = (D * G * Fh) / max(4.0 * NdotV * NdotL, 1e-4);
    // Sun specular toned down (was 10.5x -> now 3x) to prevent blown-out highlights.
    vec3 sunSpec = specBrdf * NdotL * vec3(3.0, 2.85, 2.7) * (1.0 + 0.25 * topSurfaceWeight);
    float scatterPhase = pow(sat(dot(-L, V)), 5.0);
    vec3 scatterLayer = shallowTint * (0.003 + 0.006 * topFacing) * scatterPhase * (1.0 - F.r) * (1.0 - 0.55 * thinSheetWeight);
    vec3 thinFilmRim = vec3(0.80, 0.91, 1.00) * thinSheetWeight * pow(1.0 - NdotV, 4.4) * 0.012;

    // Single Fresnel mix, but soft-capped so the water body is never fully hidden behind
    // reflections (pure F=1 at grazing is what makes wave crests look like chrome).
    vec3 Fcapped = min(F, vec3(0.62));
    vec3 rimTint = shallowTint * pow(1.0 - NdotV, 3.2) * 0.004;
    vec3 col = mix(transmissionColor, reflectColor, Fcapped);
    col += sunSpec * F.r * 0.7;
    col += scatterLayer * 0.75 + rimTint + thinFilmRim * 0.65;
    col += mix(shallowTint, waterTint, 0.50) * (0.004 + 0.010 * thickVolumeWeight);
    col = pow(max(col, vec3(0.0)), vec3(0.985));

    float aaWidth = max(fwidth(NdotV) * 2.6, 0.028);
    float meshNormalVariance = sat(max(length(fwidth(Nw)) * 2.2, normalNoise * 1.35));
    float silhouetteCoverage = smoothstep(0.0, aaWidth, NdotV + aaWidth * 0.18);
    float microEdgeFade = 1.0 - 0.12 * meshNormalVariance * (1.0 - smoothstep(0.10, 0.34, NdotV));
    float alphaCoverage = clamp(silhouetteCoverage * microEdgeFade, 0.0, 1.0);

    outColor = vec4(col, alphaCoverage);
}
