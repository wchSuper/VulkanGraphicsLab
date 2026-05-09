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

vec3 sampleSkyboxViewDir(vec3 dirView) {
    vec3 dirWorld = normalize((ubo.invView * vec4(dirView, 0.0)).xyz);
    return texture(skybox, dirWorld).rgb;
}

vec3 reconstructViewPos(vec2 uv, float depth01) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth01, 1.0);
    vec4 viewPos = ubo.invProj * clip;
    return viewPos.xyz / max(viewPos.w, 1e-6);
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

vec3 reconstructNormalStableFiltered(vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    float dL = fetchR(filteredDepth, uv - dx);
    float dR = fetchR(filteredDepth, uv + dx);
    float dD = fetchR(filteredDepth, uv - dy);
    float dU = fetchR(filteredDepth, uv + dy);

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
    float ct = clamp(cosTheta, 0.0, 1.0);
    return F0 + (vec3(1.0) - F0) * pow(1.0 - ct, 5.0);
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
    float dist = length((uvHit - uvReceiver) * screenSize) * 0.25;

    float radius = max(ubo.pbfCaustics0.y, 0.25);
    float denom = max(2.0 * radius * radius, 1e-6);
    return exp(-dist * dist / denom) * lightI * 0.060;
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

    vec3 sceneBase = texture(sceneColor, uv).rgb;
    vec2 invScene = 1.0 / vec2(textureSize(sceneColor, 0));
    float shadingMode = ubo.pbfParams0.x;
    bool pbfEnabled = (shadingMode > 0.5 && shadingMode < 1.5);
    bool glassEnabled = (shadingMode > 1.5);
    bool causticsEnabled = (ubo.pbfCaustics0.w > 0.5);
    float sceneD0 = texture(sceneDepth, uv).r;

    vec3 sceneBaseWithCaustics = sceneBase;
    if (causticsEnabled && ubo.pbfCaustics0.x > 1e-6 && sceneD0 < 0.99999) {
        // PBF-style caustics: photons.comp + discard + Gaussian-blur already
        // produces continuous caustic curves, so consume the texture directly
        // (PBF-reference composition).  sampleStructuredCaustics is an
        // unsharp-mask designed for procedural/noisy caustics that subtracts
        // ~96% of the local background and cancels a properly-blurred image.
        vec4 cScene = texture(causticsimage, uv);
        float causticsBoostScene = 3.0;
        float receiverMaskScene = 1.0 - exp(-max(cScene.a, 0.0) * 1.5);
        vec3 cRgbScene = max(cScene.rgb, vec3(0.0));
        float cMaxScene = max(cRgbScene.r, max(cRgbScene.g, cRgbScene.b));
        if (receiverMaskScene > 1e-6 && cMaxScene > 1e-6) {
            vec3 chromaScene = cRgbScene / cMaxScene;
            float mappedScene = receiverMaskScene * (1.0 - exp(-(cMaxScene * causticsBoostScene)));
            vec3 addScene = chromaScene * mappedScene;
            sceneBaseWithCaustics = sceneBase + sceneBase * addScene;
        }
    }

    uint debugView = ubo.ssfrRaymarchU0.w;
    bool debugEnabled = (debugView != 0u);

    float dPresence = pbfEnabled ? dRaw : d;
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

    float tCenter = pbfEnabled ? tRaw : t;
    float tMax = tCenter;
    float tSum = 0.0;
    float tCount = 0.0;
    float dMin = 1.0;
    float dCount = 0.0;
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++) {
            vec2 uvs = clamp(uv + dx * float(ox) + dy * float(oy), vec2(0.0), vec2(1.0));
            float tt = pbfEnabled ? fetchR(rawThickness, uvs) : fetchR(thicknessTex, uvs);
            tMax = max(tMax, tt);
            tSum += tt;
            if (tt > 1e-6) {
                tCount += 1.0;
            }

            float dd = pbfEnabled ? fetchR(rawDepth, uvs) : fetchR(filteredDepth, uvs);
            if (dd < 0.99999) {
                dMin = min(dMin, dd);
                dCount += 1.0;
            }
        }
    }

    float tAvg = tSum / 9.0;
    float coveragePre = tCount / 9.0;
    float tAlpha = glassEnabled ? tCenter : (pbfEnabled ? tCenter : ((coveragePre < 0.34) ? min(tCenter, tAvg) : tCenter));
    float tAbsorb = pbfEnabled ? tAlpha : (tAlpha * coveragePre);
    float dUse = (d < 0.99999) ? d : dMin;
    if (!glassEnabled) {
        dUse = max(dUse, dRaw);
    }

    if (!debugEnabled && tAlpha <= 1e-4) {
        outColor = vec4(sceneBaseWithCaustics, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    float alphaRaw = 1.0 - exp(-tAlpha * (pbfEnabled ? 0.030 : 0.080));
    float alpha0 = smoothstep(0.02, 0.20, alphaRaw);
    alpha0 = clamp(alpha0, 0.0, 0.98);

    float thicknessFactorRaw = clamp(1.0 - exp(-tRaw * 0.060), 0.0, 1.0);
    float thickGateRaw = smoothstep(0.08, 0.30, thicknessFactorRaw);
    float silhouetteGateRaw = smoothstep(0.16, 0.32, thicknessFactorRaw);
    silhouetteGateRaw *= silhouetteGateRaw;

    float depthCoverage = dCount / 9.0;
    float depthEdgeSuppress = smoothstep(pbfEnabled ? 0.82 : 0.60, pbfEnabled ? 0.98 : 0.95, depthCoverage);
    float alphaBase = alpha0;
    alphaBase *= depthEdgeSuppress;

    float coverage = tCount / 9.0;
    float edgeSuppress = smoothstep(pbfEnabled ? 0.75 : 0.55, pbfEnabled ? 0.96 : 0.90, coverage);
    alphaBase *= edgeSuppress;

    float centerRel = tCenter / max(tMax, 1e-6);
    float centerSuppress = smoothstep(0.20, 0.60, centerRel);
    if (glassEnabled) {
        centerSuppress = 1.0;
    }
    alphaBase *= centerSuppress;

    float neighborhood = tAvg / max(tMax, 1e-6);
    float spraySuppress = smoothstep(0.25, 0.60, neighborhood);
    if (glassEnabled) {
        spraySuppress = 1.0;
    }
    alphaBase *= spraySuppress;
    if (pbfEnabled) {
        alphaBase *= silhouetteGateRaw;
    }

    float alphaBlend = alpha0;
    if (!glassEnabled) {
        float thicknessFactorBlend = clamp(1.0 - exp(-(pbfEnabled ? tRaw : tAlpha) * 0.060), 0.0, 1.0);
        float thinGateBlend = smoothstep(pbfEnabled ? 0.01 : 0.03, pbfEnabled ? 0.08 : 0.12, thicknessFactorBlend);
        float rawPresence = step(1e-6, tRaw);
        alphaBlend *= edgeSuppress * depthEdgeSuppress * thinGateBlend * rawPresence;
        if (pbfEnabled) {
            alphaBlend = max(alphaBlend, (0.02 + 0.14 * thickGateRaw) * alpha0 * rawPresence);
        }
    }
    if (pbfEnabled) {
        alphaBlend *= silhouetteGateRaw;
    }

    float edgeMask = edgeSuppress * centerSuppress * depthEdgeSuppress;
    edgeMask *= edgeMask;
    if (pbfEnabled) {
        edgeMask *= edgeMask;
    }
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
        N = reconstructNormalStableFiltered(uv, dUse);
    } else if (pbfEnabled) {
        vec3 Nraw = reconstructNormalStableRaw(uv, dRaw);
        vec3 Nf = reconstructNormalStableFiltered(uv, shadeDepth);
        float smoothW = clamp(silhouetteGateRaw, 0.0, 1.0);
        N = normalize(mix(Nraw, Nf, smoothW));
    } else {
        N = reconstructNormal(uv, dUse);
    }

    float thicknessFactor = clamp(1.0 - exp(-(pbfEnabled ? tRaw : tAlpha) * 0.060), 0.0, 1.0);
    float thickGate = smoothstep(0.08, 0.30, thicknessFactor);
    float offsetGate = thickGate * thickGate;

    float offsetGateRaw = thickGateRaw * thickGateRaw;
    float offsetGateUse = glassEnabled ? offsetGate : min(offsetGate, offsetGateRaw);

    if (debugEnabled) {
        if (debugView == 13u) {
            outColor = vec4(0.0, 1.0, 0.0, 1.0);
            gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
            return;
        }
        if (debugView == 14u) {
            outColor = vec4(0.0, 0.0, 1.0, 1.0);
            gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
            return;
        }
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
                vec3 reflectDbg = texture(sceneColor, uvReflectDbg).rgb;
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
        } else if (debugView == 13u) {
            float sd = texture(sceneDepth, uv).r;
            v = smoothstep(0.0, 0.002, sd - (dRaw - 1e-4)) * (1.0 - step(0.99999, sd));
        } else if (debugView == 14u) {
            vec3 NwTmp = normalize(mat3(ubo.invView) * N);
            vec3 causticsDbg = computeCausticsPBF(uv, uv, dRaw, tAbsorb, N, NwTmp);
            v = clamp(length(causticsDbg), 0.0, 1.0);
        }
        v = clamp(v, 0.0, 1.0);
        float vis = clamp(1.0 - exp(-v * 8.0), 0.0, 1.0);
        if (debugView == 12u || debugView == 13u || debugView == 14u) {
            outColor = vec4(vec3(vis), 1.0);
        } else {
            outColor = vec4(mix(sceneBase, vec3(1.0, 0.0, 0.0), vis), 1.0);
        }
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }
    if (!pbfEnabled && !glassEnabled) {
        alpha = max(alpha, 0.32 * thicknessFactor * depthEdgeSuppress * edgeMask);
    }

    if (!glassEnabled) {
        alpha *= thickGate;
        edgeMask *= thickGate;
        if (alphaBlend <= 1e-6) {
            outColor = vec4(sceneBase, 1.0);
            gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
            return;
        }
    }
    float pbfAlphaBlend = pbfEnabled ? clamp(alphaBlend, 0.0, 1.0) : alphaBlend;
    float pbfAlphaShade = pbfEnabled ? clamp(alpha, 0.0, 1.0) : alpha;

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

        float refractStrength = ubo.pbfParams0.z * (0.25 + 0.75 * thicknessFactor) * (0.35 + 0.65 * (1.0 - NdV));
        refractStrength = clamp(refractStrength, -0.28, 0.28);
        vec2 uvOffG = T.xy * refractStrength;
        uvOffG *= baseMaskG;
        vec2 pxOffG = uvOffG / max(invScene, vec2(1e-6));
        float pxLenG = length(pxOffG);
        if (pxLenG > 3.0) {
            uvOffG *= 3.0 / max(pxLenG, 1e-6);
        }
        vec2 uvRefractG = clamp(uv + uvOffG, vec2(0.001), vec2(0.999));

        float sceneDRefract = texture(sceneDepth, uvRefractG).r;
        float allow = smoothstep(0.0, 0.002, sceneDRefract - (dUse - 1e-4));
        uvRefractG = mix(uv, uvRefractG, allow);

        if ((ubo.ssfrRaymarchU0.x & 1u) != 0u && abs(ubo.pbfParams0.z) > 1e-5) {
            vec2 uvHit;
            vec3 dir = normalize(T);
            if (ssfrRaymarchHit(P, dir, uvHit)) {
                uvRefractG = uvHit;
            }
        }

        vec3 sceneCol = texture(sceneColor, uvRefractG).rgb;

        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        float attenScale = max(ubo.pbfColorAtten.w, 0.0);
        vec3 transmittance = exp(-(vec3(1.0) - fluidColor) * tAlpha * attenScale * 0.65);
        float attenW = smoothstep(0.10, 0.45, thicknessFactor) * baseMaskG;
        vec3 refractColorG = sceneCol * mix(vec3(1.0), transmittance, attenW);

        vec3 dirReflect0 = normalize(reflect(-V, N));
        vec3 reflectSky = sampleSkyboxViewDir(dirReflect0);
        float reflectPxG = 2.0;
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
        vec3 reflectSsr = texture(sceneColor, uvReflectG).rgb;
        float sceneDReflect = texture(sceneDepth, uvReflectG).r;
        float allowReflect = smoothstep(0.0, 0.002, sceneDReflect - (dUse - 1e-4));
        reflectSsr = mix(sceneBase, reflectSsr, allowReflect);
        float ssrMix = ((ubo.ssfrRaymarchU0.x & 2u) != 0u) ? ssrHitW : 0.15;
        vec3 reflectColG = mix(reflectSky, reflectSsr, ssrMix);

        vec3 F0G = vec3(0.04);
        vec3 FvG = fresnelSchlick(NdV, F0G);
        float reflectWeight = clamp(ubo.pbfParams0.w, 0.0, 1.0);
        float shadeMaskG = alphaGShade * thickGateG * edgeMask * viewGateG;
        vec3 reflectW = clamp(FvG * (0.85 + 0.15 * thicknessFactor) * reflectWeight * 1.35 * shadeMaskG, vec3(0.0), vec3(1.0));

        float roughnessG = 0.02;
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

            float NDF = DistributionGGX(N, H, roughnessG);
            float G = GeometrySmith(N, V, L, roughnessG);
            vec3 F = fresnelSchlick(saturate(dot(H, V)), F0G);

            vec3 numerator = NDF * G * F;
            float denom = max(4.0 * NdV * NdotL, 1e-6);
            vec3 specular = min((numerator / denom), vec3(6.0));

            LoG += specular * radiance * NdotL;
        }

        vec3 transW = clamp(vec3(1.0) - 0.65 * FvG, vec3(0.0), vec3(1.0));
        refractColorG *= transW;
        vec3 base = mix(refractColorG, reflectColG, reflectW);
        vec3 baseBlend = mix(sceneBase, base, fade);
        vec3 highlight = LoG * shadeMaskG;
        vec3 color = baseBlend + highlight * fade;

        gl_FragDepth = clamp(dUse, 0.0, 0.99999);
        outColor = vec4(color, 1.0);
        return;
    }

    // Clear water-ish parameters
    vec3 F0 = vec3(0.02);
    float roughness = 0.02;

    // Depth-aware refraction: clamp refracted UV so we don't sample foreground geometry.
    float refractionIor = pbfEnabled ? max(ubo.pbfParams0.y, 1.0) : 1.333;

    float eta = 1.0 / refractionIor;
    vec3 R = refract(-V, N, eta);

    vec2 uvRefract;
    if (pbfEnabled) {
        float refractStrength = (R.y * ubo.pbfParams0.z);
        refractStrength = clamp(refractStrength, -0.10, 0.10);
        float refractGate = thickGateRaw * silhouetteGateRaw;
        vec2 uvOff = N.xy * refractStrength * refractGate;
        vec2 pxOff = uvOff / max(invScene, vec2(1e-6));
        float pxLen = length(pxOff);
        if (pxLen > 3.0) {
            uvOff *= 3.0 / max(pxLen, 1e-6);
        }
        uvRefract = clamp(uv + uvOff, vec2(0.001), vec2(0.999));
    } else {
        float refractPx = 2.5 * (0.20 + 0.80 * thicknessFactor) * edgeMask * offsetGate;
        vec2 uvOff = R.xy * refractPx * invScene;
        uvRefract = clamp(uv + uvOff, vec2(0.001), vec2(0.999));
    }

    // If refracted sample is in front of scene geometry, push it back toward original uv.
    float sceneDRefract = texture(sceneDepth, uvRefract).r;
    float depthRef = pbfEnabled ? dRaw : dUse;
    float allow = smoothstep(0.0, 0.002, sceneDRefract - (depthRef - 1e-4));
    uvRefract = mix(uv, uvRefract, allow * thickGateRaw);

    if ((ubo.ssfrRaymarchU0.x & 1u) != 0u) {
        vec2 uvHit;
        vec3 dir = normalize(R);
        if (ssfrRaymarchHit(P, dir, uvHit)) {
            uvRefract = uvHit;
        } else if (!pbfEnabled) {
            uvRefract = uv;
        }
    }

    vec3 refractCol = texture(sceneColor, uvRefract).rgb;
    if (causticsEnabled && ubo.pbfCaustics0.x > 1e-6) {
        vec4 c = texture(causticsimage, uvRefract);
        float w = (0.10 + 0.90 * pbfAlphaShade);
        float causticsBoost = 3.0;
        float receiverMask = 1.0 - exp(-max(c.a, 0.0) * 1.5);
        vec3 cRgb = max(c.rgb, vec3(0.0));
        float cMax = max(cRgb.r, max(cRgb.g, cRgb.b));
        vec3 chroma = (cMax > 1e-6) ? (cRgb / cMax) : vec3(0.0);
        float mapped = receiverMask * (1.0 - exp(-(cMax * (w * causticsBoost))));
        vec3 add = chroma * mapped;
        refractCol += clamp(add, vec3(0.0), vec3(1.0));
    }

    if (pbfEnabled) {
        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        float attenScale = max(ubo.pbfColorAtten.w, 0.0);
        float k = attenScale * 8.0;
        vec3 attenuationFactor = exp(-(vec3(1.0) - fluidColor) * (tAbsorb * k));
        refractCol *= attenuationFactor;
        refractCol += (vec3(1.0) - attenuationFactor) * fluidColor * 0.10;
    } else {
        vec3 absorptionCoeff = vec3(2.2, 0.85, 0.35);
        vec3 transmittance = exp(-absorptionCoeff * tAbsorb * 0.035);
        refractCol *= transmittance;
    }

    if (pbfEnabled) {
        vec3 viewPosWorld = (ubo.invView * vec4(P, 1.0)).xyz;
        vec3 cameraPosWorld = (ubo.invView * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
        vec3 Iw = normalize(cameraPosWorld - viewPosWorld);
        vec3 Nw = normalize(mat3(ubo.invView) * N);

        vec3 dirReflectV = normalize(reflect(-V, N));
        vec3 reflectColSky = sampleSkyboxViewDir(dirReflectV);
        if ((ubo.ssfrRaymarchU0.x & 2u) != 0u) {
            vec2 uvHit;
            if (ssfrRaymarchHit(P, dirReflectV, uvHit)) {
                vec3 reflectSsr = texture(sceneColor, uvHit).rgb;
                float sceneDReflect = texture(sceneDepth, uvHit).r;
                float allowReflect = smoothstep(0.0, 0.002, sceneDReflect - (dRaw - 1e-4));
                reflectColSky = mix(sceneBase, reflectSsr, allowReflect);
            }
        }
        vec3 fluidColor = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
        reflectColSky *= mix(vec3(1.0), fluidColor, 0.35);

        float reflectWeight = clamp(ubo.pbfParams0.w, 0.0, 1.0);
        float NdV = saturate(dot(N, V));
        float ior = max(ubo.pbfParams0.y, 1.0);
        float f0 = pow((1.0 - ior) / (1.0 + ior), 2.0);
        vec3 Fv = fresnelSchlick(NdV, vec3(f0));
        float reflectStrength = 0.75;
        float reflectAmt = reflectWeight * reflectStrength * (0.15 + 0.85 * clamp(Fv.r, 0.0, 1.0));
        float roughnessPbf = 0.02;
        vec3 LoPbf = vec3(0.0);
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
            float NDF = DistributionGGX(N, H, roughnessPbf);
            float G = GeometrySmith(N, V, L, roughnessPbf);
            vec3 F = fresnelSchlick(saturate(dot(H, V)), vec3(f0));
            vec3 numerator = NDF * G * F;
            float denom = max(4.0 * NdV * NdotL, 1e-6);
            vec3 specular = min((numerator / denom), vec3(6.0));
            LoPbf += specular * radiance * NdotL;
        }
        vec3 colorPbf = refractCol + reflectColSky * reflectAmt;
        colorPbf += LoPbf * (0.12 + 0.88 * pbfAlphaShade) * reflectWeight;
        colorPbf = mix(sceneBase, colorPbf, pbfAlphaBlend);
        gl_FragDepth = clamp(dRaw, 0.0, 0.99999);
        outColor = vec4(colorPbf, 1.0);
        return;
    }

    float NdV = saturate(dot(N, V));
    float viewGate = smoothstep(0.10, 0.35, NdV);
    vec3 Fv = fresnelSchlick(NdV, F0);
    float reflectWeightParam = pbfEnabled ? clamp(ubo.pbfParams0.w, 0.0, 1.0) : 1.0;
    float shadeMask = edgeMask * alpha * thickGate * viewGate * reflectWeightParam;

    // Spec highlights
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

        float NDF = DistributionGGX(N, H, roughness);
        float G = GeometrySmith(N, V, L, roughness);
        vec3 F = fresnelSchlick(saturate(dot(H, V)), F0);

        vec3 numerator = NDF * G * F;
        float denom = max(4.0 * saturate(dot(N, V)) * NdotL, 1e-6);
        vec3 specular = min((numerator / denom), vec3(6.0)) * shadeMask;

        Lo += specular * radiance * NdotL;
    }

    vec3 dirReflect0 = normalize(reflect(-V, N));
    float reflectPx = 2.0;
    vec2 uvReflect = clamp(uv + dirReflect0.xy * reflectPx * invScene * (edgeMask * offsetGateUse), vec2(0.001), vec2(0.999));
    if ((ubo.ssfrRaymarchU0.x & 2u) != 0u) {
        vec2 uvHit;
        vec3 dir = dirReflect0;
        if (ssfrRaymarchHit(P, dir, uvHit)) {
            uvReflect = uvHit;
        } else {
            uvReflect = uv;
        }
    }
    vec3 reflectCol = texture(sceneColor, uvReflect).rgb;
    float reflectThickness = smoothstep(0.08, 0.35, thicknessFactor);
    vec3 reflectW = clamp(Fv * 1.25, vec3(0.0), vec3(1.0));
    reflectW *= (reflectThickness * edgeMask * alpha * viewGate);
    if (pbfEnabled) {
        reflectW *= reflectWeightParam;
    }
    vec3 refractW = pbfEnabled
        ? clamp(vec3(1.0) - Fv * reflectWeightParam, vec3(0.0), vec3(1.0))
        : clamp(vec3(1.0) - 0.55 * Fv, vec3(0.0), vec3(1.0));
    vec3 refractColE = refractCol * refractW;
    vec3 base = mix(refractColE, reflectCol, reflectW);

    // Make it more "clear": mostly refraction, minimal tint.
    float rim = pow(1.0 - NdV, 2.5) * viewGate;
    vec3 rimCol = vec3(0.25, 0.65, 1.05) * (0.30 + 0.70 * thicknessFactor);
    vec3 color = base + Lo + rimCol * (edgeMask * alpha) * rim * 0.55 * thickGate * reflectWeightParam;

    // Blend back into the scene.
    color = mix(sceneBaseWithCaustics, color, alphaBlend);

    gl_FragDepth = clamp(dUse, 0.0, 0.99999);
    outColor = vec4(color, 1.0);
}
