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
    return clamp(c, ivec2(0), sz - ivec2(1));
}

float fetchR(sampler2D tex, vec2 uv) {
    return texelFetch(tex, texelCoordClamped(tex, uv), 0).r;
}

vec3 sampleSceneColor(vec2 uv) {
    return texture(sceneColor, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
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

vec3 reconstructNormalStable(sampler2D depthTex, vec2 uv, float centerDepth) {
    vec2 dx = vec2(ubo.invScreenSize.x, 0.0);
    vec2 dy = vec2(0.0, ubo.invScreenSize.y);

    float dL = fetchR(depthTex, uv - dx);
    float dR = fetchR(depthTex, uv + dx);
    float dD = fetchR(depthTex, uv - dy);
    float dU = fetchR(depthTex, uv + dy);

    if (dL >= 0.99999) dL = centerDepth;
    if (dR >= 0.99999) dR = centerDepth;
    if (dD >= 0.99999) dD = centerDepth;
    if (dU >= 0.99999) dU = centerDepth;

    vec3 pC = reconstructViewPos(uv, centerDepth);
    vec3 pL = reconstructViewPos(uv - dx, dL);
    vec3 pR = reconstructViewPos(uv + dx, dR);
    vec3 pD = reconstructViewPos(uv - dy, dD);
    vec3 pU = reconstructViewPos(uv + dy, dU);

    vec3 leftDx = pC - pL;
    vec3 rightDx = pR - pC;
    vec3 downDy = pC - pD;
    vec3 upDy = pU - pC;

    vec3 vx = (abs(leftDx.z) > abs(rightDx.z)) ? rightDx : leftDx;
    vec3 vy = (abs(upDy.z) > abs(downDy.z)) ? downDy : upDy;

    vec3 n = cross(vx, vy);
    float ln = length(n);
    n = (ln > 1e-6) ? (n / ln) : vec3(0.0, 0.0, 1.0);
    if (dot(n, -pC) < 0.0) {
        n = -n;
    }
    return n;
}

vec3 reconstructNormalHybrid(vec2 uv, float dRaw, float dFiltered, float edgeBlend) {
    vec3 nRaw = reconstructNormalStable(rawDepth, uv, dRaw);
    vec3 nFiltered = reconstructNormalStable(filteredDepth, uv, dFiltered);
    return normalize(mix(nRaw, nFiltered, clamp(edgeBlend, 0.0, 1.0)));
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    float t = pow(1.0 - saturate(cosTheta), 5.0);
    return F0 + (vec3(1.0) - F0) * t;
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
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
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

    vec3 prevPos = P + dir * prevT;
    if (!projectToUvDepth(prevPos, prevUv, prevRayDepth)) return false;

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

        prevT = t;
        prevUv = uv;
        prevRayDepth = rayDepth;
    }

    return false;
}

float thicknessToFactor(float thickness, float scale) {
    return clamp(1.0 - exp(-max(thickness, 0.0) * scale), 0.0, 1.0);
}

void main() {
    vec2 uv = clamp(fragTexCoord, vec2(0.0), vec2(1.0));
    vec2 invScene = 1.0 / vec2(textureSize(sceneColor, 0));

    float dFiltered = fetchR(filteredDepth, uv);
    float tFiltered = max(fetchR(thicknessTex, uv), 0.0);
    float dRaw = fetchR(rawDepth, uv);
    float tRaw = max(fetchR(rawThickness, uv), 0.0);
    float sceneD0 = texture(sceneDepth, uv).r;
    vec3 sceneBase = sampleSceneColor(uv);

    uint debugView = ubo.ssfrRaymarchU0.w;
    bool debugEnabled = (debugView != 0u);

    float shadingMode = ubo.pbfParams0.x;
    bool pbfEnabled = (shadingMode > 0.5 && shadingMode < 1.5);
    bool glassEnabled = (shadingMode > 1.5);

    float surfaceDepth = (dRaw < 0.99999) ? dRaw : dFiltered;
    if (surfaceDepth >= 0.99999) {
        outColor = vec4(sceneBase, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    bool occluded = (sceneD0 < 0.99999 && sceneD0 < surfaceDepth - 1e-5);
    if (!debugEnabled && occluded) {
        outColor = vec4(sceneBase, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    float rawCoverage = 0.0;
    float filteredCoverage = 0.0;
    float tNeighborhood = 0.0;
    float tMax = max(tRaw, tFiltered);
    for (int oy = -1; oy <= 1; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            vec2 uvs = clamp(uv + vec2(float(ox), float(oy)) * ubo.invScreenSize, vec2(0.0), vec2(1.0));
            float tr = max(fetchR(rawThickness, uvs), 0.0);
            float tf = max(fetchR(thicknessTex, uvs), 0.0);
            rawCoverage += step(1e-6, tr);
            filteredCoverage += step(1e-6, tf);
            tNeighborhood += tr;
            tMax = max(tMax, max(tr, tf));
        }
    }
    rawCoverage /= 9.0;
    filteredCoverage /= 9.0;
    tNeighborhood /= 9.0;

    float thicknessRawFactor = thicknessToFactor(tRaw, 0.055);
    float thicknessFactor = thicknessToFactor(max(tRaw, tFiltered), glassEnabled ? 0.050 : 0.045);
    float thicknessCore = thicknessToFactor(max(tFiltered, tNeighborhood), glassEnabled ? 0.042 : 0.038);

    float silhouette = smoothstep(0.05, 0.17, thicknessRawFactor);
    silhouette *= smoothstep(0.16, 0.42, rawCoverage);

    float body = smoothstep(0.04, 0.48, thicknessCore);
    float alpha = clamp(body * silhouette, 0.0, 0.96);

    if (!debugEnabled && (silhouette <= 1e-3 || alpha <= 1e-3)) {
        outColor = vec4(sceneBase, 1.0);
        gl_FragDepth = clamp(sceneD0, 0.0, 0.99999);
        return;
    }

    float depthForNormal = (dFiltered < 0.99999) ? dFiltered : surfaceDepth;
    float edgeBlend = smoothstep(0.08, 0.22, thicknessRawFactor);
    vec3 P = reconstructViewPos(uv, depthForNormal);
    vec3 V = normalize(-P);
    vec3 N = reconstructNormalHybrid(uv, surfaceDepth, depthForNormal, edgeBlend);
    float NdV = saturate(dot(N, V));

    float iorParam = max(ubo.pbfParams0.y, 0.0);
    float ior = (iorParam > 1.0001) ? iorParam : 1.333;
    float refractScaleParam = abs(ubo.pbfParams0.z);
    float refractScale = (refractScaleParam > 1e-4) ? refractScaleParam : (glassEnabled ? 0.085 : 0.060);
    float reflectWeightParam = clamp(ubo.pbfParams0.w, 0.0, 1.0);
    if (reflectWeightParam <= 1e-4) {
        reflectWeightParam = glassEnabled ? 0.70 : 0.55;
    }

    vec3 userTint = clamp(ubo.pbfColorAtten.xyz, vec3(0.0), vec3(1.0));
    float userTintW = step(1e-4, dot(userTint, userTint));
    vec3 waterTint = mix(vec3(0.18, 0.44, 0.86), userTint, userTintW * (pbfEnabled ? 0.35 : 0.20));
    vec3 deepTint = mix(vec3(0.58, 0.77, 0.98), waterTint, 0.70);

    float attenScale = max(ubo.pbfColorAtten.w, 0.0);
    if (attenScale <= 1e-4) {
        attenScale = glassEnabled ? 0.20 : 0.28;
    }

    vec3 T = refract(-V, N, 1.0 / ior);
    if (dot(T, T) <= 1e-8) {
        T = normalize(-V);
    }

    float bend = (0.20 + 0.80 * thicknessFactor) * (0.10 + 0.90 * (1.0 - NdV));
    vec2 uvOff = T.xy * refractScale * bend * alpha;
    vec2 pxOff = uvOff / max(invScene, vec2(1e-6));
    float pxLen = length(pxOff);
    float refractPxMax = glassEnabled ? 3.0 : 2.5;
    if (pxLen > refractPxMax) {
        uvOff *= refractPxMax / max(pxLen, 1e-6);
    }

    vec2 uvRefract = clamp(uv + uvOff, vec2(0.001), vec2(0.999));
    float sceneDRefract = texture(sceneDepth, uvRefract).r;
    float allowRefract = smoothstep(0.0, 0.003, sceneDRefract - (surfaceDepth - 2e-4));
    uvRefract = mix(uv, uvRefract, allowRefract);

    if ((ubo.ssfrRaymarchU0.x & 1u) != 0u && refractScale > 1e-5) {
        vec2 uvHit;
        if (ssfrRaymarchHit(P, normalize(T), uvHit)) {
            float hitDepth = texture(sceneDepth, uvHit).r;
            float allowHit = smoothstep(0.0, 0.003, hitDepth - (surfaceDepth - 2e-4));
            uvRefract = mix(uvRefract, uvHit, allowHit);
        }
    }

    vec3 sceneCol = sampleSceneColor(uvRefract);
    float opticalDepth = mix(0.20, 2.20, thicknessFactor) * (0.45 + 1.10 * attenScale);
    vec3 absorptionCoeff = vec3(2.6, 1.15, 0.22);
    vec3 transmittance = exp(-absorptionCoeff * opticalDepth);
    vec3 refractColor = sceneCol * transmittance + deepTint * (vec3(1.0) - transmittance) * 0.34;

    vec3 R = normalize(reflect(-V, N));
    vec3 reflectSky = sampleSkyboxViewDir(R);
    vec2 uvReflect = clamp(uv + R.xy * invScene * (1.2 + 1.8 * thicknessFactor), vec2(0.001), vec2(0.999));
    float sceneDReflect = texture(sceneDepth, uvReflect).r;
    float allowReflect = smoothstep(0.0, 0.003, sceneDReflect - (surfaceDepth - 2e-4));
    vec3 reflectScene = sampleSceneColor(uvReflect);
    float ssrHitW = 0.0;
    if ((ubo.ssfrRaymarchU0.x & 2u) != 0u) {
        vec2 uvHit;
        if (ssfrRaymarchHit(P, R, uvHit)) {
            uvReflect = uvHit;
            reflectScene = sampleSceneColor(uvHit);
            ssrHitW = 1.0;
        }
    }
    vec3 reflectColor = mix(reflectSky, reflectScene, max(ssrHitW, allowReflect * 0.45));
    reflectColor = mix(reflectColor, reflectColor * deepTint, 0.08 * thicknessFactor);

    float f0Scalar = pow((ior - 1.0) / (ior + 1.0), 2.0);
    vec3 F0 = vec3(clamp(f0Scalar, 0.02, 0.12));
    vec3 F = fresnelSchlick(NdV, F0);
    vec3 reflectW = clamp(F * (0.30 + 0.70 * reflectWeightParam) * (0.25 + 0.75 * thicknessFactor), vec3(0.0), vec3(0.98));

    float roughness = glassEnabled ? 0.025 : 0.045;
    vec3 specularLight = vec3(0.0);
    int lightCount = clamp(lightsUbo.numLights, 0, 8);
    for (int i = 0; i < lightCount; ++i) {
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
        float NDF = DistributionGGX(N, H, roughness);
        float G = GeometrySmith(N, V, L, roughness);
        vec3 Fh = fresnelSchlick(saturate(dot(H, V)), F0);
        vec3 numerator = NDF * G * Fh;
        float denom = max(4.0 * max(NdV, 1e-4) * NdotL, 1e-6);
        vec3 specular = min(numerator / denom, vec3(6.0));
        vec3 radiance = light.color.rgb * light.intensity * attenuation;
        specularLight += specular * radiance * NdotL;
    }
    specularLight *= (0.20 + 0.80 * alpha);

    vec3 fluidSurface = mix(refractColor, reflectColor, reflectW);
    fluidSurface += specularLight;
    fluidSurface = mix(fluidSurface, fluidSurface * deepTint, 0.05 * thicknessFactor);

    vec3 finalColor = mix(sceneBase, fluidSurface, alpha);

    if (debugEnabled) {
        float dbg = 0.0;
        if (debugView == 1u) {
            dbg = alpha;
        } else if (debugView == 2u) {
            dbg = silhouette;
        } else if (debugView == 3u) {
            dbg = thicknessFactor;
        } else if (debugView == 4u) {
            dbg = body;
        } else if (debugView == 5u) {
            dbg = rawCoverage;
        } else if (debugView == 6u) {
            dbg = allowRefract;
        } else if (debugView == 7u) {
            dbg = occluded ? 1.0 : 0.0;
        } else if (debugView == 8u) {
            dbg = clamp(length(reflectColor - sceneBase) / 1.5, 0.0, 1.0);
        } else if (debugView == 9u) {
            dbg = clamp(length((uvReflect - uv) / max(invScene, vec2(1e-6))) / 12.0, 0.0, 1.0);
        } else if (debugView == 10u) {
            dbg = max(ssrHitW, allowReflect);
        } else if (debugView == 11u) {
            dbg = saturate((surfaceDepth - sceneD0) * 500.0);
        } else if (debugView == 12u) {
            dbg = 0.0;
        } else if (debugView == 13u) {
            dbg = 0.0;
        } else if (debugView == 14u) {
            dbg = 0.0;
        }
        outColor = vec4(mix(sceneBase, vec3(0.0, 0.85, 1.0), clamp(dbg, 0.0, 1.0)), 1.0);
        gl_FragDepth = clamp(surfaceDepth, 0.0, 0.99999);
        return;
    }

    outColor = vec4(finalColor, 1.0);
    gl_FragDepth = clamp(surfaceDepth, 0.0, 0.99999);
}
