#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform SoftRtUBO {
    mat4 viewInverse;
    mat4 projInverse;
    vec4 cameraPos;
    vec4 color;
    vec4 boundsMin;
    vec4 boundsMax;
    uvec4 paramsU;
    vec4 paramsF;
    vec4 mainLightDirAndIntensity;
    vec4 mainLightColor;
} ubo;

layout(binding = 1) uniform sampler2D sceneColor;
layout(binding = 2) uniform sampler2D sceneDepth;
layout(binding = 3) uniform samplerCube environmentMap;

layout(binding = 4, std430) readonly buffer DensityBuffer {
    uint density[];
} inDensity;

layout(binding = 5) uniform sampler2D panoramaMap;

const float EPS = 1e-5;
const float BIG_T = 1e30;

const vec2 EDGE_AA_OFFSETS[4] = vec2[](
    vec2(-0.50,  0.00),
    vec2( 0.50,  0.00),
    vec2( 0.00, -0.50),
    vec2( 0.00,  0.50));

float sat(float x) {
    return clamp(x, 0.0, 1.0);
}

vec3 fresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (vec3(1.0) - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

float distributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float nh2 = NdotH * NdotH;
    float denom = nh2 * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265358979323846 * denom * denom, 1e-6);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

float geometrySmith(float NdotV, float NdotL, float roughness) {
    return geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
}

uint flatten(uvec3 p, uint res) {
    return p.x + p.y * res + p.z * res * res;
}

float sampleDensity(uvec3 p, uint res) {
    float density = float(inDensity.density[flatten(p, res)]) / max(1.0, ubo.paramsF.y);
    return clamp(density, 0.0, 1.0);
}

uvec3 clampCoord(ivec3 p, uint res) {
    ivec3 q = clamp(p, ivec3(0), ivec3(int(res) - 1));
    return uvec3(q);
}

vec3 worldToGrid(vec3 w, vec3 bmin, vec3 bmax, uint res) {
    vec3 extent = max(bmax - bmin, vec3(1e-6));
    float resMinus1 = max(1.0, float(res - 1u));
    vec3 g = (w - bmin) / extent * resMinus1;
    return clamp(g, vec3(0.0), vec3(resMinus1));
}

float sampleDensityLinear(vec3 g, uint res) {
    float resMinus1 = max(1.0, float(res - 1u));
    vec3 gc = clamp(g, vec3(0.0), vec3(resMinus1));
    ivec3 base = ivec3(floor(gc));
    vec3 f = gc - vec3(base);

    uvec3 p000 = clampCoord(base, res);
    uvec3 p100 = clampCoord(base + ivec3(1, 0, 0), res);
    uvec3 p010 = clampCoord(base + ivec3(0, 1, 0), res);
    uvec3 p110 = clampCoord(base + ivec3(1, 1, 0), res);
    uvec3 p001 = clampCoord(base + ivec3(0, 0, 1), res);
    uvec3 p101 = clampCoord(base + ivec3(1, 0, 1), res);
    uvec3 p011 = clampCoord(base + ivec3(0, 1, 1), res);
    uvec3 p111 = clampCoord(base + ivec3(1, 1, 1), res);

    float c000 = sampleDensity(p000, res);
    float c100 = sampleDensity(p100, res);
    float c010 = sampleDensity(p010, res);
    float c110 = sampleDensity(p110, res);
    float c001 = sampleDensity(p001, res);
    float c101 = sampleDensity(p101, res);
    float c011 = sampleDensity(p011, res);
    float c111 = sampleDensity(p111, res);

    float c00 = mix(c000, c100, f.x);
    float c10 = mix(c010, c110, f.x);
    float c01 = mix(c001, c101, f.x);
    float c11 = mix(c011, c111, f.x);
    float c0 = mix(c00, c10, f.y);
    float c1 = mix(c01, c11, f.y);
    return mix(c0, c1, f.z);
}

vec3 normalFromDensityGradient(vec3 w, vec3 bmin, vec3 bmax, uint res) {
    vec3 extent = max(bmax - bmin, vec3(1e-6));
    vec3 cellSize = extent / max(vec3(1.0), vec3(float(res - 1u)));
    vec3 g = worldToGrid(w, bmin, bmax, res);
    // Use a wider stencil (1.5 cells) for smoother gradient normals,
    // reducing the chunky marching-cubes surface artifacts.
    float h = 3.0;
    float dx = sampleDensityLinear(g + vec3(h, 0.0, 0.0), res) - sampleDensityLinear(g - vec3(h, 0.0, 0.0), res);
    float dy = sampleDensityLinear(g + vec3(0.0, h, 0.0), res) - sampleDensityLinear(g - vec3(0.0, h, 0.0), res);
    float dz = sampleDensityLinear(g + vec3(0.0, 0.0, h), res) - sampleDensityLinear(g - vec3(0.0, 0.0, h), res);
    vec3 grad = vec3(dx, dy, dz) * (0.5 / (h * max(cellSize, vec3(1e-6))));
    float l2 = dot(grad, grad);
    if (l2 < 1e-12) {
        return vec3(0.0, 1.0, 0.0);
    }
    return -normalize(grad);
}

vec3 normalFromDensityGradientCheap(vec3 w, vec3 bmin, vec3 bmax, uint res) {
    vec3 g = worldToGrid(w, bmin, bmax, res);
    ivec3 base = ivec3(round(g));
    float dx = sampleDensity(clampCoord(base + ivec3(1, 0, 0), res), res) - sampleDensity(clampCoord(base - ivec3(1, 0, 0), res), res);
    float dy = sampleDensity(clampCoord(base + ivec3(0, 1, 0), res), res) - sampleDensity(clampCoord(base - ivec3(0, 1, 0), res), res);
    float dz = sampleDensity(clampCoord(base + ivec3(0, 0, 1), res), res) - sampleDensity(clampCoord(base - ivec3(0, 0, 1), res), res);
    vec3 grad = vec3(dx, dy, dz);
    float l2 = dot(grad, grad);
    if (l2 < 1e-12) {
        return vec3(0.0, 1.0, 0.0);
    }
    return -normalize(grad);
}

vec3 gridToWorld(uvec3 g, vec3 bmin, vec3 cellSize) {
    return bmin + vec3(g) * cellSize;
}

vec3 interp(vec3 p0, vec3 p1, float v0, float v1, float iso) {
    float denom = v1 - v0;
    float t = 0.5;
    if (abs(denom) > 1e-8) {
        t = (iso - v0) / denom;
    }
    t = clamp(t, 0.0, 1.0);
    return mix(p0, p1, t);
}

bool intersectTriangle(vec3 ro, vec3 rd, vec3 a, vec3 b, vec3 c, float tMin, float tMax, inout float bestT, inout vec3 bestPos) {
    vec3 e1 = b - a;
    vec3 e2 = c - a;
    vec3 h = cross(rd, e2);
    float det = dot(e1, h);
    if (abs(det) < 1e-10) {
        return false;
    }
    float invDet = 1.0 / det;
    vec3 s = ro - a;
    float u = invDet * dot(s, h);
    if (u < -1e-4 || u > 1.0001) {
        return false;
    }
    vec3 q = cross(s, e1);
    float v = invDet * dot(rd, q);
    if (v < -1e-4 || u + v > 1.0001) {
        return false;
    }
    float t = invDet * dot(e2, q);
    if (t < max(EPS, tMin - 1e-4) || t > tMax + 1e-4) {
        return false;
    }
    if (t < bestT) {
        bestT = t;
        bestPos = ro + rd * t;
        return true;
    }
    return false;
}

void testTetra(vec3 ro, vec3 rd, vec3 p0, vec3 p1, vec3 p2, vec3 p3, float v0, float v1, float v2, float v3, float iso, float tMin, float tMax, inout float bestT, inout vec3 bestPos) {
    bool in0 = (v0 >= iso);
    bool in1 = (v1 >= iso);
    bool in2 = (v2 >= iso);
    bool in3 = (v3 >= iso);

    int insideIdx[4];
    int outsideIdx[4];
    int insideCount = 0;
    int outsideCount = 0;

    if (in0) insideIdx[insideCount++] = 0; else outsideIdx[outsideCount++] = 0;
    if (in1) insideIdx[insideCount++] = 1; else outsideIdx[outsideCount++] = 1;
    if (in2) insideIdx[insideCount++] = 2; else outsideIdx[outsideCount++] = 2;
    if (in3) insideIdx[insideCount++] = 3; else outsideIdx[outsideCount++] = 3;

    if (insideCount == 0 || insideCount == 4) {
        return;
    }

    vec3 pIn[4] = vec3[4](p0, p1, p2, p3);
    float vIn[4] = float[4](v0, v1, v2, v3);

    if (insideCount == 1) {
        int a = insideIdx[0];
        int b = outsideIdx[0];
        int c = outsideIdx[1];
        int d = outsideIdx[2];
        vec3 pA = interp(pIn[a], pIn[b], vIn[a], vIn[b], iso);
        vec3 pB = interp(pIn[a], pIn[c], vIn[a], vIn[c], iso);
        vec3 pC = interp(pIn[a], pIn[d], vIn[a], vIn[d], iso);
        intersectTriangle(ro, rd, pA, pB, pC, tMin, tMax, bestT, bestPos);
        return;
    }

    if (insideCount == 3) {
        int a = outsideIdx[0];
        int b = insideIdx[0];
        int c = insideIdx[1];
        int d = insideIdx[2];
        vec3 pA = interp(pIn[a], pIn[b], vIn[a], vIn[b], iso);
        vec3 pB = interp(pIn[a], pIn[c], vIn[a], vIn[c], iso);
        vec3 pC = interp(pIn[a], pIn[d], vIn[a], vIn[d], iso);
        intersectTriangle(ro, rd, pA, pC, pB, tMin, tMax, bestT, bestPos);
        return;
    }

    if (insideCount == 2) {
        int a = insideIdx[0];
        int b = insideIdx[1];
        int c = outsideIdx[0];
        int d = outsideIdx[1];
        vec3 pAC = interp(pIn[a], pIn[c], vIn[a], vIn[c], iso);
        vec3 pAD = interp(pIn[a], pIn[d], vIn[a], vIn[d], iso);
        vec3 pBC = interp(pIn[b], pIn[c], vIn[b], vIn[c], iso);
        vec3 pBD = interp(pIn[b], pIn[d], vIn[b], vIn[d], iso);
        intersectTriangle(ro, rd, pAC, pAD, pBD, tMin, tMax, bestT, bestPos);
        intersectTriangle(ro, rd, pAC, pBD, pBC, tMin, tMax, bestT, bestPos);
    }
}

bool intersectAabb(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, out float tEnter, out float tExit) {
    vec3 dir = rd;
    if (abs(dir.x) < 1e-6) dir.x = (dir.x >= 0.0) ? 1e-6 : -1e-6;
    if (abs(dir.y) < 1e-6) dir.y = (dir.y >= 0.0) ? 1e-6 : -1e-6;
    if (abs(dir.z) < 1e-6) dir.z = (dir.z >= 0.0) ? 1e-6 : -1e-6;

    vec3 invDir = 1.0 / dir;
    vec3 t0 = (bmin - ro) * invDir;
    vec3 t1 = (bmax - ro) * invDir;
    vec3 tsmaller = min(t0, t1);
    vec3 tbigger = max(t0, t1);
    tEnter = max(max(tsmaller.x, tsmaller.y), tsmaller.z);
    tExit = min(min(tbigger.x, tbigger.y), tbigger.z);
    return tExit >= max(tEnter, 0.0);
}

bool intersectCellSurface(vec3 ro, vec3 rd, uvec3 cell, vec3 bmin, vec3 cellSize, uint res, float iso, float tMin, float tMax, inout float bestT, inout vec3 bestPos) {
    uvec3 c0 = cell;
    uvec3 c1 = cell + uvec3(1u, 0u, 0u);
    uvec3 c2 = cell + uvec3(1u, 1u, 0u);
    uvec3 c3 = cell + uvec3(0u, 1u, 0u);
    uvec3 c4 = cell + uvec3(0u, 0u, 1u);
    uvec3 c5 = cell + uvec3(1u, 0u, 1u);
    uvec3 c6 = cell + uvec3(1u, 1u, 1u);
    uvec3 c7 = cell + uvec3(0u, 1u, 1u);

    float v0 = sampleDensity(c0, res);
    float v1 = sampleDensity(c1, res);
    float v2 = sampleDensity(c2, res);
    float v3 = sampleDensity(c3, res);
    float v4 = sampleDensity(c4, res);
    float v5 = sampleDensity(c5, res);
    float v6 = sampleDensity(c6, res);
    float v7 = sampleDensity(c7, res);

    float dmin = min(min(min(v0, v1), min(v2, v3)), min(min(v4, v5), min(v6, v7)));
    float dmax = max(max(max(v0, v1), max(v2, v3)), max(max(v4, v5), max(v6, v7)));
    if (dmax < iso || dmin >= iso) {
        return false;
    }

    vec3 p0 = gridToWorld(c0, bmin, cellSize);
    vec3 p1 = gridToWorld(c1, bmin, cellSize);
    vec3 p2 = gridToWorld(c2, bmin, cellSize);
    vec3 p3 = gridToWorld(c3, bmin, cellSize);
    vec3 p4 = gridToWorld(c4, bmin, cellSize);
    vec3 p5 = gridToWorld(c5, bmin, cellSize);
    vec3 p6 = gridToWorld(c6, bmin, cellSize);
    vec3 p7 = gridToWorld(c7, bmin, cellSize);

    float prev = bestT;
    testTetra(ro, rd, p0, p5, p1, p6, v0, v5, v1, v6, iso, tMin, tMax, bestT, bestPos);
    testTetra(ro, rd, p0, p1, p2, p6, v0, v1, v2, v6, iso, tMin, tMax, bestT, bestPos);
    testTetra(ro, rd, p0, p2, p3, p6, v0, v2, v3, v6, iso, tMin, tMax, bestT, bestPos);
    testTetra(ro, rd, p0, p3, p7, p6, v0, v3, v7, v6, iso, tMin, tMax, bestT, bestPos);
    testTetra(ro, rd, p0, p7, p4, p6, v0, v7, v4, v6, iso, tMin, tMax, bestT, bestPos);
    testTetra(ro, rd, p0, p4, p5, p6, v0, v4, v5, v6, iso, tMin, tMax, bestT, bestPos);
    return bestT < prev;
}

bool traceGrid(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, uint res, float iso, uint quality, bool needNormal, out float hitT, out vec3 hitPos, out vec3 hitNormal) {
    hitT = BIG_T;
    hitPos = vec3(0.0);
    hitNormal = vec3(0.0, 1.0, 0.0);

    if (res < 2u) {
        return false;
    }

    float tEnter;
    float tExit;
    if (!intersectAabb(ro, rd, bmin, bmax, tEnter, tExit)) {
        return false;
    }

    tEnter = max(tEnter, 0.0);
    vec3 extent = max(bmax - bmin, vec3(1e-6));
    vec3 cellSize = extent / max(vec3(1.0), vec3(float(res - 1u)));
    vec3 startPos = ro + rd * (tEnter + 1e-4);
    vec3 cellF = clamp((startPos - bmin) / cellSize, vec3(0.0), vec3(float(res - 2u)));
    ivec3 cell = clamp(ivec3(floor(cellF)), ivec3(0), ivec3(int(res) - 2));

    ivec3 step = ivec3(
        rd.x > 0.0 ? 1 : (rd.x < 0.0 ? -1 : 0),
        rd.y > 0.0 ? 1 : (rd.y < 0.0 ? -1 : 0),
        rd.z > 0.0 ? 1 : (rd.z < 0.0 ? -1 : 0));

    vec3 tMax = vec3(BIG_T);
    vec3 tDelta = vec3(BIG_T);

    if (step.x != 0) {
        float nextX = bmin.x + float(step.x > 0 ? cell.x + 1 : cell.x) * cellSize.x;
        tMax.x = (nextX - ro.x) / rd.x;
        tDelta.x = cellSize.x / abs(rd.x);
    }
    if (step.y != 0) {
        float nextY = bmin.y + float(step.y > 0 ? cell.y + 1 : cell.y) * cellSize.y;
        tMax.y = (nextY - ro.y) / rd.y;
        tDelta.y = cellSize.y / abs(rd.y);
    }
    if (step.z != 0) {
        float nextZ = bmin.z + float(step.z > 0 ? cell.z + 1 : cell.z) * cellSize.z;
        tMax.z = (nextZ - ro.z) / rd.z;
        tDelta.z = cellSize.z / abs(rd.z);
    }

    float cellTMin = tEnter;
    uint stepScale = (quality == 2u) ? 2u : 3u;
    int maxSteps = int(max(8u, stepScale * res));
    for (int i = 0; i < maxSteps; ++i) {
        if (cell.x < 0 || cell.y < 0 || cell.z < 0 || cell.x >= int(res - 1u) || cell.y >= int(res - 1u) || cell.z >= int(res - 1u)) {
            break;
        }

        float nextT = min(tMax.x, min(tMax.y, tMax.z));
        float cellTMax = min(tExit, nextT);
        float bestT = BIG_T;
        vec3 bestPos = vec3(0.0);
        if (intersectCellSurface(ro, rd, uvec3(cell), bmin, cellSize, res, iso, cellTMin, cellTMax, bestT, bestPos)) {
            hitT = bestT;
            hitPos = bestPos;
            if (needNormal) {
                hitNormal = normalFromDensityGradient(bestPos, bmin, bmax, res);
                if (dot(hitNormal, rd) > 0.0) {
                    hitNormal = -hitNormal;
                }
            }
            return true;
        }

        float tieEps = max(1e-6, 1e-6 * max(1.0, abs(nextT)));
        if (abs(tMax.x - nextT) <= tieEps) {
            cell.x += step.x;
            tMax.x += tDelta.x;
        }
        if (abs(tMax.y - nextT) <= tieEps) {
            cell.y += step.y;
            tMax.y += tDelta.y;
        }
        if (abs(tMax.z - nextT) <= tieEps) {
            cell.z += step.z;
            tMax.z += tDelta.z;
        }
        cellTMin = nextT;

        if (cellTMin > tExit) {
            break;
        }
    }

    return false;
}

vec3 reconstructWorld(vec2 uv, float depth01) {
    vec4 clip = vec4(uv * 2.0 - 1.0, depth01, 1.0);
    vec4 view = ubo.projInverse * clip;
    view /= max(abs(view.w), 1e-6);
    vec4 world = ubo.viewInverse * vec4(view.xyz, 1.0);
    return world.xyz / max(abs(world.w), 1e-6);
}

vec3 cameraRayDir(vec2 uv) {
    vec4 clip = vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 view = ubo.projInverse * clip;
    view /= max(abs(view.w), 1e-6);
    vec4 world = ubo.viewInverse * vec4(view.xyz, 1.0);
    return normalize(world.xyz / max(abs(world.w), 1e-6) - ubo.cameraPos.xyz);
}

bool traceVisibleSurface(vec2 uv, vec3 bmin, vec3 bmax, uint res, float iso, uint quality, bool needNormal, out float hitT, out vec3 hitPos, out vec3 hitNormal) {
    vec3 ro = ubo.cameraPos.xyz;
    vec3 rd = cameraRayDir(uv);

    float sceneDepth01 = texture(sceneDepth, clamp(uv, vec2(0.001), vec2(0.999))).r;
    float sceneT = BIG_T;
    if (sceneDepth01 < 0.99999) {
        vec3 scenePos = reconstructWorld(uv, sceneDepth01);
        sceneT = dot(scenePos - ro, rd);
        float aabbEnter;
        float aabbExit;
        if (sceneT > 0.0 && intersectAabb(ro, rd, bmin, bmax, aabbEnter, aabbExit) && sceneT < max(aabbEnter, 0.0) - 0.002) {
            return false;
        }
    }

    if (!traceGrid(ro, rd, bmin, bmax, res, iso, quality, needNormal, hitT, hitPos, hitNormal)) {
        return false;
    }

    if (sceneT < BIG_T) {
        if (sceneT > 0.0 && hitT > sceneT - 0.002) {
            return false;
        }
    }

    return true;
}

float estimateEdgeCoverage(vec2 uv, vec3 bmin, vec3 bmax, uint res, float iso) {
    vec2 invSize = 1.0 / max(vec2(textureSize(sceneDepth, 0)), vec2(1.0));
    float hits = 1.0;

    for (int i = 0; i < 4; ++i) {
        vec2 sampleUv = clamp(uv + EDGE_AA_OFFSETS[i] * invSize, vec2(0.001), vec2(0.999));
        float sampleHitT;
        vec3 sampleHitPos;
        vec3 sampleHitNormal;
        if (traceVisibleSurface(sampleUv, bmin, bmax, res, iso, 0u, false, sampleHitT, sampleHitPos, sampleHitNormal)) {
            hits += 1.0;
        }
    }

    return hits / 5.0;
}

vec3 sampleSceneColorBlur(vec2 uv, float radiusPx) {
    ivec2 sizeI = textureSize(sceneColor, 0);
    vec2 invSize = 1.0 / max(vec2(sizeI), vec2(1.0));
    vec2 u = clamp(uv, vec2(0.0), vec2(1.0));
    vec2 o = invSize * max(radiusPx, 0.0);
    vec3 c = texture(sceneColor, u).rgb * 0.36;
    c += texture(sceneColor, clamp(u + vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(u - vec2(o.x, 0.0), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(u + vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.16;
    c += texture(sceneColor, clamp(u - vec2(0.0, o.y), vec2(0.0), vec2(1.0))).rgb * 0.16;
    return c;
}

vec3 sampleSceneTransmission(vec2 uv, vec3 hitPos, vec3 N, float cosI, float internalPath, vec3 fallbackColor) {
    vec2 invSize = 1.0 / max(vec2(textureSize(sceneColor, 0)), vec2(1.0));
    vec3 camRight = normalize(ubo.viewInverse[0].xyz);
    vec3 camUp = normalize(ubo.viewInverse[1].xyz);
    vec2 normalScreen = vec2(dot(N, camRight), -dot(N, camUp));
    float distortPx = clamp(internalPath * 80.0, 1.0, 18.0) * mix(0.45, 1.0, 1.0 - cosI);
    vec2 refractUv = clamp(uv + normalScreen * invSize * distortPx, vec2(0.001), vec2(0.999));
    float hitDist = length(hitPos - ubo.cameraPos.xyz);

    float refractDepth = texture(sceneDepth, refractUv).r;
    if (refractDepth < 0.99999) {
        vec3 scenePos = reconstructWorld(refractUv, refractDepth);
        if (length(scenePos - ubo.cameraPos.xyz) > hitDist + 0.002) {
            return sampleSceneColorBlur(refractUv, mix(0.25, 1.6, sat(internalPath * 4.0)));
        }
    }

    float centerDepth = texture(sceneDepth, uv).r;
    if (centerDepth < 0.99999) {
        vec3 scenePos = reconstructWorld(uv, centerDepth);
        if (length(scenePos - ubo.cameraPos.xyz) > hitDist + 0.002) {
            return sampleSceneColorBlur(uv, mix(0.15, 1.2, sat(internalPath * 4.0)));
        }
    }

    return fallbackColor;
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

// FluidX3D-style equirectangular panorama sampling (direction -> UV).
vec2 panoramaUv(vec3 dirWorld) {
    const float pi = 3.14159265358979323846;
    const float invPi = 1.0 / pi;
    const float invTau = 0.5 / pi;
    vec3 d = normalize(vec3(dirWorld.x, dirWorld.z, dirWorld.y));
    float u = atan(d.x, d.y) * invTau + 0.5;
    float v = 0.5 - asin(clamp(d.z, -1.0, 1.0)) * invPi;
    u -= floor(u);
    v = clamp(v, 0.0, 1.0);
    return vec2(u, v);
}

vec3 sampleEnvironment(vec3 dir) {
    // When a panorama is bound (paramsU.y == 1), sample it directly with
    // equirectangular UV — this gives the exact same image as the visible
    // skybox background, which is the FluidX3D approach.
    if (ubo.paramsU.y == 1u) {
        return textureLod(panoramaMap, panoramaUv(dir), 0.0).rgb;
    }
    // Fallback: sample cubemap.
    vec3 env = texture(environmentMap, normalize(dir)).rgb;
    float envEnergy = max(env.r, max(env.g, env.b));
    if (envEnergy < 0.005) {
        return skyColor(dir);
    }
    return env;
}

vec3 sampleEnvironmentLod(vec3 dir, float lod) {
    if (ubo.paramsU.y == 1u) {
        return textureLod(panoramaMap, panoramaUv(dir), lod).rgb;
    }
    vec3 env = textureLod(environmentMap, normalize(dir), lod).rgb;
    float envEnergy = max(env.r, max(env.g, env.b));
    if (envEnergy < 0.005) {
        return skyColor(dir);
    }
    return env;
}

float estimateThickness(vec3 hitPos, vec3 refracted, vec3 bmin, vec3 bmax, uint res, float iso) {
    vec3 extent = max(bmax - bmin, vec3(1e-6));
    vec3 cellSize = extent / max(vec3(1.0), vec3(float(res - 1u)));
    float startOffset = max(0.003, length(cellSize) * 0.85);

    float exitT;
    vec3 exitPos;
    vec3 exitNormal;
    if (traceGrid(hitPos + refracted * startOffset, refracted, bmin, bmax, res, iso, 0u, false, exitT, exitPos, exitNormal)) {
        return max(0.03, exitT);
    }

    float tEnter;
    float tExit;
    if (intersectAabb(hitPos + refracted * 0.002, refracted, bmin, bmax, tEnter, tExit)) {
        return max(0.03, tExit);
    }

    return 0.12;
}

// FluidX3D-aligned raytraced marching-cubes shading.
// Structure mirrors FluidX3D's raytrace_phi() + last_ray():
//   1. Primary ray hits the iso-surface -> gradient normal.
//   2. Reflection ray -> sample skybox/environment.
//   3. Refraction ray enters fluid, traces the scalar field a second time to find
//      the exit surface, refracts out, and samples skybox/environment.
//   4. Beer-Lambert absorption along the internal path length.
//   5. FluidX3D Fresnel: wr = (2 * acos(|cos|) / pi)^6 -> ~0 at normal, ~1 at grazing.
//   6. Clean mix: final = mix( mix(absorption, skyTrans, transmissivity), skyRefl, reflectivity ).
void main() {
    vec3 bmin = min(ubo.boundsMin.xyz, ubo.boundsMax.xyz);
    vec3 bmax = max(ubo.boundsMin.xyz, ubo.boundsMax.xyz);
    uint res = ubo.paramsU.x;
    uint quality = min(ubo.paramsU.z, 2u);
    float iso = ubo.paramsF.x;
    float ior = max(1.01, ubo.paramsF.z);
    float attenuation = max(0.0, ubo.paramsF.w);

    vec2 uv = clamp(fragTexCoord, vec2(0.001), vec2(0.999));
    vec3 ro = ubo.cameraPos.xyz;
    vec3 rd = cameraRayDir(uv);

    // Primary hit on the fluid iso-surface.
    float hitT;
    vec3 hitPos;
    vec3 hitNormal;
    if (!traceVisibleSurface(uv, bmin, bmax, res, iso, quality, true, hitT, hitPos, hitNormal)) {
        outColor = vec4(0.0);
        return;
    }

    vec3 N = normalize(hitNormal);
    if (dot(N, rd) > 0.0) {
        N = -N;
    }
    float cosI = sat(-dot(rd, N));

    // FluidX3D Fresnel curve (2*acos/pi)^6 plus a physical F0 baseline for water
    // (F0 ~= 0.02). Without the baseline, top-down views get zero reflection and
    // look dead; real water always has a subtle specular layer even from above.
    float F0 = 0.02;
    float ang = 2.0 * acos(clamp(cosI, 0.0, 0.99999)) / 3.14159265358979;
    float reflectivity = clamp(F0 + (1.0 - F0) * pow(ang, 6.0), 0.0, 1.0);

    // Reflection ray (into the air side) and primary refraction ray (into the fluid).
    vec3 reflectDir = reflect(rd, N);
    vec3 refractDir = refract(rd, N, 1.0 / ior);

    vec3 transmitDir;
    float internalPath = 0.0;

    if (dot(refractDir, refractDir) < 1e-6) {
        // Total internal reflection at entry -> all light reflects.
        transmitDir = reflectDir;
        reflectivity = 1.0;
    } else {
        refractDir = normalize(refractDir);

        // Trace the refracted ray a second time through the scalar field to
        // find where it exits the fluid volume.
        vec3 extent = max(bmax - bmin, vec3(1e-6));
        vec3 cellSize = extent / max(vec3(1.0), vec3(float(res - 1u)));
        float cellDiag = length(cellSize);
        // Move a full cell past the entry surface to avoid re-detecting the
        // entry triangle due to floating-point precision.
        float startOffset = max(0.003, cellDiag * 1.5);
        vec3 internalStart = hitPos + refractDir * startOffset;

        // Minimum distance a traceGrid exit must travel to be considered real.
        // Anything closer is presumed to be numerical re-detection of the
        // entry triangle (a spurious hit) and is rejected in favour of the
        // AABB fallback.
        float minExitT = max(cellDiag * 1.5, 0.01);

        // Always compute the AABB fallback up front — internalStart is inside
        // the AABB so this is guaranteed to succeed and provides a sane upper
        // bound for the internal path.
        float tEnterAabb;
        float tExitAabb;
        bool aabbOk = intersectAabb(internalStart, refractDir, bmin, bmax, tEnterAabb, tExitAabb);
        float aabbPath = aabbOk ? max(tExitAabb, 0.0) : 0.0;

        float exitT;
        vec3 exitPos;
        vec3 exitN;
        bool gridExit = false;
        if (quality == 0u) {
            gridExit = traceGrid(internalStart, refractDir, bmin, bmax, res, iso, 0u, true, exitT, exitPos, exitN);
        }

        if (gridExit && exitT > minExitT) {
            // Trust the iso-surface exit.
            internalPath = exitT + startOffset;
            vec3 eN = normalize(exitN);
            vec3 outDir = refract(refractDir, eN, ior);
            if (dot(outDir, outDir) < 1e-6) {
                transmitDir = reflect(refractDir, eN);
            } else {
                transmitDir = normalize(outDir);
            }
        } else if (aabbOk) {
            // Either traceGrid failed (fluid fills the AABB) or the returned
            // exitT was implausibly small (numerical re-detection of the entry
            // triangle). Use the AABB exit distance as the path length and
            // compute the exit refraction from the AABB face normal.
            internalPath = aabbPath + startOffset;
            vec3 exitPt = internalStart + refractDir * aabbPath;
            vec3 center = 0.5 * (bmin + bmax);
            vec3 halfExt = 0.5 * (bmax - bmin);
            vec3 rel = (exitPt - center) / max(halfExt, vec3(1e-6));
            vec3 absRel = abs(rel);
            vec3 faceN = vec3(0.0);
            if (absRel.x >= absRel.y && absRel.x >= absRel.z) {
                faceN = vec3(sign(rel.x), 0.0, 0.0);
            } else if (absRel.y >= absRel.x && absRel.y >= absRel.z) {
                faceN = vec3(0.0, sign(rel.y), 0.0);
            } else {
                faceN = vec3(0.0, 0.0, sign(rel.z));
            }
            if (dot(faceN, refractDir) > 0.0) faceN = -faceN;
            vec3 outDir = refract(refractDir, faceN, ior);
            if (dot(outDir, outDir) > 1e-6) {
                transmitDir = normalize(outDir);
            } else {
                transmitDir = rd;
            }
        } else {
            // Shouldn't happen, but safe fallback.
            transmitDir = rd;
            internalPath = 0.0;
        }
    }

    // Per-channel Beer-Lambert so the fluid reads as a glassy blue-cyan body
    // rather than a single flat absorption colour.
    //  - Red channel absorbs quickly  -> warm light is removed first.
    //  - Green channel absorbs a bit  -> gives the subtle cyan cast.
    //  - Blue channel barely absorbs  -> sky / background stays visible through
    //    thin parts, which makes it read as glass instead of opaque paint.
    // The `attenuation` uniform (paramsF.w) still controls overall strength so
    // the UI slider keeps working.
    vec3 sigma = vec3(1.65, 0.68, 0.20);
    vec3 transmittance = exp(-attenuation * sigma * internalPath);

    // Deep-fluid colour the transmitted ray converges to at long paths.
    // Blue dominates, with a small green lift for a faint cyan hint.
    vec3 absorptionColor = vec3(0.07, 0.34, 0.67);

    // Pure ray-traced environment sampling for both rays, FluidX3D style.
    vec3 skyRefl = sampleEnvironmentLod(reflectDir, mix(2.0, 3.5, 1.0 - cosI));
    vec3 skyTrans = sampleSceneTransmission(uv, hitPos, N, cosI, internalPath, sampleEnvironment(transmitDir));
    vec3 skyReflExcess = max(skyRefl - vec3(0.72), vec3(0.0));
    skyRefl = min(skyRefl, vec3(0.72) + skyReflExcess / (vec3(1.0) + skyReflExcess * 1.8));

    // Per-channel mix: at short paths `transmittance` is ~vec3(1) so we see
    // the sky behind the fluid directly (glass). At long paths it decays and
    // we fall off toward `absorptionColor`, giving the deep blue-cyan body.
    vec3 transmission = mix(absorptionColor, skyTrans, transmittance);
    vec3 color = mix(transmission, skyRefl, reflectivity);

    float mainLightIntensity = min(max(ubo.mainLightDirAndIntensity.w, 0.0), 4.0);
    if (mainLightIntensity > 1e-6) {
        vec3 V = -rd;
        vec3 L = normalize(ubo.mainLightDirAndIntensity.xyz);
        float NoV = max(cosI, 0.0);
        float NoL = max(dot(N, L), 0.0);
        if (NoV > 0.0 && NoL > 0.0) {
            vec3 H = normalize(V + L);
            float NoH = max(dot(N, H), 0.0);
            float VoH = max(dot(V, H), 0.0);
            float roughness = mix(0.32, 0.46, 1.0 - NoV);
            vec3 Fsun = fresnelSchlick(VoH, vec3(F0));
            float D = distributionGGX(NoH, roughness);
            float G = geometrySmith(NoV, NoL, roughness);
            vec3 sunSpec = (D * G * Fsun / max(4.0 * NoV * NoL, 1e-4))
                * ubo.mainLightColor.rgb * mainLightIntensity * NoL * 0.18;
            sunSpec = sunSpec / (vec3(1.0) + sunSpec);
            color += sunSpec;
        }
    }

    // Silhouette AA only; interior stays fully opaque since reflect+transmit already
    // include the environment through the fluid.
    float aaWidth = max(fwidth(cosI) * 2.6, 0.028);
    float silhouetteCoverage = smoothstep(0.0, aaWidth, cosI + aaWidth * 0.18);
    float silhouetteMid = 1.0 - abs(silhouetteCoverage * 2.0 - 1.0);
    float edgeAAStrength = (1.0 - smoothstep(0.10, 0.24, cosI)) * smoothstep(0.08, 0.42, silhouetteMid);
    float subpixelCoverage = 1.0;
    if (quality == 0u && edgeAAStrength > 0.06) {
        subpixelCoverage = estimateEdgeCoverage(uv, bmin, bmax, res, iso);
        subpixelCoverage = mix(1.0, subpixelCoverage, edgeAAStrength);
    }

    float alpha = clamp(ubo.color.a * silhouetteCoverage * subpixelCoverage, 0.0, 1.0);
    outColor = vec4(color, alpha);
}
