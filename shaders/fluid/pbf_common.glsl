#ifndef PBF_COMMON_GLSL
#define PBF_COMMON_GLSL

const float PI = 3.14159265358979323846;
const float GRID_CELL_SIZE = 0.032;
const float GRID_BOUNDARY_MIN = -0.1;
const uint NEIGHBOR_CELLS_3D = 27u;
const uint MAX_NEIGHBORS_PER_PARTICLE = 70u;

struct Particle {
    vec4 Location;      // xyz = position, w = lambda
    vec4 Velocity;      // xyz = velocity, w = density
    vec4 DeltaLocation; // xyz = delta pos
    vec4 TmpVelocity;   // xyz = cached velocity
};

layout(binding = 0) uniform SimulationUBO {
    float dt;
    float accumulated_t;
    float restDensity;
    float sphRadius;

    float coffPoly6;
    float coffSpiky;
    float coffGradSpiky;

    float scorrK;
    float scorrN;
    float scorrQ;

    uint maxNgbrs;
    float spaceSize;
    uint gridCount;
    uint numFluidParticles;
    uint numParticles;
    uint maxParticles;

    vec3 gravity;
    float pad0;

    vec4 emitterParams;
    uvec4 emitterSpawn;

    vec4 emitterPos;
    vec4 emitterDir;

    uvec4 foamSpawn;
    vec4 foamParams0;
    vec4 foamParams1;

    uint enableSurfaceTension;
    float surfaceTensionCoefficient;
    float surfaceTensionThreshold;
    float padSurfaceTension0;

    uint enableAnisotropicKernel;
    float anisotropicBaseRadiusScale;
    float anisotropicMaxRatio;
    float anisotropicMinScale;

    float anisotropicMaxScale;
    float anisotropicNeighborThreshold;
    float padAnisotropic0;
    float padAnisotropic1;

    uint numSdfColliders;
    uint padSdf0;
    uint padSdf1;
    uint padSdf2;

    uvec4 sdfCouplingFlags;
    vec4 sdfCouplingParams;

    uvec4 triangleColliderFlags;
    vec4 triangleColliderParams;

    uvec4 triangleCouplingFlags;
    vec4 triangleCouplingParams;
};

struct FoamParticle {
    vec4 Location;
    vec4 Velocity;
};

layout(binding = 1) buffer ParticleSSBOIn {
    Particle particlesIn[];
};

layout(binding = 2) buffer ParticleSSBOOut {
    Particle particlesOut[];
};

layout(binding = 3) uniform BoxInfo {
    vec2 boxClampX;
    vec2 boxClampY;
    vec2 boxClampZ;

    vec2 clampX_still;
    vec2 clampY_still;
    vec2 clampZ_still;

    vec4 innerBoundsCenterRadius;
    uvec4 innerBoundsParams;
};

layout(binding = 4) buffer CellInfoBuffer {
    uint cellInfo[];
};

layout(binding = 5) buffer NeighborCountBuffer {
    uint neighborCount[];
};

layout(binding = 6) buffer NeighborCpyCountBuffer {
    uint neighborCpyCount[];
};

layout(binding = 7) buffer ParticleInCellBuffer {
    uint particleInCell[];
};

layout(binding = 8) buffer CellOffsetBuffer {
    uint cellOffset[];
};

layout(binding = 9) buffer SortedParticleIndices {
    uint sortedParticleIndices[];
};

layout(binding = 10) buffer FoamSSBOIn {
    FoamParticle foamIn[];
};

layout(binding = 11) buffer FoamSSBOOut {
    FoamParticle foamOut[];
};

layout(binding = 12) buffer FoamDrawArgsBuffer {
    uint vertexCount;
    uint instanceCount;
    uint firstVertex;
    uint firstInstance;
    uint aliveCount;
    uint maxCount;
} foamArgs;

#ifdef ENABLE_WCSPH

layout(binding = 16) buffer WCSPHPressureBuffer {
    float wcsphPressure[];
};

layout(binding = 18) buffer WCSPHExternalForceBuffer {
    vec4 wcsphExternalForce[];
};

layout(binding = 22) uniform WCSPHParamsUBO {
    vec4 wcsphParams;
};

#endif

layout(push_constant) uniform PushConstants {
    int layer_num;
} push_constant;

uint safePrevCellOffset(uint cellIndex) {
    return (cellIndex == 0u) ? 0u : cellOffset[cellIndex - 1u];
}

uint safeCellStart(uint cellIndex) {
    return min(safePrevCellOffset(cellIndex), numParticles);
}

uint safeCellEnd(uint cellIndex) {
    uint start = safeCellStart(cellIndex);
    uint end = start + neighborCpyCount[cellIndex];
    return min(end, numParticles);
}

float W_Poly6(vec3 r, float h) {
    float radiusSq = dot(r, r);
    float hSq = h * h;
    if (radiusSq >= hSq) return 0.0;
    float q = 1.0 - radiusSq / hSq;
    return coffPoly6 * q * q * q;
}

vec3 Grad_W_Spiky(vec3 r, float h) {
    float radiusSq = dot(r, r);
    float hSq = h * h;
    if (radiusSq >= hSq) return vec3(0.0);

    float radius = sqrt(radiusSq);
    float minRadius = max(1e-6, 0.01 * h);
    radius = max(radius, minRadius);

    float q = 1.0 - radius / h;
    float gradMag = coffGradSpiky * q * q / radius;
    return gradMag * r;
}

#ifdef ENABLE_WCSPH

float nearDensityKernel(float r, float h) {
    if (r >= h) return 0.0;
    float d = h - r;
    float h2 = h * h;
    float h3 = h2 * h;
    float h6 = h3 * h3;
    float scale = 15.0 / (PI * h6);
    return scale * d * d * d;
}

float spikyGradMag(float r, float h) {
    if (r >= h) return 0.0;
    float d = h - r;
    float h2 = h * h;
    float h3 = h2 * h;
    float h6 = h3 * h3;
    float scale = 45.0 / (PI * h6);
    return scale * d * d;
}

float nearSpikyGradMag(float r, float h) {
    if (r >= h) return 0.0;
    float d = h - r;
    float h2 = h * h;
    float h3 = h2 * h;
    float h5 = h2 * h3;
    float scale = 45.0 / (PI * h5);
    return scale * d * d;
}

float viscosityLaplacian(float r, float h) {
    if (r >= h) return 0.0;
    float d = h - r;
    float h2 = h * h;
    float h3 = h2 * h;
    float h6 = h3 * h3;
    float scale = 45.0 / (PI * h6);
    return scale * d;
}

#endif

float W_Cubic(vec3 r, float h, float k) {
    float rl = length(r);
    float q = rl / h;
    if (q > 1.0) return 0.0;
    if (q <= 0.5) {
        float q2 = q * q;
        float q3 = q2 * q;
        return k * (6.0 * q3 - 6.0 * q2 + 1.0);
    }
    float factor = 1.0 - q;
    return k * (2.0 * factor * factor * factor);
}

float W_Cubic(vec3 r, float h) {
    float h3 = h * h * h;
    float k = 8.0 / (PI * h3);
    return W_Cubic(r, h, k);
}

vec3 Grad_W_Cubic(vec3 r, float h, float l) {
    float rl = length(r);
    float q = rl / h;
    if (rl <= 1.0e-9 || q > 1.0) return vec3(0.0);
    vec3 gradq = r * (1.0 / (rl * h));
    if (q <= 0.5) {
        return l * q * (3.0 * q - 2.0) * gradq;
    }
    float factor = 1.0 - q;
    return l * (-factor * factor) * gradq;
}

vec3 Grad_W_Cubic(vec3 r, float h) {
    float h3 = h * h * h;
    float l = 48.0 / (PI * h3);
    return Grad_W_Cubic(r, h, l);
}

vec3 applyInnerBoundsClamp(vec3 p, float particleRadius) {
    uint innerType = innerBoundsParams.x;
    uint innerAxis = innerBoundsParams.y;
    float r = innerBoundsCenterRadius.w;
    if (innerType == 0u || r <= 0.0) {
        return p;
    }

    vec3 c = innerBoundsCenterRadius.xyz;
    float maxR = max(0.0, r - particleRadius);
    if (maxR <= 0.0) {
        return c;
    }

    vec3 d = p - c;
    if (innerType == 1u) {
        float l2 = dot(d, d);
        float maxR2 = maxR * maxR;
        if (l2 > maxR2 && l2 > 1e-12) {
            p = c + d * (maxR * inversesqrt(l2));
        }
        return p;
    }

    if (innerType == 2u) {
        vec2 dv;
        if (innerAxis == 0u) dv = d.yz;
        else if (innerAxis == 1u) dv = d.xz;
        else dv = d.xy;

        float l2 = dot(dv, dv);
        float maxR2 = maxR * maxR;
        if (l2 > maxR2 && l2 > 1e-12) {
            vec2 v = dv * (maxR * inversesqrt(l2));
            if (innerAxis == 0u) d.yz = v;
            else if (innerAxis == 1u) d.xz = v;
            else d.xy = v;
            p = c + d;
        }
        return p;
    }

    return p;
}

uint FlatCell(vec3 cellPos) {
    uint gridCount1D = uint(spaceSize / GRID_CELL_SIZE) + 8u;
    return uint(cellPos.x) + uint(cellPos.y) * gridCount1D + uint(cellPos.z) * gridCount1D * gridCount1D;
}

const vec3 CELL_OFFSETS[NEIGHBOR_CELLS_3D] = vec3[](
    vec3(-1, -1, -1), vec3(-1, -1,  0), vec3(-1, -1,  1),
    vec3(-1,  0, -1), vec3(-1,  0,  0), vec3(-1,  0,  1),
    vec3(-1,  1, -1), vec3(-1,  1,  0), vec3(-1,  1,  1),
    vec3( 0, -1, -1), vec3( 0, -1,  0), vec3( 0, -1,  1),
    vec3( 0,  0, -1), vec3( 0,  0,  0), vec3( 0,  0,  1),
    vec3( 0,  1, -1), vec3( 0,  1,  0), vec3( 0,  1,  1),
    vec3( 1, -1, -1), vec3( 1, -1,  0), vec3( 1, -1,  1),
    vec3( 1,  0, -1), vec3( 1,  0,  0), vec3( 1,  0,  1),
    vec3( 1,  1, -1), vec3( 1,  1,  0), vec3( 1,  1,  1)
);

#ifdef ENABLE_TRIANGLE_COLLIDERS

struct TriangleCollider {
    vec4 worldMin;
    vec4 worldMax;
    uvec4 misc;
};

layout(binding = 17) buffer TriangleColliderBuffer {
    TriangleCollider triangleColliders[];
};

struct Triangle {
    vec4 a;
    vec4 b;
    vec4 c;
};

layout(binding = 18) buffer TriangleBuffer {
    Triangle triangles[];
};

vec3 triangleNormal(vec3 a, vec3 b, vec3 c) {
    return cross(b - a, c - a);
}

vec3 closestPointOnTriangle(vec3 p, vec3 a, vec3 b, vec3 c) {
    vec3 ab = b - a;
    vec3 ac = c - a;
    vec3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;

    vec3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return b;

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / max(d1 - d3, 1e-12);
        return a + v * ab;
    }

    vec3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) return c;

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / max(d2 - d6, 1e-12);
        return a + w * ac;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-12);
        return b + w * (c - b);
    }

    float denom = 1.0 / max(va + vb + vc, 1e-12);
    float v = vb * denom;
    float w = vc * denom;
    return a + ab * v + ac * w;
}

#endif

#ifdef ENABLE_TRIANGLE_COUPLING

struct TriangleCouplingAccum {
    int linX;
    int linY;
    int linZ;
    int pad0;
    int angX;
    int angY;
    int angZ;
    int pad1;
    int count;
    int pad2;
    int pad3;
    int pad4;
};

layout(binding = 19) buffer TriangleCouplingBuffer {
    TriangleCouplingAccum triangleCoupling[];
};

#endif

#ifdef ENABLE_SDF_COLLIDERS

struct SdfCollider {
    mat4 worldToLocal;
    mat4 localToWorld;
    vec4 worldMin;
    vec4 worldMax;
    vec4 gridMin;
    vec4 cellSize;
    uvec4 resolution;
    uvec4 misc;
};

layout(binding = 14) buffer SdfColliderBuffer {
    SdfCollider sdfColliders[];
};

layout(binding = 15) buffer SdfValuesBuffer {
    float sdfValues[];
};

struct SdfCouplingAccum {
    int linX;
    int linY;
    int linZ;
    int pad0;
    int angX;
    int angY;
    int angZ;
    int pad1;
    int count;
    int pad2;
    int pad3;
    int pad4;
};

layout(binding = 16) buffer SdfCouplingBuffer {
    SdfCouplingAccum sdfCoupling[];
};

uint clampu(uint v, uint a, uint b) {
    return max(a, min(v, b));
}

uint sdfFlattenIndex(uint x, uint y, uint z, uvec3 res) {
    return (z * res.y + y) * res.x + x;
}

float sdfSampleNearest(const SdfCollider c, vec3 pLocal) {
    vec3 cs = max(c.cellSize.xyz, vec3(1e-6));
    vec3 g = (pLocal - c.gridMin.xyz) / cs - vec3(0.5);
    ivec3 ip = ivec3(round(g));
    uvec3 res = c.resolution.xyz;
    uint x = clampu(uint(clamp(ip.x, 0, int(res.x) - 1)), 0u, max(1u, res.x) - 1u);
    uint y = clampu(uint(clamp(ip.y, 0, int(res.y) - 1)), 0u, max(1u, res.y) - 1u);
    uint z = clampu(uint(clamp(ip.z, 0, int(res.z) - 1)), 0u, max(1u, res.z) - 1u);
    uint idx = c.misc.x + sdfFlattenIndex(x, y, z, res);
    return sdfValues[idx];
}

float sdfSampleTrilinear(const SdfCollider c, vec3 pLocal) {
    vec3 cs = max(c.cellSize.xyz, vec3(1e-6));
    vec3 g = (pLocal - c.gridMin.xyz) / cs - vec3(0.5);

    vec3 base = floor(g);
    vec3 f = clamp(g - base, vec3(0.0), vec3(1.0));

    uvec3 res = c.resolution.xyz;
    int x0i = int(base.x);
    int y0i = int(base.y);
    int z0i = int(base.z);
    int x1i = x0i + 1;
    int y1i = y0i + 1;
    int z1i = z0i + 1;

    uint x0 = clampu(uint(clamp(x0i, 0, int(res.x) - 1)), 0u, max(1u, res.x) - 1u);
    uint y0 = clampu(uint(clamp(y0i, 0, int(res.y) - 1)), 0u, max(1u, res.y) - 1u);
    uint z0 = clampu(uint(clamp(z0i, 0, int(res.z) - 1)), 0u, max(1u, res.z) - 1u);
    uint x1 = clampu(uint(clamp(x1i, 0, int(res.x) - 1)), 0u, max(1u, res.x) - 1u);
    uint y1 = clampu(uint(clamp(y1i, 0, int(res.y) - 1)), 0u, max(1u, res.y) - 1u);
    uint z1 = clampu(uint(clamp(z1i, 0, int(res.z) - 1)), 0u, max(1u, res.z) - 1u);

    uint baseOffset = c.misc.x;

    float v000 = sdfValues[baseOffset + sdfFlattenIndex(x0, y0, z0, res)];
    float v100 = sdfValues[baseOffset + sdfFlattenIndex(x1, y0, z0, res)];
    float v010 = sdfValues[baseOffset + sdfFlattenIndex(x0, y1, z0, res)];
    float v110 = sdfValues[baseOffset + sdfFlattenIndex(x1, y1, z0, res)];
    float v001 = sdfValues[baseOffset + sdfFlattenIndex(x0, y0, z1, res)];
    float v101 = sdfValues[baseOffset + sdfFlattenIndex(x1, y0, z1, res)];
    float v011 = sdfValues[baseOffset + sdfFlattenIndex(x0, y1, z1, res)];
    float v111 = sdfValues[baseOffset + sdfFlattenIndex(x1, y1, z1, res)];

    float vx00 = mix(v000, v100, f.x);
    float vx10 = mix(v010, v110, f.x);
    float vx01 = mix(v001, v101, f.x);
    float vx11 = mix(v011, v111, f.x);

    float vxy0 = mix(vx00, vx10, f.y);
    float vxy1 = mix(vx01, vx11, f.y);
    return mix(vxy0, vxy1, f.z);
}

uint sdfHash(uint x) {
    x ^= (x >> 16);
    x *= 2246822519u;
    x ^= (x >> 13);
    x *= 3266489917u;
    x ^= (x >> 16);
    return x;
}

vec3 sdfSafeNormalize(vec3 v, uint seed) {
    float l2 = dot(v, v);
    if (l2 > 1e-12) {
        return v * inversesqrt(l2);
    }

    uint h = sdfHash(seed);
    float rx = float((h >>  0) & 1023u) / 1023.0;
    float ry = float((h >> 10) & 1023u) / 1023.0;
    float rz = float((h >> 20) & 1023u) / 1023.0;
    vec3 r = vec3(rx, ry, rz) * 2.0 - 1.0;
    float r2 = dot(r, r);
    if (r2 > 1e-6) {
        return r * inversesqrt(r2);
    }
    return vec3(0.0, 1.0, 0.0);
}

vec3 sdfSampleGrad(const SdfCollider c, vec3 pLocal) {
    vec3 cs = max(c.cellSize.xyz, vec3(1e-6));
    float dx = (sdfSampleTrilinear(c, pLocal + vec3(cs.x, 0.0, 0.0)) - sdfSampleTrilinear(c, pLocal - vec3(cs.x, 0.0, 0.0))) / (2.0 * cs.x);
    float dy = (sdfSampleTrilinear(c, pLocal + vec3(0.0, cs.y, 0.0)) - sdfSampleTrilinear(c, pLocal - vec3(0.0, cs.y, 0.0))) / (2.0 * cs.y);
    float dz = (sdfSampleTrilinear(c, pLocal + vec3(0.0, 0.0, cs.z)) - sdfSampleTrilinear(c, pLocal - vec3(0.0, 0.0, cs.z))) / (2.0 * cs.z);
    return vec3(dx, dy, dz);
}

#endif

#endif
