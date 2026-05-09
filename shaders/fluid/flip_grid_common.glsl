#ifndef FLIP_GRID_COMMON_GLSL
#define FLIP_GRID_COMMON_GLSL

#extension GL_GOOGLE_include_directive : require

#include "fluid/flip_common.glsl"

layout(push_constant) uniform FlipPush {
    uint pingpong;
} pc;

const int FLIP_SCALE = 100000;

layout(binding = 4) uniform FlipGridUBO {
    vec4 gridMin;
    vec4 cellSize;
    uvec4 resolution;
} grid;

layout(binding = 5) buffer GridAccum {
    ivec4 accum[];
};

layout(binding = 6) buffer GridVel {
    vec4 gridVel[];
};

layout(binding = 7) buffer GridDivergence {
    float divergence[];
};

layout(binding = 8) buffer GridPressure0 {
    float pressure0[];
};

layout(binding = 9) buffer GridPressure1 {
    float pressure1[];
};

layout(binding = 10) buffer GridVelPrev {
    vec4 gridVelPrev[];
};

layout(binding = 11) buffer GridVelExtrap {
    vec4 gridVelExtrap[];
};

uint gridIndex(uvec3 c, uvec3 res) {
    return c.x + c.y * res.x + c.z * res.x * res.y;
}

uvec3 clampCell(ivec3 c, uvec3 res) {
    ivec3 hi = ivec3(res) - ivec3(1);
    return uvec3(clamp(c, ivec3(0), hi));
}

vec3 cellToWorldCenter(uvec3 c, vec3 gridMin, vec3 cellSize) {
    return gridMin + (vec3(c) + vec3(0.5)) * cellSize;
}

float scaledToFloat(int v) {
    return float(v) / float(FLIP_SCALE);
}

vec3 sampleGridVelocity(vec3 p) {
    vec3 g = (p - grid.gridMin.xyz) / max(grid.cellSize.xyz, vec3(1e-8)) - vec3(0.5);
    vec3 gf = clamp(g, vec3(0.0), vec3(grid.resolution.xyz) - vec3(1.001));
    ivec3 i0 = ivec3(floor(gf));
    vec3 f = fract(gf);

    uvec3 res = grid.resolution.xyz;

    uvec3 c000 = clampCell(i0 + ivec3(0, 0, 0), res);
    uvec3 c100 = clampCell(i0 + ivec3(1, 0, 0), res);
    uvec3 c010 = clampCell(i0 + ivec3(0, 1, 0), res);
    uvec3 c110 = clampCell(i0 + ivec3(1, 1, 0), res);
    uvec3 c001 = clampCell(i0 + ivec3(0, 0, 1), res);
    uvec3 c101 = clampCell(i0 + ivec3(1, 0, 1), res);
    uvec3 c011 = clampCell(i0 + ivec3(0, 1, 1), res);
    uvec3 c111 = clampCell(i0 + ivec3(1, 1, 1), res);

    uint i000 = gridIndex(c000, res);
    uint i100 = gridIndex(c100, res);
    uint i010 = gridIndex(c010, res);
    uint i110 = gridIndex(c110, res);
    uint i001 = gridIndex(c001, res);
    uint i101 = gridIndex(c101, res);
    uint i011 = gridIndex(c011, res);
    uint i111 = gridIndex(c111, res);

    vec3 v000 = gridVel[i000].xyz;
    vec3 v100 = gridVel[i100].xyz;
    vec3 v010 = gridVel[i010].xyz;
    vec3 v110 = gridVel[i110].xyz;
    vec3 v001 = gridVel[i001].xyz;
    vec3 v101 = gridVel[i101].xyz;
    vec3 v011 = gridVel[i011].xyz;
    vec3 v111 = gridVel[i111].xyz;

    vec3 v00 = mix(v000, v100, f.x);
    vec3 v10 = mix(v010, v110, f.x);
    vec3 v01 = mix(v001, v101, f.x);
    vec3 v11 = mix(v011, v111, f.x);
    vec3 v0 = mix(v00, v10, f.y);
    vec3 v1 = mix(v01, v11, f.y);
    return mix(v0, v1, f.z);
}

vec3 sampleGridVelocityPrev(vec3 p) {
    vec3 g = (p - grid.gridMin.xyz) / max(grid.cellSize.xyz, vec3(1e-8)) - vec3(0.5);
    vec3 gf = clamp(g, vec3(0.0), vec3(grid.resolution.xyz) - vec3(1.001));
    ivec3 i0 = ivec3(floor(gf));
    vec3 f = fract(gf);

    uvec3 res = grid.resolution.xyz;

    uvec3 c000 = clampCell(i0 + ivec3(0, 0, 0), res);
    uvec3 c100 = clampCell(i0 + ivec3(1, 0, 0), res);
    uvec3 c010 = clampCell(i0 + ivec3(0, 1, 0), res);
    uvec3 c110 = clampCell(i0 + ivec3(1, 1, 0), res);
    uvec3 c001 = clampCell(i0 + ivec3(0, 0, 1), res);
    uvec3 c101 = clampCell(i0 + ivec3(1, 0, 1), res);
    uvec3 c011 = clampCell(i0 + ivec3(0, 1, 1), res);
    uvec3 c111 = clampCell(i0 + ivec3(1, 1, 1), res);

    uint i000 = gridIndex(c000, res);
    uint i100 = gridIndex(c100, res);
    uint i010 = gridIndex(c010, res);
    uint i110 = gridIndex(c110, res);
    uint i001 = gridIndex(c001, res);
    uint i101 = gridIndex(c101, res);
    uint i011 = gridIndex(c011, res);
    uint i111 = gridIndex(c111, res);

    vec3 v000 = gridVelPrev[i000].xyz;
    vec3 v100 = gridVelPrev[i100].xyz;
    vec3 v010 = gridVelPrev[i010].xyz;
    vec3 v110 = gridVelPrev[i110].xyz;
    vec3 v001 = gridVelPrev[i001].xyz;
    vec3 v101 = gridVelPrev[i101].xyz;
    vec3 v011 = gridVelPrev[i011].xyz;
    vec3 v111 = gridVelPrev[i111].xyz;

    vec3 v00 = mix(v000, v100, f.x);
    vec3 v10 = mix(v010, v110, f.x);
    vec3 v01 = mix(v001, v101, f.x);
    vec3 v11 = mix(v011, v111, f.x);
    vec3 v0 = mix(v00, v10, f.y);
    vec3 v1 = mix(v01, v11, f.y);
    return mix(v0, v1, f.z);
}

#endif
