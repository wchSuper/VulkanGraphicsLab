#ifndef MPM_COMMON_GLSL
#define MPM_COMMON_GLSL

struct Particle {
    vec4 Location;
    vec4 Velocity;
    vec4 DeltaLocation;
    vec4 TmpVelocity;
};

struct Cell {
    vec4 vel_mass;  // xyz: velocity (mpm space), w: mass
    vec4 flip_pad;  // xyz: flip delta-v
    vec4 force_pad; // xyz: force accumulator
};

struct Fs {
    vec4 fs1;
    vec4 fs2;
    vec4 fs3;
};

struct ExtraInfo {
    vec4 mass_volume0; // x: mass, y: volume0
    vec4 C1;
    vec4 C2;
    vec4 C3;
};

layout(std430, binding = 0) readonly buffer PosIn { Particle particlesIn[]; };
layout(std430, binding = 1) buffer PosOut { Particle particlesOut[]; };
layout(std430, binding = 2) buffer Cells { Cell grid[]; };
layout(std430, binding = 3) readonly buffer DeformationGradientIn { Fs FsIn[]; };
layout(std430, binding = 4) buffer DeformationGradientOut { Fs FsOut[]; };
layout(std430, binding = 5) readonly buffer ExtraInfoIn { ExtraInfo extraInfoIn[]; };
layout(std430, binding = 6) buffer ExtraInfoOut { ExtraInfo extraInfoOut[]; };

layout(std140, binding = 7) uniform UBO {
    float deltaT;
    float particleCount;
    float elastic_lambda;
    float elastic_mu;
    float particle_volume_0;
    float flip_ratio;
    int elastic_model;
    int plastic_model;
    ivec4 grid_resolution;
    vec4 gravity;
    vec4 world_min;
    vec4 world_size;
};

const float GRID_SIZE = 1.0;

ivec3 grid_resolution_xyz() {
    return max(grid_resolution.xyz, ivec3(1));
}

int grid_cell_count() {
    ivec3 r = grid_resolution_xyz();
    return r.x * r.y * r.z;
}

#define GRID_RESOLUTION (grid_resolution_xyz())
#define GRID_CELL_COUNT (grid_cell_count())

#define INV_GRID_RESOLUTION (1.0 / vec3(GRID_RESOLUTION))
#define DX (GRID_SIZE * INV_GRID_RESOLUTION)
#define INV_DX (1.0 / DX)

vec3 world_to_mpm(vec3 x_world) {
    vec3 x_mpm = (x_world - world_min.xyz) / world_size.xyz * GRID_SIZE;
    return clamp(x_mpm, vec3(0.0), vec3(GRID_SIZE));
}

vec3 mpm_to_world(vec3 x_mpm) {
    return world_min.xyz + x_mpm / GRID_SIZE * world_size.xyz;
}

vec3 world_vel_to_mpm(vec3 v_world) {
    return v_world / world_size.xyz * GRID_SIZE;
}

vec3 mpm_vel_to_world(vec3 v_mpm) {
    return v_mpm / GRID_SIZE * world_size.xyz;
}

float N(float u) {
    float uabs = abs(u);
    if (uabs < 0.5) {
        return 0.75 - uabs * uabs;
    } else if (uabs < 1.5) {
        float t = 1.5 - uabs;
        return 0.5 * t * t;
    }
    return 0.0;
}

float dNdu(float u) {
    float uabs = abs(u);
    if (uabs < 0.5) {
        return -2.0 * u;
    } else if (uabs < 1.5) {
        if (u > 0.0) return u - 1.5;
        if (u < 0.0) return u + 1.5;
        return 0.0;
    }
    return 0.0;
}

float wip(vec3 xp, vec3 xi, vec3 one_over_h) {
    return N((xp.x - xi.x) * one_over_h.x) * N((xp.y - xi.y) * one_over_h.y) * N((xp.z - xi.z) * one_over_h.z);
}

vec3 grad_wip(vec3 xp, vec3 xi, vec3 one_over_h) {
    return vec3(
        dNdu((xp.x - xi.x) * one_over_h.x) * N((xp.y - xi.y) * one_over_h.y) * N((xp.z - xi.z) * one_over_h.z) * one_over_h.x,
        dNdu((xp.y - xi.y) * one_over_h.y) * N((xp.x - xi.x) * one_over_h.x) * N((xp.z - xi.z) * one_over_h.z) * one_over_h.y,
        dNdu((xp.z - xi.z) * one_over_h.z) * N((xp.x - xi.x) * one_over_h.x) * N((xp.y - xi.y) * one_over_h.y) * one_over_h.z
    );
}

int index_3d_to_1d(ivec3 idx) {
    return idx.x * GRID_RESOLUTION.y * GRID_RESOLUTION.z + idx.y * GRID_RESOLUTION.z + idx.z;
}

ivec3 index_1d_to_3d(int idx) {
    int yz = GRID_RESOLUTION.y * GRID_RESOLUTION.z;
    int x = idx / yz;
    int rem = idx - x * yz;
    int y = rem / GRID_RESOLUTION.z;
    int z = rem - y * GRID_RESOLUTION.z;
    return ivec3(x, y, z);
}

mat3 outer_product(vec3 a, vec3 b) {
    return mat3(
        a * b.x,
        a * b.y,
        a * b.z
    );
}

#endif
