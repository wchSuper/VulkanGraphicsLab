#ifndef MPM2_COMMON_GLSL
#define MPM2_COMMON_GLSL

#extension GL_GOOGLE_include_directive : require

struct Cell {
    int vx;
    int vy;
    int vz;
    int mass;
};

struct Particle {
    vec4 Location;
    vec4 Velocity;
    vec4 DeltaLocation;
    vec4 TmpVelocity;
};

struct Affine {
    vec3 c0;
    vec3 c1;
    vec3 c2;
};

layout(std140, binding = 0) uniform SimParams {
    layout(offset = 0)  vec3 real_box_size;
    layout(offset = 16) vec3 init_box_size;
    layout(offset = 32) vec3 world_min;
    layout(offset = 48) vec3 world_size;
    layout(offset = 64) uint cellCount;
    layout(offset = 68) uint particleCount;
    layout(offset = 72) float gravity;
    layout(offset = 76) float fixed_point_multiplier;
    layout(offset = 80) float dt;

    layout(offset = 84) float stiffness;
    layout(offset = 88) float rest_density;
    layout(offset = 92) float viscosity;
    layout(offset = 96) float flip_ratio;
};

layout(std430, binding = 1) buffer CellBuffer {
    Cell cells[];
};

layout(std430, binding = 2) buffer ParticleBuffer {
    Particle particles[];
};

layout(std430, binding = 3) buffer AffineBuffer {
    Affine Cs[];
};

int encodeFixedPoint(float floating_point) {
    return int(floating_point * fixed_point_multiplier);
}

float decodeFixedPoint(int fixed_point) {
    return float(fixed_point) / fixed_point_multiplier;
}

#endif
