#ifndef FLIP_COMMON_GLSL
#define FLIP_COMMON_GLSL

#extension GL_GOOGLE_include_directive : require

struct Particle {
    vec4 Location;      // xyz = position, w = unused
    vec4 Velocity;      // xyz = velocity, w = unused
    vec4 DeltaLocation; // unused
    vec4 TmpVelocity;   // unused
};

layout(binding = 0) uniform FlipUBO {
    float dt;
    float particleRadius;
    uint numParticles;
    uint pad0;
    vec3 gravity;
    float pad1;
} ubo;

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
} box;

vec3 applyInnerBoundsClamp(vec3 p, float particleRadius) {
    uint innerType = box.innerBoundsParams.x;
    uint innerAxis = box.innerBoundsParams.y;
    float r = box.innerBoundsCenterRadius.w;
    if (innerType == 0u || r <= 0.0) {
        return p;
    }

    vec3 c = box.innerBoundsCenterRadius.xyz;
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

#endif
