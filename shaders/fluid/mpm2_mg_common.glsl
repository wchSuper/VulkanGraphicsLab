#ifndef MPM2_MG_COMMON_GLSL
#define MPM2_MG_COMMON_GLSL

#extension GL_GOOGLE_include_directive : require

layout(push_constant) uniform MGPush {
    int n;
    int levelOffset;
    int coarseOffset;
    int src;
} mg;

#endif
