#ifndef PCISPH_COMMON_GLSL
#define PCISPH_COMMON_GLSL

#include "fluid/pbf_common.glsl"

layout(binding = 13) buffer PCISPHPredictedPosition {
    vec4 pcisphPredictedPosition[];
};

layout(binding = 14) buffer PCISPHPredictedVelocity {
    vec4 pcisphPredictedVelocity[];
};

layout(binding = 15) buffer PCISPHPressureBuffer {
    float pcisphPressure[];
};

layout(binding = 16) buffer PCISPHPressureAccelBuffer {
    vec4 pcisphPressureAccel[];
};

layout(binding = 17) buffer PCISPHAdvectedDensityBuffer {
    float pcisphDensityAdv[];
};

layout(binding = 18) buffer PCISPHScalingFactorBuffer {
    float pcisphScalingFactor;
    float pcisphParticleVolume;
};

#endif
