#version 450

layout(location = 0) out float outDepth;
layout(location = 1) out float outThickness;

layout(binding = 0) uniform SSFRUBO {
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

layout(location = 0) flat in float vViewDepth;
layout(location = 1) flat in mat3 vInvCov;
layout(location = 4) flat in float vRmsRadius;
layout(location = 5) in vec2 vTexCoord;

float computeEllipsoidValue(vec3 p, mat3 invM) {
    float v = 0.0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            v += p[i] * invM[i][j] * p[j];
        }
    }
    return v;
}

void main() {
    mat3 invMatrix = vInvCov;

    vec2 posN = vTexCoord - vec2(0.5);

    mat2 A = mat2(invMatrix[0][0], invMatrix[0][1], invMatrix[1][0], invMatrix[1][1]);
    float tr2 = A[0][0] + A[1][1];
    float det2 = A[0][0] * A[1][1] - A[0][1] * A[1][0];
    float disc2 = sqrt(max(tr2 * tr2 - 4.0 * det2, 0.0));
    float lambdaMax = 0.5 * (tr2 + disc2);
    float lambdaMin = 0.5 * (tr2 - disc2);
    float aMax = inversesqrt(max(lambdaMin, 1e-12));
    float aMin = inversesqrt(max(lambdaMax, 1e-12));

    vec2 eigenvec;
    if (abs(A[0][1]) > 1e-6) {
        float eval = lambdaMax;
        eigenvec = normalize(vec2(A[0][1], eval - A[0][0]));
    } else {
        eigenvec = vec2(1.0, 0.0);
    }

    vec2 right = eigenvec * aMax;
    vec2 up = vec2(-eigenvec.y, eigenvec.x) * aMin;

    float scaleFactor = 2.8;
    vec2 xyOffset = (right * posN.x * 2.0 + up * posN.y * 2.0) * scaleFactor;
    vec3 point = vec3(xyOffset, 0.0);

    float ellipsoidValXY = computeEllipsoidValue(point, invMatrix);
    if (ellipsoidValXY > 1.0) {
        discard;
    }

    float zFront = 0.0;

    float a = invMatrix[2][2];
    float b = 2.0 * (invMatrix[0][2] * point.x + invMatrix[1][2] * point.y);
    float c = ellipsoidValXY - 1.0;

    float disc = b * b - 4.0 * a * c;

    if (a <= 0.0 || abs(a) < 1e-6 || disc < 0.0) {
        float xyFactor = 1.0 - min(ellipsoidValXY, 0.99);
        float zScale = sqrt(max(invMatrix[0][0], invMatrix[1][1]) / max(1e-6, abs(invMatrix[2][2])));
        float zMag = vRmsRadius * sqrt(max(0.0, xyFactor)) * zScale;
        zFront = -zMag;
    } else {
        float sqrtDisc = sqrt(max(disc, 0.0));
        float z0 = (-b + sqrtDisc) / (2.0 * a);
        float z1 = (-b - sqrtDisc) / (2.0 * a);

        zFront = min(z0, z1);
        if (zFront > 0.0) {
            zFront = -zFront;
        }

        float maxAbs = 5.0 * max(vRmsRadius, 1e-6);
        if (abs(zFront) > maxAbs || isnan(zFront) || isinf(zFront)) {
            float xyFactor = 1.0 - min(ellipsoidValXY, 0.99);
            float zScale = sqrt(max(invMatrix[0][0], invMatrix[1][1]) / max(1e-6, abs(invMatrix[2][2])));
            float zMag = vRmsRadius * sqrt(max(0.0, xyFactor)) * zScale;
            zFront = -zMag;
        }
    }

    float viewDepth = vViewDepth + zFront;

    vec4 clipPos = ubo.proj * vec4(0.0, 0.0, viewDepth, 1.0);
    float depth01 = clipPos.z / max(clipPos.w, 1e-6);
    if (depth01 >= 0.99999) {
        discard;
    }

    outDepth = clamp(depth01, 0.0, 0.99999);

    float thickness = 2.0 * abs(zFront);
    outThickness = ubo.thicknessScale * thickness;
}
