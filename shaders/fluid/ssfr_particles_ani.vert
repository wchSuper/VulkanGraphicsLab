#version 450

layout(location = 0) in vec4 inPos;
layout(location = 1) in vec4 inAni0;
layout(location = 2) in vec4 inAni1;
layout(location = 3) in vec4 inAni2;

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

layout(location = 0) flat out float vViewDepth;
layout(location = 1) flat out mat3 vInvCov;
layout(location = 4) flat out float vRmsRadius;
layout(location = 5) out vec2 vTexCoord;

mat3 safeInverse3x3(mat3 m) {
    float det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
              - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
              + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

    if (abs(det) < 1e-6) {
        float meanDiag = max((m[0][0] + m[1][1] + m[2][2]) / 3.0, 1e-12);
        float lam = 0.05 * meanDiag;
        m[0][0] += lam;
        m[1][1] += lam;
        m[2][2] += lam;

        det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

        if (abs(det) < 1e-8) {
            vec3 diag = vec3(m[0][0], m[1][1], m[2][2]);
            float md = max((diag.x + diag.y + diag.z) / 3.0, 1e-12);
            diag = max(diag, vec3(0.01 * md));
            return mat3(
                1.0 / diag.x, 0.0, 0.0,
                0.0, 1.0 / diag.y, 0.0,
                0.0, 0.0, 1.0 / diag.z
            );
        }
    }

    float invDet = 1.0 / det;
    mat3 inv;
    inv[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * invDet;
    inv[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invDet;
    inv[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet;
    inv[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * invDet;
    inv[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet;
    inv[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invDet;
    inv[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * invDet;
    inv[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invDet;
    inv[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet;
    return inv;
}

void main() {
    vec4 centerViewPos = ubo.view * vec4(inPos.xyz, 1.0);
    vViewDepth = centerViewPos.z;

    mat3 covWorld = mat3(inAni0.xyz, inAni1.xyz, inAni2.xyz);
    mat3 V3 = mat3(ubo.view);
    mat3 covView = V3 * covWorld * transpose(V3);

    float trace = covView[0][0] + covView[1][1] + covView[2][2];
    float rmsRadius = sqrt(max(trace / 3.0, 1e-12));
    float rmsMin = ubo.particleRadius * 0.6;
    float rmsMax = ubo.particleRadius * 2.4;
    float rmsTarget = clamp(rmsRadius, rmsMin, rmsMax);
    float s = rmsTarget / max(rmsRadius, 1e-12);
    covView *= (s * s);
    rmsRadius = rmsTarget;

    vRmsRadius = rmsRadius;
    vInvCov = safeInverse3x3(covView);

    mat2 A = mat2(vInvCov[0][0], vInvCov[0][1], vInvCov[1][0], vInvCov[1][1]);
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

    vec2 quadOffsets[4] = vec2[](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );

    int vid = gl_VertexIndex & 3;
    vec2 offset = quadOffsets[vid];
    vTexCoord = offset * 0.5 + 0.5;

    vec2 right = eigenvec * aMax;
    vec2 up = vec2(-eigenvec.y, eigenvec.x) * aMin;

    float scaleFactor = 2.8;
    vec2 billboardOffset = (right * offset.x + up * offset.y) * scaleFactor;

    vec3 vertexViewPos = centerViewPos.xyz + vec3(billboardOffset, 0.0);
    gl_Position = ubo.proj * vec4(vertexViewPos, 1.0);
}
