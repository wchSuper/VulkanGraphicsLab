#version 450

struct PhotonVertex {
    vec4 posWorldSize;
    vec4 color;
};

layout(set = 0, binding = 0, std430) readonly buffer PhotonBuffer {
    PhotonVertex photons[];
} photonBuffer;

layout(push_constant) uniform PushConstants {
    mat4 viewProj;
    uvec4 gridInfo;
} pc;

layout(location = 0) out vec4 vColor;
 

uint photonIndex(uint x, uint y, uint channel) {
    return (y * pc.gridInfo.x + x) * 3u + channel;
}

bool photonValid(PhotonVertex p) {
    return p.posWorldSize.w > 0.0 && p.color.a > 0.0;
}

float triangleArea2(vec2 a, vec2 b, vec2 c) {
    vec2 ab = b - a;
    vec2 ac = c - a;
    return abs(ab.x * ac.y - ab.y * ac.x);
}

float encodeEnergy(float energy) {
    return log2(1.0 + max(energy, 0.0) * 48.0);
}

vec2 edgePoint(vec2 a, vec2 b, float va, float vb, float iso) {
    float t = 0.5;
    float denom = vb - va;
    if (abs(denom) > 1e-5) {
        t = clamp((iso - va) / denom, 0.0, 1.0);
    }
    return mix(a, b, t);
}

void main() {
    PhotonVertex p = photonBuffer.photons[uint(gl_VertexIndex)];
    if (!photonValid(p)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 1.0;
        vColor = vec4(0.0);
        return;
    }

    vec4 clip = pc.viewProj * vec4(p.posWorldSize.xyz, 1.0);
    if (clip.w <= 1e-6) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 1.0;
        vColor = vec4(0.0);
        return;
    }

    gl_Position = clip;

    // PBF-style splat: POINT_SIZE_SCALER=512 matches PBF reference project's
    // causticsPoint.vert.  The world-radius (posViewSize.w) is written as a
    // flat ~0.05m in ssfr_caustics_photons.comp, so at D=1m gl_PointSize is
    // ~25 px, at D=2m ~13 px, at D=0.5m ~51 px -- identical to PBF behaviour.
    // Clamp max at 128 px to cap close-up cost.
    const float POINT_SIZE_SCALER = 512.0;
    float depthScale = max(abs(clip.w), 0.05);
    float pointRadius = max(p.posWorldSize.w, 0.0);
    gl_PointSize = clamp(POINT_SIZE_SCALER * pointRadius / depthScale, 1.0, 128.0);
    vColor = p.color;
}
