#version 450

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    vec3 cameraPos;
    float padding;
} ubo;

layout(push_constant) uniform AxisPC {
    float axisLength;
    float majorStep;
    float minorStep;
    float majorTickSize;
    float minorTickSize;
    float alphaMajor;
    float alphaMinor;
    float pad;
} pc;

layout(location = 0) out vec4 vColor;

vec3 axisColor(int axis) {
    if (axis == 0) return vec3(1.0, 0.1, 0.1);
    if (axis == 1) return vec3(0.1, 1.0, 0.1);
    return vec3(0.1, 0.4, 1.0);
}

vec3 tickDirection(int axis) {
    if (axis == 0) return vec3(0.0, 1.0, 0.0);
    if (axis == 1) return vec3(1.0, 0.0, 0.0);
    return vec3(0.0, 1.0, 0.0);
}

void main() {
    int idx = gl_VertexIndex;

    vec3 pos = vec3(0.0);
    vec4 col = vec4(0.0);

    if (idx < 6) {
        int axis = idx / 2;
        float s = (idx % 2 == 0) ? -1.0 : 1.0;
        pos[axis] = s * pc.axisLength;
        col = vec4(axisColor(axis), 1.0);
    } else {
        int majorCount = int(floor(pc.axisLength / max(pc.majorStep, 0.0001)));

        float minorStep = max(pc.minorStep, 0.0001);
        int minorDiv = int(floor(pc.majorStep / minorStep + 0.5));
        minorDiv = max(minorDiv, 1);

        int ticksPerSide = majorCount * minorDiv;
        int segsPerAxis = 2 * ticksPerSide;

        int v = idx - 6;
        int seg = v / 2;
        int end = v % 2;

        if (segsPerAxis > 0) {
            int axis = seg / segsPerAxis;
            int local = seg - axis * segsPerAxis;

            int tRange = ticksPerSide;
            int t;
            if (local < tRange) {
                t = -(tRange - local);
            } else {
                t = local - tRange + 1;
            }

            float along = float(t) * minorStep;
            vec3 axisPos = vec3(0.0);
            axisPos[axis] = along;

            bool major = (abs(t) % minorDiv) == 0;
            float tickSize = major ? pc.majorTickSize : pc.minorTickSize;
            float alpha = major ? pc.alphaMajor : pc.alphaMinor;
            vec3 dir = tickDirection(axis);

            float s = (end == 0) ? -1.0 : 1.0;
            pos = axisPos + dir * tickSize * s;
            col = vec4(axisColor(axis), alpha);
        } else {
            pos = vec3(2.0);
            col = vec4(0.0);
        }
    }

    vColor = col;
    gl_Position = ubo.proj * ubo.view * vec4(pos, 1.0);
}
