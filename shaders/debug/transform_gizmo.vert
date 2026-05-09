#version 450

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    vec3 cameraPos;
    float padding;
} ubo;

layout(push_constant) uniform TransformGizmoPC {
    vec4 originAndScale;
    ivec4 params;
} pc;

layout(location = 0) out vec4 vColor;

vec3 axisDir(int axis) {
    if (axis == 0) return vec3(1.0, 0.0, 0.0);
    if (axis == 1) return vec3(0.0, 1.0, 0.0);
    return vec3(0.0, 0.0, 1.0);
}

vec3 axisColor(int axis) {
    if (axis == 0) return vec3(1.0, 0.12, 0.10);
    if (axis == 1) return vec3(0.12, 0.95, 0.18);
    return vec3(0.12, 0.42, 1.0);
}

vec3 sideA(int axis) {
    if (axis == 0) return vec3(0.0, 1.0, 0.0);
    if (axis == 1) return vec3(1.0, 0.0, 0.0);
    return vec3(1.0, 0.0, 0.0);
}

vec3 sideB(int axis) {
    if (axis == 0) return vec3(0.0, 0.0, 1.0);
    if (axis == 1) return vec3(0.0, 0.0, 1.0);
    return vec3(0.0, 1.0, 0.0);
}

vec3 ringPoint(int axis, float a) {
    vec3 u = sideA(axis);
    vec3 v = sideB(axis);
    return cos(a) * u + sin(a) * v;
}

vec4 gizmoColor(int axis) {
    int lockedAxis = pc.params.y;
    vec3 c = axisColor(axis);
    float alpha = 0.88;
    if (lockedAxis >= 0 && lockedAxis != axis) {
        c *= 0.35;
        alpha = 0.32;
    } else if (lockedAxis == axis) {
        c = mix(c, vec3(1.0, 0.92, 0.18), 0.72);
        alpha = 1.0;
    }
    return vec4(c, alpha);
}

void buildTranslateVertex(int idx, out vec3 pos, out vec4 col) {
    int axis = idx / 10;
    int local = idx - axis * 10;
    int seg = local / 2;
    int endp = local - seg * 2;

    vec3 d = axisDir(axis);
    vec3 a = sideA(axis);
    vec3 b = sideB(axis);
    float len = pc.originAndScale.w;
    float head = len * 0.18;
    float spread = len * 0.065;
    vec3 tip = d * len;

    if (seg == 0) {
        pos = d * (endp == 0 ? 0.0 : len);
    } else {
        vec3 side = (seg == 1) ? a : (seg == 2) ? -a : (seg == 3) ? b : -b;
        pos = (endp == 0) ? tip : (tip - d * head + side * spread);
    }
    col = gizmoColor(axis);
}

void buildScaleVertex(int idx, out vec3 pos, out vec4 col) {
    int axis = idx / 8;
    int local = idx - axis * 8;
    int seg = local / 2;
    int endp = local - seg * 2;

    vec3 d = axisDir(axis);
    vec3 a = sideA(axis);
    vec3 b = sideB(axis);
    float len = pc.originAndScale.w;
    float box = len * 0.075;
    vec3 tip = d * len;

    if (seg == 0) {
        pos = d * (endp == 0 ? 0.0 : len);
    } else {
        vec3 side = (seg == 1) ? a : (seg == 2) ? b : normalize(a + b);
        pos = tip + side * box * (endp == 0 ? -1.0 : 1.0);
    }
    col = gizmoColor(axis);
}

void buildRotateVertex(int idx, out vec3 pos, out vec4 col) {
    int segments = max(pc.params.z, 8);
    int axis = idx / (segments * 2);
    int local = idx - axis * segments * 2;
    int seg = local / 2;
    int endp = local - seg * 2;

    float a0 = 6.28318530718 * float(seg) / float(segments);
    float a1 = 6.28318530718 * float(seg + 1) / float(segments);
    float angle = (endp == 0) ? a0 : a1;
    pos = ringPoint(axis, angle) * pc.originAndScale.w;
    col = gizmoColor(axis);
}

void main() {
    vec3 localPos = vec3(0.0);
    vec4 col = vec4(0.0);
    int mode = pc.params.x;

    if (mode == 1) {
        buildTranslateVertex(gl_VertexIndex, localPos, col);
    } else if (mode == 2) {
        buildRotateVertex(gl_VertexIndex, localPos, col);
    } else if (mode == 3) {
        buildScaleVertex(gl_VertexIndex, localPos, col);
    }

    vec3 worldPos = pc.originAndScale.xyz + localPos;
    vColor = col;
    gl_Position = ubo.proj * ubo.view * vec4(worldPos, 1.0);
}
