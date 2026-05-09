#version 450

layout(set = 0, binding = 0) uniform UniformBufferObject {
    mat4 model;
    mat4 view;
    mat4 proj;
    mat4 normalMatrix;
    vec3 cameraPos;
    float padding;
} ubo;

struct Light {
    vec4 position;
    vec4 color;
    vec4 direction;
    float intensity;
    float range;
    float innerConeAngle;
    float outerConeAngle;
    int type;
    vec3 padding;
};

layout(set = 0, binding = 1) uniform LightsUBO {
    Light lights[8];
    int numLights;
    vec3 padding;
} lightsUbo;

layout(location = 0) out vec4 outColor;

void main() {
    int idx = gl_VertexIndex;
    if (idx >= lightsUbo.numLights) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        outColor = vec4(0.0);
        return;
    }

    Light light = lightsUbo.lights[idx];

    vec3 pos;
    vec3 color = light.color.rgb;

    if (light.type == 0) {
        vec3 dir = normalize(light.direction.xyz);
        pos = ubo.cameraPos + (-dir) * 2.5;
        color = vec3(1.0, 1.0, 0.2);
    } else {
        pos = light.position.xyz;
        if (light.type == 2) {
            color = mix(color, vec3(1.0, 0.2, 1.0), 0.6);
        }
    }

    gl_Position = ubo.proj * ubo.view * vec4(pos, 1.0);
    gl_PointSize = 28.0;
    outColor = vec4(color, 1.0);
}
