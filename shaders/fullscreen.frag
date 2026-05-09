#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D inputTexture;

void main() {
    vec2 uv = clamp(vec2(fragTexCoord.x, 1.0 - fragTexCoord.y), vec2(0.0), vec2(1.0));
    vec3 color = texture(inputTexture, uv).rgb;
    color = color * (2.51 * color + 0.03) / (color * (2.43 * color + 0.59) + 0.14);
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));
    outColor = vec4(color, 1.0);
}
