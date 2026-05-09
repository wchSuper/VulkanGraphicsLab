#version 450


layout(location = 0) out vec4 outColor;

layout(binding = 0) uniform ParticleUBO {
    mat4 viewProj;
    vec4 color;
    float pointScale;
    float speedThreshold;
    float speedSoftness;
    float stretchScale;
    mat4 view;
    mat4 proj;
    vec4 lightDirIntensity;
    vec4 lightColorAmbient;
    float particleRadius;
    float specPower;
    float specIntensity;
    float pad0;
} ubo;

layout(location = 0) flat in float vViewDepth;

void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);

    if (r2 > 1.0) {
        discard;
    }

    float z = sqrt(max(1.0 - r2, 0.0));
    vec3 N = normalize(vec3(uv, z));

    // Face the camera (view space camera at origin, looking +Z, so V points toward -Z).
    vec3 V = vec3(0.0, 0.0, -1.0);
    if (dot(N, V) < 0.0) {
        N = -N;
    }

    float radius = max(ubo.particleRadius, 1e-6);
    float distFromCenter = radius * sqrt(r2);
    float depthOffset = sqrt(max(radius * radius - distFromCenter * distFromCenter, 0.0));

    float viewDepth = vViewDepth - depthOffset;
    vec4 clipPos = ubo.proj * vec4(0.0, 0.0, viewDepth, 1.0);
    float depth01 = clipPos.z / max(clipPos.w, 1e-6);

    if (depth01 >= 0.999999) {
        discard;
    }

    gl_FragDepth = clamp(depth01, 0.0, 0.999999);

    vec3 L = normalize(ubo.lightDirIntensity.xyz);

    // Keep light on the visible hemisphere to avoid an entirely dark surface.
    if (dot(L, V) < 0.0) {
        L = -L;
    }
    float NdotL = max(dot(N, L), 0.0);

    float ambient = max(ubo.lightColorAmbient.w, 0.0);
    vec3 radiance = ubo.lightColorAmbient.rgb * max(ubo.lightDirIntensity.w, 0.0);

    float specPower = max(ubo.specPower, 1.0);
    float specIntensity = max(ubo.specIntensity, 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), specPower) * specIntensity;

    vec3 base = ubo.color.rgb;

    vec3 diffuse = base * ambient + base * (NdotL * radiance);

    vec3 specCol = spec * radiance;
    specCol = specCol / (specCol + vec3(1.0));

    vec3 c = diffuse + specCol;

    outColor = vec4(c, ubo.color.a);
}
