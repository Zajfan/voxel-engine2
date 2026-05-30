#version 450

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec4 vColor;
layout(location = 2) in float vDepth;

layout(push_constant) uniform Push
{
    mat4 mvp;       // offset 0
    vec4 lightDir;  // offset 64
    vec4 fogColor;  // offset 80 (a = density)
} pc;

layout(location = 0) out vec4 outColor;

void main()
{
    vec3 normal = normalize(vNormal);
    vec3 lightDir = normalize(pc.lightDir.xyz);
    float diffuse = max(dot(normal, lightDir), 0.0);
    float lighting = 0.25 + 0.75 * diffuse;
    vec3 color = vColor.rgb * lighting;

    // Distance fog (non-linear depth in [0,1] mapped to linear distance).
    const float kFar = 500.0;
    float dist = vDepth * kFar;
    float fogFactor = 1.0 - exp(-pc.fogColor.a * pc.fogColor.a * dist * dist);
    fogFactor = clamp(fogFactor, 0.0, 1.0);
    color = mix(color, pc.fogColor.rgb, fogFactor);

    outColor = vec4(color, vColor.a);
}
