#version 450

layout(location = 0) in vec3 vNormal;
layout(location = 1) in vec4 vColor;

layout(location = 0) out vec4 outColor;

void main()
{
    vec3 normal = normalize(vNormal);
    vec3 lightDir = normalize(vec3(0.5, 1.0, 0.3));
    float diffuse = max(dot(normal, lightDir), 0.0);
    float lighting = 0.25 + 0.75 * diffuse; // ambient + directional
    outColor = vec4(vColor.rgb * lighting, vColor.a);
}
