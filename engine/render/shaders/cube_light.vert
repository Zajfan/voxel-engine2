#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColor;

layout(push_constant) uniform Push
{
    mat4 mvp;       // offset 0
    vec4 lightDir;  // offset 64
    vec4 fogColor;  // offset 80 (a = density)
} pc;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec4 vColor;
layout(location = 2) out float vDepth;

void main()
{
    gl_Position = pc.mvp * vec4(inPosition, 1.0);
    vNormal = inNormal;
    vColor = inColor;
    vDepth = gl_Position.z / gl_Position.w;
}
