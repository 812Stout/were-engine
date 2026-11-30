#version 460

// Debug line rendering: world-space position + sRGB vertex colour.
layout(push_constant) uniform PushConstants {
    mat4 viewProj;
} pc;

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec4 outColor;

void main() {
    gl_Position = pc.viewProj * vec4(inPosition, 1.0);
    // Pull lines slightly towards the camera so they do not z-fight with the surface they outline.
    gl_Position.z -= 2e-5 * gl_Position.w;
    // Colours are authored in sRGB; the render target expects linear values.
    outColor = vec4(pow(inColor.rgb, vec3(2.2)), inColor.a);
}
