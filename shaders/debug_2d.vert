#version 460

// Screen-space debug geometry (text, rectangles). Positions are in pixels, origin top-left.
layout(push_constant) uniform PushConstants {
    vec2 pixelToNdc; // 2 / viewport size
} pc;

layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec2 inUV;
layout(location = 2) in vec4 inColor;

layout(location = 0) out vec2 outUV;
layout(location = 1) out vec4 outColor;

void main() {
    gl_Position = vec4(inPosition * pc.pixelToNdc - 1.0, 0.0, 1.0);
    outUV = inUV;
    outColor = vec4(pow(inColor.rgb, vec3(2.2)), inColor.a);
}
