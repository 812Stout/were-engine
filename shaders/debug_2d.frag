#version 460

// The font atlas is a single-channel coverage texture; solid rectangles sample a white texel.
layout(set = 0, binding = 0) uniform sampler2D fontAtlas;

layout(location = 0) in vec2 inUV;
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec4 outColor;

void main() {
    float coverage = texture(fontAtlas, inUV).r;
    outColor = vec4(inColor.rgb, inColor.a * coverage);
}
