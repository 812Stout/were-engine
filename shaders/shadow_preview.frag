#version 460

// Shadow map depth preview: closer to the light = brighter. Reads raw depth (no comparison).
layout(set = 0, binding = 0) uniform sampler2DArray shadowDepth;

layout(push_constant) uniform PushConstants {
    vec4 rect;
    uint layer;
    float depthPower; // contrast: depth values of an orthographic light cluster in a narrow band
} pc;

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

void main() {
    float depth = texture(shadowDepth, vec3(inUV, float(pc.layer))).r;
    float shade = pow(clamp(1.0 - depth, 0.0, 1.0), pc.depthPower);
    // Thin border so neighbouring tiles are distinguishable.
    vec2 edge = min(inUV, 1.0 - inUV);
    if (min(edge.x, edge.y) < 0.004) shade = 0.8;
    outColor = vec4(vec3(shade), 1.0);
}
