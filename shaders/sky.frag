#version 460
#extension GL_GOOGLE_include_directive : require

// The environment as background, in linear HDR like the rest of the scene.
#include "common.glsl"

layout(set = 0, binding = 5) uniform samplerCube environmentMap;

layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 world = frame.invViewProj * vec4(inNdc, 1.0, 1.0);
    vec3 direction = normalize(world.xyz / world.w - frame.cameraPosition.xyz);
    outColor = vec4(textureLod(environmentMap, direction, 0.0).rgb * (frame.environmentParams.z * frame.environmentParams.w), 1.0);
}
