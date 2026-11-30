#version 460
#extension GL_GOOGLE_include_directive : require

// Shadow map pass: transforms into the light space of one cascade. The UV and material
// outputs are only consumed by shadow_masked.frag (alpha-tested casters).
#include "common.glsl"

layout(location = 0) in vec3 inPosition;
layout(location = 3) in vec2 inUV;
#ifdef ALPHA_TESTED
layout(location = 4) in vec4 inColor;
#endif

layout(location = 0) out vec2 outUV;
layout(location = 1) flat out uint outMaterial;
#ifdef ALPHA_TESTED
layout(location = 2) out float outVertexAlpha; // only alpha-tested casters fetch vertex colours
#endif

void main() {
    DrawData draw = draws[pc.drawIndex];
    outUV = inUV;
    outMaterial = draw.material;
#ifdef ALPHA_TESTED
    outVertexAlpha = inColor.a;
#endif
    gl_Position = frame.cascadeViewProj[pc.cascadeIndex] * (draw.model * vec4(inPosition, 1.0));
}
