#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require

// Alpha-tested shadow casters (foliage, grilles): discard where the material alpha (texture
// alpha * factor * vertex colour alpha) is below the material's cutoff, exactly like the main
// pass and the ray tracing alpha tests do.
#include "common.glsl"

layout(set = 1, binding = 2) uniform sampler2D textures[];

layout(location = 0) in vec2 inUV;
layout(location = 1) flat in uint inMaterial;
layout(location = 2) in float inVertexAlpha;

void main() {
    Material material = materials[inMaterial];
    float alpha = texture(textures[nonuniformEXT(material.baseColorTexture)], inUV).a * material.baseColorFactor.a;
    if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) alpha *= inVertexAlpha;
    if (alpha < material.alphaCutoff) discard;
}
