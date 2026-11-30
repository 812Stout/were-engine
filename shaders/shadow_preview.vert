#version 460

// Screen-space quad (4-vertex triangle strip) for one shadow cascade preview tile.
layout(push_constant) uniform PushConstants {
    vec4 rect;        // x0, y0, x1, y1 in NDC
    uint layer;       // cascade
    float depthPower; // contrast, see shadow_preview.frag
} pc;

layout(location = 0) out vec2 outUV;

void main() {
    vec2 corner = vec2(gl_VertexIndex & 1, (gl_VertexIndex >> 1) & 1);
    outUV = corner;
    gl_Position = vec4(mix(pc.rect.xy, pc.rect.zw, corner), 0.0, 1.0);
}
