#version 460

// Fullscreen triangle on the far plane (depth 1). Drawn after opaque geometry with a
// LESS_OR_EQUAL depth test, so only pixels nothing else covered are shaded.
layout(location = 0) out vec2 outNdc;

void main() {
    vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    outNdc = uv * 2.0 - 1.0;
    gl_Position = vec4(outNdc, 1.0, 1.0);
}
