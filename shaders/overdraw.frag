#version 460

// Overdraw visualization: every shaded fragment adds 1 to the red channel of the HDR target
// (additive blending). tonemap.frag turns the count into a heat map.
layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(1.0, 0.0, 0.0, 0.0);
}
