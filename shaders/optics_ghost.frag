#version 460
#extension GL_GOOGLE_include_directive : require
#include "optics_common.glsl"

// How bright a ghost is follows from conservation of energy: light that entered through some area of
// the lens is spread over the area of sensor it lands on. Both areas come from the derivatives of the
// entry point across the pixel.
layout(location = 0) in vec2 inPupil;
layout(location = 1) in vec2 inStop;
layout(location = 2) in float inClip;
layout(location = 3) in float inAlive;
layout(location = 4) in vec3 inColor;
layout(location = 0) out vec4 outColor;

void main() {
    if (inAlive < 0.999) discard;
    vec2 dx = dFdx(inPupil), dy = dFdy(inPupil);
    float pupilArea = abs(dx.x * dy.y - dx.y * dy.x);                                     // mm^2 per pixel
    vec2 pixel = 2.0 * optics.sensor.xy / optics.resolution.zw;
    float gain = min(pupilArea / (pixel.x * pixel.y), 30.0);                              // caustics are finite: the sun is a disc
    float N = max(optics.lens.x, 2.0);
    // Sensor illuminance back to the scene radiance that would have caused it: L = E 4 N^2 / pi.
    float scale = gain * 4.0 * N * N / OPTICS_PI;

    // The aperture's shape: a polygon whose blades may bulge towards a circle.
    float blades = max(optics.lens.y, 3.0), sector = 2.0 * OPTICS_PI / blades;
    float angle = atan(inStop.y, inStop.x) + optics.lens.z;
    float local = mod(angle, sector) - 0.5 * sector;
    float edge = mix(cos(0.5 * sector) / cos(local), 1.0, clamp(optics.lens.w, 0.0, 1.0));
    float r = length(inStop) / edge;
    float soft = max(fwidth(r), 0.02);
    float mask = (1.0 - smoothstep(1.0 - soft, 1.0 + soft, r)) * (1.0 - smoothstep(0.94, 1.0, inClip));
    outColor = vec4(inColor * (scale * mask), 0.0);
}
