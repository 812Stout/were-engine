#version 460
#extension GL_GOOGLE_include_directive : require
#include "optics_common.glsl"

// Lens flare ghosts: sunlight that reflects twice between the glass surfaces of the lens before it
// reaches the sensor (Hullin et al. 2011, "Physically-Based Real-Time Lens Flare Rendering"). One
// instance is one pair of surfaces in one colour; its vertices are rays, spread over the front of the
// lens, traced through the actual lens to where they land on the sensor.
layout(location = 0) out vec2 outPupil;     // where the ray entered (mm)
layout(location = 1) out vec2 outStop;      // where it passed the aperture stop (1 = its edge)
layout(location = 2) out float outClip;     // largest height over any surface's aperture (<= 1 passes)
layout(location = 3) out float outAlive;
layout(location = 4) out vec3 outColor;

const float kWavelength[3] = {610.0, 550.0, 465.0}; // nm, of the red, green and blue channels

float indexAt(float n, float dispersion, int channel) { return n + dispersion * (550.0 - kWavelength[channel]) / 145.0; }

// Reflectance of a surface between media n0 and n2 with a quarter-wave coating for 'centre' nm.
float reflectance(float cosine, float wavelength, float centre, float n0, float n2) {
    float s0 = sqrt(max(1.0 - cosine * cosine, 1e-6)), s2 = s0 * n0 / n2;
    if (s2 >= 0.999) return 1.0;
    float c0 = sqrt(1.0 - s0 * s0), c2 = sqrt(1.0 - s2 * s2);
    if (centre <= 0.0 || optics.flare.z < 0.5) { // bare or cemented glass
        float rs = (n0 * c0 - n2 * c2) / (n0 * c0 + n2 * c2), rp = (n2 * c0 - n0 * c2) / (n2 * c0 + n0 * c2);
        return 0.5 * (rs * rs + rp * rp);
    }
    float n1 = max(sqrt(n0 * n2), 1.38), s1 = min(s0 * n0 / n1, 0.999), c1 = sqrt(1.0 - s1 * s1); // MgF2
    float phase = 4.0 * OPTICS_PI * n1 * (centre / (4.0 * n1)) * c1 / wavelength;
    float rs01 = (n0 * c0 - n1 * c1) / (n0 * c0 + n1 * c1), rp01 = (n1 * c0 - n0 * c1) / (n1 * c0 + n0 * c1);
    float rs12 = (n1 * c1 - n2 * c2) / (n1 * c1 + n2 * c2), rp12 = (n2 * c1 - n1 * c2) / (n2 * c1 + n1 * c2);
    float c = cos(phase);
    float Rs = (rs01 * rs01 + rs12 * rs12 + 2.0 * rs01 * rs12 * c) / (1.0 + rs01 * rs01 * rs12 * rs12 + 2.0 * rs01 * rs12 * c);
    float Rp = (rp01 * rp01 + rp12 * rp12 + 2.0 * rp01 * rp12 * c) / (1.0 + rp01 * rp01 * rp12 * rp12 + 2.0 * rp01 * rp12 * c);
    float R = 0.5 * (Rs + Rp);
    return optics.flare.z > 1.5 ? 0.3 * R : R; // multi-coated
}

void main() {
    uint ghostIndex = uint(gl_InstanceIndex) / 3u;
    int channel = gl_InstanceIndex % 3;
    LensGhost ghost = lensData.ghosts[ghostIndex];

    // Two triangles per cell of the grid of rays.
    const uvec2 kCorner[6] = {uvec2(0, 0), uvec2(1, 0), uvec2(0, 1), uvec2(0, 1), uvec2(1, 0), uvec2(1, 1)};
    uint cell = uint(gl_VertexIndex) / 6u;
    vec2 grid = vec2(uvec2(cell % kFlareGrid, cell / kFlareGrid) + kCorner[gl_VertexIndex % 6]) / float(kFlareGrid);

    // The sun's place on the sensor, so that the edges of the image are the edges of the lens's field.
    vec2 slope = -optics.sunNdc.xy * optics.sensor.xy / optics.sensor.z;
    // The part of the front element whose light gets past the aperture stop.
    float front = lensData.surfaces[0].semiAperture;
    float stop = 8.55 * min(2.0 / optics.lens.x, 1.0);
    float a = abs(ghost.stopA) > 0.02 ? ghost.stopA : 0.02;
    vec2 centre = -ghost.stopB / a * slope;
    float extent = 1.5 * stop / abs(a);
    vec2 lo = max(centre - extent, vec2(-front)), hi = min(centre + extent, vec2(front));
    vec2 pupil = mix(lo, max(hi, lo + 0.01), grid);

    vec3 p = vec3(pupil, lensData.surfaces[0].z - 1.0);
    vec3 d = normalize(vec3(slope, 1.0));
    float weight = 1.0, clip_ = 0.0, alive = 1.0;
    vec2 stopPosition = vec2(0.0);
    int count = min(int(lensData.surfaceCount), 16);
    int first = int(ghost.first), second = int(ghost.second);

    int k = 0, step_ = 1, reflections = 0;
    // At most: forward to 'first', back to 'second', forward to the end.
    for (int i = 0; i < 48 && k >= 0 && k < count; ++i) {
        LensSurface s = lensData.surfaces[k];
        if (abs(d.z) < 1e-4) { alive = 0.0; break; }
        if (s.radius == 0.0) { // the aperture stop
            p += d * ((s.z - p.z) / d.z);
            stopPosition = p.xy / stop;
            k += step_;
            continue;
        }
        vec3 toPoint = p - vec3(0.0, 0.0, s.z + s.radius);
        float b = dot(toPoint, d), disc = b * b - dot(toPoint, toPoint) + s.radius * s.radius;
        if (disc < 0.0) { alive = 0.0; break; }
        p += d * (-b - (s.radius * d.z > 0.0 ? 1.0 : -1.0) * sqrt(disc));
        clip_ = max(clip_, length(p.xy) / s.semiAperture);
        vec3 n = (p - vec3(0.0, 0.0, s.z + s.radius)) / abs(s.radius);
        if (dot(n, d) > 0.0) n = -n;
        float before = indexAt(s.nBefore, s.dispersion, channel), after = indexAt(s.nAfter, s.dispersionAfter, channel);
        float n0 = d.z > 0.0 ? before : after, n2 = d.z > 0.0 ? after : before;
        float R = reflectance(-dot(n, d), kWavelength[channel], s.coating, n0, n2);
        if ((reflections == 0 && k == first) || (reflections == 1 && k == second)) {
            d = reflect(d, n);
            weight *= R;
            ++reflections;
            step_ = -step_;
        } else {
            d = refract(d, n, n0 / n2);
            if (dot(d, d) < 0.5) { alive = 0.0; break; }
            weight *= 1.0 - R;
        }
        k += step_;
    }
    if (reflections != 2 || d.z < 1e-3) alive = 0.0;
    else p += d * ((optics.sensor.w - p.z) / d.z);

    // The image a lens forms is upside down; the sensor's is turned back.
    vec2 ndc = -p.xy / optics.sensor.xy;
    if (any(isnan(ndc)) || any(greaterThan(abs(ndc), vec2(50.0)))) { alive = 0.0; ndc = vec2(0.0); }
    gl_Position = vec4(ndc, 0.0, 1.0);
    outPupil = pupil;
    outStop = stopPosition;
    outClip = clip_;
    outAlive = alive;
    outColor = vec3(0.0);
    outColor[channel] = weight * optics.sunColor[channel] * sunState.visibility * optics.flare.x;
    // Nothing to see: collapse the instance.
    if (sunState.visibility <= 0.001 || optics.sunNdc.z < 0.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
}
