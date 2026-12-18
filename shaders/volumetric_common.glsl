// Volumetric light scattering (volumetric_lighting.h): single scattering in participating media,
// integrated along the camera rays at reduced resolution. Set 3 of its passes. Mirrors
// VolumetricUniforms in src/renderer/volumetric_lighting.cpp (std140).
//
// Media: localized dust volumes (boxes, optionally only where a point is enclosed by geometry), a
// homogeneous outdoor haze, and the air and mist of the weather (its sunlit part near the camera is
// handed over by the weather composite, so nothing is counted twice).
#ifndef VOLUMETRIC_COMMON_GLSL
#define VOLUMETRIC_COMMON_GLSL

const int kMaxVolumes = 4;
const float kVolPi = 3.14159265;
const float kSkyDistance = 60000.0; // fits a half float

struct DustVolume {
    vec4 minFeather; // xyz min corner, w feather (scene units)
    vec4 maxSigma;   // xyz max corner, w extinction (1 / scene unit)
    vec4 albedo;     // rgb single scattering albedo, w 1 = only where enclosed
    vec4 gain;       // x sun, y lamps, z sky; 1 = physical
};

layout(set = 3, binding = 0, std140) uniform VolumetricData {
    mat4 invViewProj;
    mat4 prevViewProj;
    vec4 cameraPosition;     // w scene units per metre
    vec4 prevCameraPosition; // w history scale: this frame's storage scale / the last one's
    vec4 resolution;         // xy full, zw reduced
    vec4 medium;             // x haze extinction (1 / scene unit), y Henyey-Greenstein g, z sun intensity, w lamp intensity
    vec4 range;              // x furthest haze sample (scene units), y storage scale, z HDR pre-exposure, w sky intensity
    vec4 temporal;           // x longest history (frames), y 1 = history valid, z time (s), w density variation 0..1
    uvec4 counts;            // x dust samples, y haze samples, z lamp samples, w sky samples
    uvec4 state;             // x frame, y volumes, z resolution divisor, w VOL_FLAG_*
    DustVolume volumes[kMaxVolumes];
} vol;

const uint VOL_FLAG_AIR = 1u;          // the weather handed over its sunlit air in front of 'range.x'
const uint VOL_FLAG_ENCLOSURE = 2u;    // the enclosure grid is filled
const uint VOL_FLAG_ENVIRONMENT = 4u;  // an HDR environment is loaded
const uint VOL_FLAG_SHADOW_MAPS = 8u;  // the cascades were rendered this frame

float volLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

vec3 volViewDirection(vec2 uv) {
    vec4 target = vol.invViewProj * vec4(uv * 2.0 - 1.0, 0.5, 1.0);
    return normalize(target.xyz / target.w - vol.cameraPosition.xyz);
}

// Henyey-Greenstein; nu = cosine between the view ray and the direction towards the light.
float volPhase(float nu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * kVolPi * pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5));
}

uint volHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}
float volRandom(inout uint state) {
    state = volHash(state);
    return float(state >> 8u) * (1.0 / 16777216.0);
}
// Interleaved gradient noise, shifted by the golden ratio every frame.
float volDither(ivec2 pixel, uint frameIndex) {
    float n = fract(52.9829189 * fract(dot(vec2(pixel), vec2(0.06711056, 0.00583715))));
    return fract(n + float(frameIndex & 1023u) * 0.61803399);
}

// Where a ray crosses the dust volumes: the first entry and the last exit (exit < entry: none).
vec2 volDustSpan(vec3 o, vec3 d) {
    vec2 span = vec2(1e30, -1e30);
    vec3 inv = 1.0 / mix(d, vec3(1e-6), lessThan(abs(d), vec3(1e-6)));
    for (int i = 0; i < int(vol.state.y); ++i) {
        vec3 a = (vol.volumes[i].minFeather.xyz - o) * inv, b = (vol.volumes[i].maxSigma.xyz - o) * inv;
        vec3 lo = min(a, b), hi = max(a, b);
        float t0 = max(max(lo.x, lo.y), max(lo.z, 0.0)), t1 = min(hi.x, min(hi.y, hi.z));
        if (t1 > t0) span = vec2(min(span.x, t0), max(span.y, t1));
    }
    return span;
}
bool volIsSky(float surface) { return surface >= kSkyDistance * 0.99; }
// The distance by which two pixels are compared. What they look through decides how alike their
// scattered light is, not what lies behind it: past the dust all surfaces are much the same (a window
// full of leaves), past the range of the haze they are all the same - except the sky, whose radiance
// already contains the sunlit air.
float volGuideDistance(float surface, float dustExit) {
    float beyond = clamp((surface - max(dustExit, 0.0)) / vol.range.x, 0.0, 1.0);
    if (dustExit > 0.0 && surface > dustExit) return dustExit * (1.0 + 0.15 * beyond + (volIsSky(surface) ? 0.1 : 0.0));
    return volIsSky(surface) ? 2.0 * vol.range.x : min(surface, vol.range.x);
}

#endif
