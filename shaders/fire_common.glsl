// Volumetric fire, shared by the compute passes (set 0) and the path tracer (FIRE_SET = 5).
// Mirrored by src/renderer/fire_renderer.cpp (FireUniforms, FireVolumeUniform, FireLightData).
//
// Every volume is an oriented box. Two representations exist of what is inside it:
//   field    full resolution: the simulation's 3D textures or NanoVDB grids (fire_field.glsl).
//            Only the camera's ray march and the medium pass read it.
//   medium   a coarse copy as optical coefficients, rebuilt every frame (fire_medium.comp):
//            rgb = emitted radiance per unit length, a = extinction. Everything indirect reads
//            this one: shadow rays, the light grid, the path tracer's light sampling. A single
//            hardware-filtered fetch, whatever the source.
// All lengths are world units; coefficients are per world unit; radiance is in renderer units.

#ifndef FIRE_COMMON_GLSL
#define FIRE_COMMON_GLSL

#ifndef FIRE_SET
#define FIRE_SET 0
#endif

#define FIRE_MAX_VOLUMES 8
#define FIRE_CELLS 1024            // emission cells per volume: 8 x 16 x 8
#define FIRE_LUT_SIZE 512
#define FIRE_LUT_MIN 500.0         // kelvin
#define FIRE_LUT_MAX 4500.0

struct FireVolume {
    mat4 worldToBox;     // world -> [0, 1]^3
    mat4 boxToWorld;
    mat4 worldToIndexA;  // VDB: world -> voxel index space of the two frames being blended
    mat4 worldToIndexB;
    vec4 extent;         // xyz = box size, w = voxel size of the field
    vec4 aabbMin;        // xyz = world bounds, w = cell size of the medium / light grid
    vec4 aabbMax;        // w = world units per metre inside the volume
    vec4 temperature;    // x = scale, y = offset (K), z = ambient (K), w = simulation: 1 / burn rate
    vec4 optics;         // x = soot absorption, y = smoke extinction, z = density scale, w = emission scale
    vec4 albedo;         // rgb = smoke albedo, w = phase anisotropy
    vec4 look;           // x = multiple scattering, y = heat distortion, z = VDB blend A -> B
    vec4 gridSize;       // xyz = medium / light grid size
    uvec4 source;        // x = 0 simulation, 1 VDB; y, z = word offset of frames A, B
};

layout(set = FIRE_SET, binding = 0, std140) uniform FireData {
    mat4 viewProj;       // unjittered
    mat4 invViewProj;
    mat4 prevViewProj;
    vec4 cameraPosition; // w = angle subtended by one output pixel
    vec4 sunDirection;   // towards the key light; w = its angular radius
    vec4 sunColor;       // irradiance at normal incidence
    vec4 sky;            // x = intensity, y = 0 gradient / 1 environment cube / 2 weather cube, w = HDR pre-exposure
    vec4 ambientSky;
    vec4 ambientGround;
    vec4 resolution;     // xy = output, zw = ray march
    vec4 rect;           // ray-marched pixels this frame: min xy, max xy
    vec4 prevRect;       // ... last frame
    vec4 quality;        // x = max steps, y = step (voxels), z = light march steps, w = shadow ray steps
    vec4 control;        // x = history blend, y = light grid history blend, z = frame time (s, simulated), w = march divisor
    uvec4 counts;        // x = volumes, y = FIRE_FLAG_*, z = frame number
    FireVolume volumes[FIRE_MAX_VOLUMES];
} fire;

const uint FIRE_FLAG_RASTER_DEPTH = 1u;
const uint FIRE_FLAG_HISTORY = 2u;
const uint FIRE_FLAG_LIGHT_SCENE = 4u;
const uint FIRE_FLAG_SMOKE_SHADOWS = 8u;
const uint FIRE_FLAG_DISTORTION = 16u;
const uint FIRE_FLAG_LIGHT_HISTORY = 32u;
const uint FIRE_FLAG_DENOISE = 64u;

layout(set = FIRE_SET, binding = 4) uniform sampler3D fireMedium[FIRE_MAX_VOLUMES];

// Light sampling table of the fires (fire_cdf.comp).
#ifndef FIRE_LIGHTS_ACCESS
#define FIRE_LIGHTS_ACCESS readonly
#endif
layout(set = FIRE_SET, binding = 9, std430) FIRE_LIGHTS_ACCESS buffer FireLights {
    float volumeCdf[FIRE_MAX_VOLUMES];          // cumulative probability up to and including volume v
    vec4 volumeCentre[FIRE_MAX_VOLUMES];        // xyz = emission centroid (world), w = luminous power (radiance x volume)
    float cellCdf[FIRE_MAX_VOLUMES * FIRE_CELLS]; // cumulative within the volume
    float cellPower[FIRE_MAX_VOLUMES * FIRE_CELLS];
    float totalPower;
} fireLights;

float fireLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Where a ray crosses volume v. False when it misses, or the crossing lies outside (0, tMax).
bool fireIntersect(uint v, vec3 origin, vec3 direction, float tMax, out float t0, out float t1) {
    vec3 o = (fire.volumes[v].worldToBox * vec4(origin, 1.0)).xyz;
    vec3 d = (fire.volumes[v].worldToBox * vec4(direction, 0.0)).xyz;
    // A zero component must not make 0 * infinity = NaN.
    d = mix(d, vec3(1e-12), lessThan(abs(d), vec3(1e-12)));
    vec3 a = -o / d;
    vec3 b = (1.0 - o) / d;
    vec3 lo = min(a, b), hi = max(a, b);
    t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
    t1 = min(min(hi.x, hi.y), min(hi.z, tMax));
    return t1 > t0;
}

// Transmittance of all fire and smoke along a ray. 'jitter' in [0, 1) offsets the samples.
float fireTransmittance(vec3 origin, vec3 direction, float tMax, float jitter, int steps) {
    float depth = 0.0;
    uint count = min(fire.counts.x, uint(FIRE_MAX_VOLUMES));
    steps = clamp(steps, 1, 64);
    for (uint v = 0u; v < count; ++v) {
        float t0, t1;
        if (!fireIntersect(v, origin, direction, tMax, t0, t1)) continue;
        vec3 o = (fire.volumes[v].worldToBox * vec4(origin, 1.0)).xyz;
        vec3 d = (fire.volumes[v].worldToBox * vec4(direction, 0.0)).xyz;
        float dt = (t1 - t0) / float(steps);
        float sum = 0.0;
        for (int i = 0; i < steps; ++i)
            sum += textureLod(fireMedium[nonuniformEXT(v)], o + d * (t0 + (float(i) + jitter) * dt), 0.0).a;
        depth += sum * dt;
        if (depth > 12.0) return 0.0;
    }
    return exp(-depth);
}

// Picks a point to light from, in proportion to the emitted power. 'pdf' is per unit volume (world).
bool fireSampleEmission(vec4 u, vec3 u3, out uint volume, out vec3 position, out vec3 emission, out float pdf) {
    uint count = min(fire.counts.x, uint(FIRE_MAX_VOLUMES));
    volume = 0u;
    position = vec3(0.0);
    emission = vec3(0.0);
    pdf = 0.0;
    if (count == 0u || !(fireLights.totalPower > 0.0)) return false;
    float before = 0.0;
    for (; volume + 1u < count; ++volume) {
        if (u.x < fireLights.volumeCdf[volume]) break;
        before = fireLights.volumeCdf[volume];
    }
    float volumeP = fireLights.volumeCdf[volume] - before;
    // The first cell whose cumulative probability exceeds u.y.
    uint lo = 0u, hi = uint(FIRE_CELLS) - 1u, base = volume * uint(FIRE_CELLS);
    for (int i = 0; i < 10; ++i) {
        uint mid = (lo + hi) >> 1u;
        if (u.y < fireLights.cellCdf[base + mid]) hi = mid;
        else lo = min(mid + 1u, hi);
    }
    float cellP = fireLights.cellCdf[base + hi] - (hi > 0u ? fireLights.cellCdf[base + hi - 1u] : 0.0);
    if (!(volumeP > 0.0) || !(cellP > 0.0)) return false;
    vec3 cell = vec3(hi & 7u, (hi >> 3u) & 15u, hi >> 7u);
    vec3 box = (cell + u3) / vec3(8.0, 16.0, 8.0);
    vec3 size = fire.volumes[volume].extent.xyz;
    position = (fire.volumes[volume].boxToWorld * vec4(box, 1.0)).xyz;
    emission = textureLod(fireMedium[nonuniformEXT(volume)], box, 0.0).rgb;
    pdf = volumeP * cellP * float(FIRE_CELLS) / max(size.x * size.y * size.z, 1e-12);
    return emission.r + emission.g + emission.b > 0.0;
}

float firePhase(float cosTheta, float g) { // Henyey-Greenstein
    float d = max(1.0 + g * g - 2.0 * g * cosTheta, 1e-4);
    return (1.0 - g * g) / (4.0 * 3.14159265 * d * sqrt(d));
}

#endif // FIRE_COMMON_GLSL
