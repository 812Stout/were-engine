// Shared by the path tracing pipeline's stages (pathtrace.rgen/.rchit/.rahit/.rmiss and
// pathtrace_shadow.rmiss): push constants, the ray payload and the random number generator.
//
// Descriptor sets: 0 = per-frame data (same set as the rasterizer, incl. the TLAS at binding 6),
// 1 = materials + textures, 2 = geometry and light sampling tables for hit shaders
// (rt_scene.glsl, pt_lights.glsl), 3 = path tracer images.

#ifndef PT_COMMON_GLSL
#define PT_COMMON_GLSL

#define CUSTOM_PUSH_CONSTANTS
// Mirrors gfx::PathTracePush in src/renderer/path_tracer.cpp (128 bytes).
layout(push_constant) uniform PathTracePush {
    vec4 clearColor;          // rgb = background for camera rays when the sky is hidden
    mat4 prevViewProj;        // previous frame's view-projection (motion vectors)
    uint sampleIndex;         // samples already accumulated (reference mode) / frame counter (reconstruction)
    uint samplesPerFrame;
    uint maxBounces;          // indirect bounces after the camera ray's hit; 0 = direct light only
    uint flags;               // PT_FLAG_*
    uint seed;
    uint debugMode;           // PT_DEBUG_*
    float radianceClamp;      // firefly clamp for indirect contributions, 0 = off (unbiased)
    float sunThreshold;       // environment radiance above this luminance belongs to the sun disc
    uint emissiveTriangleCount;
    float emissivePower;      // sum over emissive triangles of luminance(emission) * area
    float emissiveSelectProbability; // chance of sampling an emissive triangle instead of a point light
    uint bounceLimits;        // bits 0-15: first bounce Russian roulette may end a path at;
                              // bits 16-31: last path vertex (bounce) that importance-samples the environment
} pc;

const uint PT_FLAG_SUN_NEE = 1u;          // sample the sun directly at every path vertex
const uint PT_FLAG_SUN_MIS = 2u;          // combine sun sampling and BSDF sampling (power heuristic)
const uint PT_FLAG_RUSSIAN_ROULETTE = 4u;
const uint PT_FLAG_SHOW_SKY = 8u;         // camera rays that miss show the environment
const uint PT_FLAG_ENVIRONMENT = 16u;     // an environment map is loaded
const uint PT_FLAG_ENV_NEE = 32u;         // importance-sample the environment map (with MIS)
const uint PT_FLAG_EMISSIVE_NEE = 64u;    // sample emissive triangles explicitly (with MIS)
const uint PT_FLAG_POWER_LIGHTS = 128u;   // pick point lights by estimated contribution (else uniformly)
const uint PT_FLAG_RECONSTRUCT = 256u;    // write the denoiser's G-buffer and demodulated illumination
const uint PT_FLAG_JITTER = 512u;         // sub-pixel jitter of camera rays
const uint PT_FLAG_RIS = 1024u;           // resampled importance sampling of emissive triangles; bits 16-21: candidates
const uint PT_FLAG_RR_GUIDES = 2048u;     // DLSS Ray Reconstruction: radiance + its guide buffers, Halton jitter
const uint PT_FLAG_SPLIT = 4096u;         // reconstruction: separate specular signal (else everything is "diffuse")
const uint PT_FLAG_HALTON = 8192u;        // reconstruction: Halton frame jitter as for DLSS-RR
const uint PT_FLAG_RR_CLAMP_COLOR = 4194304u;   // diagnostic (WERE_RR_SANITIZE bit 1): RR colour input <= fp16 max
const uint PT_FLAG_RR_SKY_NORMAL = 8388608u;    // diagnostic (WERE_RR_SANITIZE bit 2): sky pixels get a unit normal
const uint PT_FLAG_WEATHER = 16384u;      // weather sky / clouds / wet surfaces (set 4, weather_common.glsl)

const uint PT_DEBUG_NONE = 0u;
const uint PT_DEBUG_ALBEDO = 1u;
const uint PT_DEBUG_NORMAL = 2u;
const uint PT_DEBUG_GEOMETRY_NORMAL = 3u;
const uint PT_DEBUG_ROUGHNESS = 4u;
const uint PT_DEBUG_METALLIC = 5u;
const uint PT_DEBUG_EMISSIVE = 6u;
const uint PT_DEBUG_RAY_COUNT = 7u;
const uint PT_DEBUG_DEPTH = 8u;
const uint PT_DEBUG_DIRECT = 9u;     // emission + direct light at the first hit (full paths traced)
const uint PT_DEBUG_INDIRECT = 10u;  // everything else
const uint PT_DEBUG_INSTANCE = 11u;  // instance / geometry of the first hit (closest hit writes the colour)

#include "common.glsl"

layout(set = 1, binding = 2) uniform sampler2D textures[];

// One payload type for every ray. Radiance rays get the surface at the closest hit back;
// shadow rays only use hitT (the shadow miss shader sets it negative = unoccluded).
// GPU safety (2026-11-15): traversal runs the any-hit shader once per non-opaque candidate along a
// ray, with no bound the shader controls. Bistro has 36x Sponza's non-opaque (alpha-tested
// foliage, glass) triangles; a ray grazing a dense canopy could visit thousands. Past this many
// candidates the ray accepts the current one and stops (a negligible error on such rare rays,
// instead of unbounded GPU work). Not proven to be the cause of the Bistro GPU timeouts.
const uint kMaxAnyHitInvocations = 256u;

struct HitPayload {
    vec3 position;        // world space hit point
    float hitT;           // distance along the ray, < 0 = miss
    vec3 normal;          // shading normal (normal map applied), on the side the ray came from
    float roughness;
    vec3 geometryNormal;  // true triangle normal, on the side the ray came from
    float metallic;
    vec3 baseColor;
    uint rngState;        // in/out: the any-hit shader draws from it for stochastic transparency
    vec3 emissive;        // radiance emitted towards the ray origin; the environment radiance on a miss
    uint anyHitCount;     // any-hit shader invocations along this ray (capped: kMaxAnyHitInvocations)
    float coneWidth;      // in: ray cone width at the origin; out: at the hit (texture LOD selection)
    float coneSpread;     // in: cone spread angle (radians)
    uint shadowLight;     // in, shadow rays: 1 + index of the point light the ray goes to, 0 = none;
                          // out, radiance rays: the hit's material index | HIT_TRANSMISSIVE (same slot:
                          // a radiance ray never reads it as input, and the payload stays small)
    float emissiveWeight; // out: luminance of the hit material's emissive factor (emitter sampling pdf)
};

const uint HIT_TRANSMISSIVE = 0x80000000u;
const uint HIT_MATERIAL_MASK = 0x7FFFFFFFu;

// Fresnel reflectance of a smooth dielectric interface (unpolarised), cosI = cosine of the
// incident angle, eta = n_transmitted / n_incident. 1 under total internal reflection.
float fresnelDielectric(float cosI, float eta) {
    float c = clamp(abs(cosI), 0.0, 1.0);
    float g2 = eta * eta - 1.0 + c * c;
    if (g2 <= 0.0) return 1.0;
    float g = sqrt(g2);
    float a = (g - c) / (g + c);
    float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// --- random numbers: PCG hash (Jarzynski & Olano, "Hash Functions for GPU Rendering") ---------

uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Uniform in [0, 1).
float randomFloat(inout uint state) {
    state = pcgHash(state);
    return float(state >> 8u) * (1.0 / 16777216.0);
}

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// The alpha every renderer path tests and blends with: base colour texture alpha times the
// material factor times the vertex colour alpha (when vertex colours are enabled). The
// rasterizer's main pass and shadow pass and the ray tracing any-hit shader / ray queries use
// the same definition so masked surfaces have the same shape everywhere.
float materialAlpha(Material material, float textureAlpha, float vertexAlpha) {
    float alpha = textureAlpha * material.baseColorFactor.a;
    if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) alpha *= vertexAlpha;
    return alpha;
}

#endif // PT_COMMON_GLSL
