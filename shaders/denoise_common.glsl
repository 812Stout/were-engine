// Shared by the spatiotemporal denoiser's compute passes (denoise_*.comp). The structure is
// SVGF (Schied et al., "Spatiotemporal Variance-Guided Filtering", HPG 2017), run on two
// signals: the light that reached the camera ray's hit through its diffuse lobe and through its
// specular lobe, each demodulated by its own albedo (Phase 6). The specular signal is
// reprojected through the reflected point (the virtual image a glossy surface shows) and
// filtered with a kernel limited by the surface's roughness, so reflections neither smear with
// the surface nor blur. One deliberate change from SVGF: the temporal history stores the
// UNFILTERED illumination, accumulated with
// weight 1/n up to a history cap. A still camera therefore converges to the same mean the
// reference accumulation computes, and the spatial filter's edge-stopping uses the variance of
// that mean (sample variance / n), so it fades out as the history grows instead of blurring a
// converged image.
//
// Images (set 0, all in GENERAL layout; "current"/"previous" swap every frame by using one of
// two descriptor sets):
//    0 noisy illumination (path tracer output, demodulated, rgb; a = rays per path)
//    1 albedo   2 emission   3/4 normal + depth current/previous   5 motion
//    6/7 history current/previous: rgb = illumination mean, a = second moment of its luminance
//        (the first moment is the luminance of rgb). 32-bit: an 11-bit mantissa would stall a
//        1/n running mean long before n reaches the history cap.
//    8/9 history lengths current/previous: r = diffuse illumination (surface-validated), g =
//        radiance and albedo (the pixel's own history whenever nothing moved), b = specular
//   10 filter images [4] (ping-pong; rgb = illumination, a = variance): 0/1 diffuse, 2/3 specular
//   11 output: the HDR scene target (also the previous frame's final image, read by TAA)
//   12 statistics counters   13/14 albedo history   15/16 radiance history
//   17 specular samples (rgb demodulated, a = mirror hit distance)   18 specular albedo (a = roughness)
//   19 specular motion (xy = offset of the reflected point, z = hit distance)
//   20/21 specular history (rgb mean, a = second luminance moment; 16-bit, capped at 64 frames)
//   22/23 specular albedo history
// Mirrors gfx::DenoisePush in src/renderer/denoiser.cpp.

#ifndef DENOISE_COMMON_GLSL
#define DENOISE_COMMON_GLSL

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba32f) uniform readonly image2D noisyImage;
layout(set = 0, binding = 1, rgba8) uniform readonly image2D albedoImage;
layout(set = 0, binding = 2, rgba16f) uniform readonly image2D emissionImage;
layout(set = 0, binding = 3, rg32ui) uniform readonly uimage2D normalDepthImage;
layout(set = 0, binding = 4, rg32ui) uniform readonly uimage2D prevNormalDepthImage;
layout(set = 0, binding = 5, rgba16f) uniform readonly image2D motionImage;
layout(set = 0, binding = 6, rgba32f) uniform image2D historyImage;
layout(set = 0, binding = 7, rgba32f) uniform readonly image2D prevHistoryImage;
layout(set = 0, binding = 8, rgba16f) uniform image2D lengthImage; // r = diffuse, g = radiance, b = specular history length
layout(set = 0, binding = 9, rgba16f) uniform readonly image2D prevLengthImage;
layout(set = 0, binding = 10, rgba16f) uniform image2D filterImages[4];
layout(set = 0, binding = 11, rgba16f) uniform image2D outputImage;
// Per-frame counters written by the temporal pass (3 slots, read back two frames later):
// surface pixels, pixels whose history was reprojected, sum of history lengths, unused.
layout(set = 0, binding = 12, std430) buffer DenoiseStats {
    uint stats[];
};
// Albedo averaged over the jittered samples (exponential, for short histories) and the
// remodulated radiance albedo * illumination + emission averaged with 1/n: for a still camera
// exactly the mean the reference accumulation computes (current / previous).
layout(set = 0, binding = 13, rgba16f) uniform image2D albedoHistoryImage;
layout(set = 0, binding = 14, rgba16f) uniform readonly image2D prevAlbedoHistoryImage;
layout(set = 0, binding = 15, rgba32f) uniform image2D radianceHistoryImage;
layout(set = 0, binding = 16, rgba32f) uniform readonly image2D prevRadianceHistoryImage;
layout(set = 0, binding = 17, rgba16f) uniform readonly image2D noisySpecularImage;
layout(set = 0, binding = 18, rgba8) uniform readonly image2D specularAlbedoImage;
layout(set = 0, binding = 19, rgba16f) uniform readonly image2D specularMotionImage;
layout(set = 0, binding = 20, rgba16f) uniform image2D specularHistoryImage;
layout(set = 0, binding = 21, rgba16f) uniform readonly image2D prevSpecularHistoryImage;
layout(set = 0, binding = 22, rgba16f) uniform image2D specularAlbedoHistoryImage;
layout(set = 0, binding = 23, rgba16f) uniform readonly image2D prevSpecularAlbedoHistoryImage;

layout(push_constant) uniform DenoisePush {
    vec4 cameraPosition;  // xyz
    vec4 rayOrigin;       // xyz: direction through the image corner, scaled to unit view depth
    vec4 rayDx;           // xyz: change of that direction per pixel in x
    vec4 rayDy;           // xyz: ... in y
    uint flags;           // DN_FLAG_*
    uint stepSize;        // a-trous: pixel distance between taps
    uint historyCap;      // history length limit where the camera is still
    uint movingHistoryCap;// ... and where the surface moved on screen
    float phiColor;       // luminance edge-stopping strength (in standard deviations)
    float phiNormal;      // normal edge-stopping exponent
    float phiDepth;       // plane-distance edge-stopping tolerance (in pixel footprints)
    float depthTolerance; // history rejection: relative depth difference
    float normalTolerance;// history rejection: minimum cosine between normals
    float taaBlend;       // weight of the current frame in temporal anti-aliasing
    float splitX;         // comparison mode: raw left of this pixel column, denoised right
    uint mode;            // composite: DN_MODE_*
    uint sourceIndex;     // which filter image a pass reads (a-trous / composite / TAA)
    uint statsSlot;       // which 4-counter slot of 'stats' this frame's temporal pass fills
    // (pad1 / pad2 follow)
    uint pad1;
    uint pad2;
} pc;

const uint DN_FLAG_TEMPORAL = 1u;       // reproject and accumulate history
const uint DN_FLAG_SPATIAL = 2u;        // a-trous filtering
const uint DN_FLAG_RESET = 4u;          // discard all history this frame
const uint DN_FLAG_WIDE_KERNEL = 8u;    // 5x5 a-trous kernel (else 3x3)
const uint DN_FLAG_TAA = 16u;           // temporal anti-aliasing of the composite
const uint DN_FLAG_COMPARE = 32u;       // split screen raw | denoised
const uint DN_FLAG_TO_FILTER = 64u;     // composite writes filterImages[1 - sourceIndex] (TAA follows)
const uint DN_FLAG_SPECULAR = 128u;     // a separate specular signal is present (else it is zero: skipped)

const uint DN_MODE_FINAL = 0u;
const uint DN_MODE_RAW = 1u;            // this frame's samples, no reconstruction
const uint DN_MODE_TEMPORAL = 2u;       // temporal accumulation only
const uint DN_MODE_VARIANCE = 3u;       // variance estimate (heat map)
const uint DN_MODE_HISTORY = 4u;        // history length (heat map)
const uint DN_MODE_MOTION = 5u;         // motion vectors

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 unpackNormal(uint packed) {
    vec2 e = unpackSnorm2x16(packed);
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * vec2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
    return normalize(n);
}

struct GSample {
    vec3 normal;
    float depth; // view depth, 0 = background (no surface)
};

GSample loadG(ivec2 p) {
    uvec2 v = imageLoad(normalDepthImage, p).xy;
    GSample g;
    g.normal = unpackNormal(v.x);
    g.depth = uintBitsToFloat(v.y);
    return g;
}

GSample loadPrevG(ivec2 p) {
    uvec2 v = imageLoad(prevNormalDepthImage, p).xy;
    GSample g;
    g.normal = unpackNormal(v.x);
    g.depth = uintBitsToFloat(v.y);
    return g;
}

// World position of the surface seen through pixel p at view depth z (pixel centre).
vec3 worldPosition(ivec2 p, float z) {
    vec3 ray = pc.rayOrigin.xyz + (float(p.x) + 0.5) * pc.rayDx.xyz + (float(p.y) + 0.5) * pc.rayDy.xyz;
    return pc.cameraPosition.xyz + ray * z;
}

bool insideImage(ivec2 p, ivec2 size) {
    return all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, size));
}

vec3 heatColor(float t) {
    t = clamp(t, 0.0, 1.0);
    return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}

#endif // DENOISE_COMMON_GLSL
