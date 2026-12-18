// Screen-space lighting (hybrid stage 2): resources shared by the SSILVB, SSR and indirect resolve
// passes (src/renderer/screen_space_lighting.cpp). One descriptor set (set 2); two copies of it
// swap the temporal histories every frame. Every image stays in GENERAL except the G-buffer
// (SHADER_READ_ONLY) and depth (DEPTH_READ_ONLY).
//
// Radiance values (radiance history, SSILVB, SSR) are pre-exposed with the exposure of the frame
// that wrote them; readers rescale by exposure.z (this frame's pre-exposure / the previous one's).

#ifndef SSL_COMMON_GLSL
#define SSL_COMMON_GLSL

#include "gbuffer_common.glsl"

#define SSL_SET 2

layout(set = SSL_SET, binding = 0, std140) uniform SslData {
    mat4 view;
    mat4 invView;
    mat4 proj;
    mat4 invProj;
    mat4 viewProj;
    mat4 invViewProj;
    mat4 prevViewProj;
    vec4 cameraPosition; // xyz
    vec4 screen;         // full resolution: w, h, 1 / w, 1 / h
    vec4 halfScreen;     // SSILVB resolution: w, h, 1 / w, 1 / h
    uvec4 frameInfo;     // x frame number, y SSL_FLAG_*, z debug mode, w Hi-Z levels
    vec4 gi;             // x radius (m), y thickness (m), z steps per side, w slices
    vec4 gi2;            // x intensity, y max sample luminance (pre-exposed), z max radius (px), w unused
    vec4 ssrParams;      // x roughness cutoff, y thickness (m), z max iterations, w unused
    vec4 exposure;       // x pre-exposure, y previous pre-exposure, z x / y, w unused
} ssl;

const uint SSL_FLAG_HISTORY = 1u;   // last frame ran these passes with a continuous G-buffer history
const uint SSL_FLAG_SSILVB = 2u;
const uint SSL_FLAG_SSR = 4u;
const uint SSL_FLAG_TEMPORAL = 8u;
const uint SSL_FLAG_DENOISE = 16u;

// Debug modes (frameInfo.z), mirror ScreenSpaceLighting::DebugMode.
const uint SSL_DEBUG_NONE = 0u;
const uint SSL_DEBUG_GI = 1u;
const uint SSL_DEBUG_VISIBILITY = 2u;
const uint SSL_DEBUG_BENT_NORMAL = 3u;
const uint SSL_DEBUG_SSR = 4u;
const uint SSL_DEBUG_SSR_CONFIDENCE = 5u;
const uint SSL_DEBUG_DIFFUSE = 6u;
const uint SSL_DEBUG_SPECULAR = 7u;

layout(set = SSL_SET, binding = 1) uniform sampler2D sslDepth;
layout(set = SSL_SET, binding = 2) uniform sampler2D sslNormal;   // oct normal, roughness, AO
layout(set = SSL_SET, binding = 3) uniform sampler2D sslMaterial; // base colour, metallic
layout(set = SSL_SET, binding = 4) uniform sampler2D sslMotion;
layout(set = SSL_SET, binding = 5) uniform sampler2D sslHiZ;      // min (r) / max (g) depth pyramid
layout(set = SSL_SET, binding = 6) uniform sampler2D sslPrevHiZ;  // last frame's pyramid (level 0 = its depth)
layout(set = SSL_SET, binding = 7) uniform sampler2D sslPrevRadiance; // last frame's lit opaque image (bilinear)

bool sslHistory() { return (ssl.frameInfo.y & SSL_FLAG_HISTORY) != 0u; }

// Position from a UV and device depth, in view space (camera at the origin, looking down -z).
vec3 viewPositionAt(vec2 uv, float depth) {
    vec4 p = ssl.invProj * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return p.xyz / p.w;
}

vec3 worldPositionAt(vec2 uv, float depth) {
    vec4 p = ssl.invViewProj * vec4(uv * 2.0 - 1.0, depth, 1.0);
    return p.xyz / p.w;
}

// Screen UV and device depth of a view-space point.
vec3 projectView(vec3 p) {
    vec4 c = ssl.proj * vec4(p, 1.0);
    return vec3(c.xy / c.w * 0.5 + 0.5, c.z / c.w);
}

float sslLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// Interleaved gradient noise (Jimenez 2014), decorrelated per frame by a golden-ratio offset.
float sslNoise(vec2 pixel, uint salt) {
    float n = fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
    return fract(n + float((ssl.frameInfo.x + salt * 7u) % 64u) * 0.61803398875);
}

// Last frame's lit radiance where a surface seen at 'uv' this frame was then (its motion vector),
// rescaled to this frame's exposure. Returns false outside last frame's image or without history.
bool previousRadiance(vec2 uv, out vec3 radiance) {
    radiance = vec3(0.0);
    if (!sslHistory()) return false;
    vec2 prevUv = uv + textureLod(sslMotion, uv, 0.0).xy;
    if (any(lessThan(prevUv, vec2(0.0))) || any(greaterThan(prevUv, vec2(1.0)))) return false;
    radiance = textureLod(sslPrevRadiance, prevUv, 0.0).rgb * ssl.exposure.z;
    return true;
}

// Linear view depth (positive) from device depth.
float linearDepth(float depth) {
    vec4 p = ssl.invProj * vec4(0.0, 0.0, depth, 1.0);
    return -p.z / p.w;
}

// Disocclusion test for temporal reprojection: does last frame's depth at prevUv belong to the
// surface at worldPos? (relative view-depth tolerance)
bool historyMatches(vec3 worldPos, vec2 prevUv, float tolerance) {
    if (any(lessThan(prevUv, vec2(0.0))) || any(greaterThan(prevUv, vec2(1.0)))) return false;
    vec4 prevClip = ssl.prevViewProj * vec4(worldPos, 1.0);
    float expected = prevClip.z / prevClip.w;
    float stored = textureLod(sslPrevHiZ, prevUv, 0.0).r;
    float a = linearDepth(expected), b = linearDepth(stored);
    return abs(a - b) <= tolerance * max(a, 1e-3);
}

#endif // SSL_COMMON_GLSL
