// Raster G-buffer encoding shared by the scene pass (mesh_pbr.frag) and every pass that reads it
// (raster_gbuffer.h). Normal + roughness + AO: RGBA16F, octahedral normal in rg.

#ifndef GBUFFER_COMMON_GLSL
#define GBUFFER_COMMON_GLSL

vec2 octWrap(vec2 v) {
    return (1.0 - abs(v.yx)) * vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

// Unit vector -> [-1, 1]^2.
vec2 encodeOctahedral(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    vec2 e = n.z >= 0.0 ? n.xy : octWrap(n.xy);
    return e;
}

vec3 decodeOctahedral(vec2 e) {
    vec3 n = vec3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = clamp(-n.z, 0.0, 1.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}

// UV-space offset from this pixel to where the same surface point was in the previous frame.
// Hi-Z texel covering a full-resolution pixel. The pyramid's levels have floor(size / 2) texels
// and the reduction folds an odd source row/column into the last texel, so texel i of level L
// covers pixels [i * 2^L, (i + 1) * 2^L), and the last texel everything to the edge. Mapping
// through UV (uv * levelSize) would not be conservative for odd sizes.
ivec2 hizTexel(ivec2 pixel, int level, ivec2 levelSize) {
    return min(pixel >> level, levelSize - 1);
}

vec2 motionFromClip(vec4 currentClip, vec4 previousClip) {
    vec2 current = currentClip.xy / currentClip.w;
    vec2 previous = previousClip.xy / previousClip.w;
    return (previous - current) * 0.5;
}

#endif
