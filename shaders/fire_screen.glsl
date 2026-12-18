// The fire's screen-space images (ray march -> temporal -> filter -> composite), set 0.
// colour: rgb = radiance in renderer units, a = transmittance
// info:   x = optical path difference (x 1e4, the heat haze), y = distance of the fire,
//         z = distance of the scene behind it, w = VDB/simulation volume index + 1 (0 = none)
#ifndef FIRE_SCREEN_GLSL
#define FIRE_SCREEN_GLSL

layout(set = FIRE_SET, binding = 13, r32f) uniform readonly image2D fireDistance; // path tracer: primary hit distance
layout(set = FIRE_SET, binding = 14) uniform sampler2D sceneDepth;               // rasterizer

const float FIRE_FAR = 60000.0;

vec3 fireCameraRay(vec2 uv) {
    vec4 target = fire.invViewProj * vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    return normalize(target.xyz / target.w - fire.cameraPosition.xyz);
}

// Distance from the camera to the surface at an output pixel.
float fireSceneDistance(ivec2 pixel) {
    ivec2 size = ivec2(fire.resolution.xy);
    pixel = clamp(pixel, ivec2(0), size - 1);
    if ((fire.counts.y & FIRE_FLAG_RASTER_DEPTH) == 0u) {
        float d = imageLoad(fireDistance, pixel).r;
        return d > 0.0 ? min(d, FIRE_FAR) : FIRE_FAR;
    }
    float depth = texelFetch(sceneDepth, pixel, 0).r;
    if (depth >= 1.0) return FIRE_FAR;
    vec4 p = fire.invViewProj * vec4((vec2(pixel) + 0.5) / vec2(size) * 2.0 - 1.0, depth, 1.0);
    return min(length(p.xyz / p.w - fire.cameraPosition.xyz), FIRE_FAR);
}

#endif // FIRE_SCREEN_GLSL
