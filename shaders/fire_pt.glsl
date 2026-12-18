// Fire in the path tracer (FIRE variants of pathtrace.rgen, descriptor set 5).
//
// Every fire is a volumetric light and every plume an absorbing medium:
//   - each path vertex samples a point inside a fire in proportion to its emitted power and casts a
//     shadow ray to it, dimmed by the smoke on the way (fireDirect)
//   - sun, sky and lamp shadow rays are dimmed by smoke (fireShadow)
//   - rays after the first hit gather the fire and the lit smoke they cross (fireGather), so fire
//     shows up in reflections
// The camera's own segment is left to the fire composite (fire_composite.comp).
//
// No light is counted twice: at a vertex with roughness >= kFireMirrorRoughness light sampling alone
// carries the fire. At smoother ones sampling a point of the fire would almost never hit the narrow
// highlight, so light sampling carries the diffuse lobe only and the sampled direction gathers the
// specular lobe's share. Mirrors and glass gather everything. Each split is exact (the two shares of
// the BSDF add up to it), so the estimate stays unbiased up to the distance clamp noted below.

#define FIRE_SET 5
#include "fire_common.glsl"
layout(set = FIRE_SET, binding = 6) uniform sampler3D fireLight[FIRE_MAX_VOLUMES];
layout(set = FIRE_SET, binding = 13, r32f) uniform writeonly image2D fireDistanceImage;

const float kFireMirrorRoughness = 0.25;

vec3 fireSpecularShare = vec3(0.0); // specular share of the last evaluateBsdf()
vec3 fireGatherShare = vec3(0.0);   // of the fire's emission, the part the current segment counts

bool fireLightsScene() { return (fire.counts.y & FIRE_FLAG_LIGHT_SCENE) != 0u && fireLights.totalPower > 0.0; }

// Transmittance of the smoke along a shadow ray.
float fireShadow(vec3 origin, vec3 direction, float tMax, inout uint rng) {
    if ((fire.counts.y & FIRE_FLAG_SMOKE_SHADOWS) == 0u) return 1.0;
    float t0, t1;
    bool any_ = false; // most rays miss every volume: no random number, no march
    for (uint v = 0u; v < min(fire.counts.x, uint(FIRE_MAX_VOLUMES)) && !any_; ++v) any_ = fireIntersect(v, origin, direction, tMax, t0, t1);
    return any_ ? fireTransmittance(origin, direction, tMax, randomFloat(rng), int(fire.quality.w)) : 1.0;
}

// Radiance of fire and lit smoke along a segment, and its transmittance.
vec3 fireGather(vec3 origin, vec3 direction, float tMax, inout uint rng, out float transmittance) {
    vec3 radiance = vec3(0.0);
    transmittance = 1.0;
    int steps = clamp(int(fire.quality.w), 4, 64);
    uint count = min(fire.counts.x, uint(FIRE_MAX_VOLUMES));
    // Volumes front to back is not needed for the transmittance; overlapping ones are approximated
    // by treating each with the transmittance of those before it in the list.
    for (uint v = 0u; v < count; ++v) {
        float t0, t1;
        if (!fireIntersect(v, origin, direction, tMax, t0, t1)) continue;
        vec3 o = (fire.volumes[v].worldToBox * vec4(origin, 1.0)).xyz;
        vec3 d = (fire.volumes[v].worldToBox * vec4(direction, 0.0)).xyz;
        float dt = (t1 - t0) / float(steps), jitter = randomFloat(rng);
        float phase = firePhase(dot(direction, fire.sunDirection.xyz), fire.volumes[v].albedo.w);
        for (int i = 0; i < steps && transmittance > 0.005; ++i) {
            vec3 p = o + d * (t0 + (float(i) + jitter) * dt);
            vec4 m = textureLod(fireMedium[nonuniformEXT(v)], p, 0.0);
            if (m.a <= 0.0 && m.r <= 0.0) continue;
            vec3 source = fireLightsScene() ? m.rgb * fireGatherShare : vec3(0.0);
            vec4 light = textureLod(fireLight[nonuniformEXT(v)], p, 0.0);
            source += m.a * fire.volumes[v].albedo.rgb * (light.rgb + fire.sunColor.rgb * light.a * phase);
            float a = exp(-m.a * dt);
            radiance += transmittance * source * (m.a > 1e-5 ? (1.0 - a) / m.a : dt);
            transmittance *= a;
        }
    }
    if ((fire.counts.y & FIRE_FLAG_SMOKE_SHADOWS) == 0u) transmittance = 1.0;
    return radiance;
}
