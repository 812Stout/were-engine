#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#ifdef RAY_TRACING
#extension GL_EXT_ray_query : require // sun shadows from ray queries (mesh*_rt.frag.spv)
#endif

// Physically based shading path: gathers the surface, the lights, shadows and the environment,
// and shades with the metallic-roughness BRDF from pbr_brdf.glsl (the same functions the path
// tracer uses). Selected with the "PBR" shading model.

#include "common.glsl"
#include "surface.glsl"
#include "pbr_brdf.glsl"
#include "gbuffer_common.glsl"

// Weather variant (mesh_pbr*_wx.frag, the weather set bound as set 3): the same sun the path tracer
// uses (sunlight after the air, frame.sunColor) times its cloud transmittance at this point (cloud
// shadow map + statistical far field), the sky light measured from the procedural sky (SH of the
// sky cube: under a storm deck the scene is lit by the dim deck, not by the HDR environment),
// reflections of that sky (its mip chain by roughness) and the wet-surface response of
// weather_surface.glsl.
#ifdef WEATHER
#define WEATHER_SET 3
#include "sky_common.glsl"
#include "weather_surface.glsl"

vec3 weatherPlanetPoint(vec3 position) {
    return planetCamera() + (position - weather.cameraPosition.xyz) / weather.cameraPosition.w;
}

vec3 weatherEnvironmentLight(Surface s, vec3 F0) {
    float NdotV = clamp(dot(s.normal, s.view), 0.0, 1.0);
    vec3 F = fresnelSchlick(F0, NdotV);
    vec3 irradiance = skyIrradianceSh(s.normal) / PI; // E / pi, as irradianceMap stores it
    vec3 diffuse = diffuseEnergyConservation(F, s.metallic) * s.baseColor * irradiance;
    vec3 R = reflect(-s.view, s.normal);
    // Box-filtered mips instead of a GGX prefilter (documented approximation).
    vec3 prefiltered = textureLod(weatherSkyCube, R, s.roughness * 8.0).rgb + lightningSkyRadiance();
    vec2 scaleBias = texture(brdfLut, vec2(NdotV, s.roughness)).rg;
    vec3 specular = prefiltered * (F0 * scaleBias.x + scaleBias.y);
    return (diffuse + specular) * (s.occlusion * weatherSkyVisibility(s.position, s.geometryNormal));
}
#endif

layout(location = 0) out vec4 outColor;
// Raster G-buffer (raster_gbuffer.h). Only the opaque PBR pipelines enable writes to these; the
// blend pipelines share this shader with write mask 0.
layout(location = 1) out vec4 outGNormal;   // oct normal (rg), perceptual roughness (b), material AO (a)
layout(location = 2) out vec4 outGMaterial; // linear base colour (rgb), metallic (a)
layout(location = 3) out vec2 outMotion;    // UV offset to the previous frame's position

void writeGBuffer(Surface s) {
    outGNormal = vec4(encodeOctahedral(s.normal), s.roughness, s.occlusion);
    outGMaterial = vec4(clamp(s.baseColor, 0.0, 1.0), s.metallic);
    // Static geometry: the same world point under last frame's camera. (Moving geometry and wind
    // will add their previous-frame displacement here.)
    outMotion = motionFromClip(frame.viewProj * vec4(s.position, 1.0), frame.prevViewProj * vec4(s.position, 1.0));
}

// Reflected radiance from one light (sun or point light) arriving along L with radiance
// 'radiance' (already attenuated and shadowed).
vec3 directLight(Surface s, vec3 L, vec3 radiance, vec3 F0) {
    vec3 N = s.normal;
    vec3 V = s.view;
    vec3 H = normalize(V + L);
    float NdotL = clamp(dot(N, L), 0.0, 1.0);
    if (NdotL <= 0.0) return vec3(0.0);
    float NdotV = clamp(dot(N, V), 0.0, 1.0);
    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float VdotH = clamp(dot(V, H), 0.0, 1.0);

    vec3 F = fresnelSchlick(F0, VdotH);
    vec3 specular = cookTorranceSpecular(NdotV, NdotL, NdotH, F, s.roughness);
    vec3 diffuse = diffuseEnergyConservation(diffuseFresnel(F0, NdotV, NdotL), s.metallic) * s.baseColor / PI;
    return (diffuse + specular) * radiance * NdotL;
}

// Image-based lighting with the split-sum approximation: irradiance map for diffuse, the
// prefiltered environment map plus the BRDF LUT for specular.
vec3 environmentLight(Surface s, vec3 F0) {
    if ((frame.flags & FRAME_FLAG_ENVIRONMENT_LIGHTING) == 0u) {
        // No environment: the legacy hemisphere ambient, diffuse only.
        vec3 ambient = mix(frame.ambientGround.rgb, frame.ambientSky.rgb, s.normal.y * 0.5 + 0.5);
        return ambient * s.baseColor * (1.0 - s.metallic) * s.occlusion;
    }
    float NdotV = clamp(dot(s.normal, s.view), 0.0, 1.0);
    vec3 F = fresnelSchlick(F0, NdotV);

    vec3 irradiance = texture(irradianceMap, s.normal).rgb; // stores E / pi
    vec3 diffuse = diffuseEnergyConservation(F, s.metallic) * s.baseColor * irradiance;

    vec3 R = reflect(-s.view, s.normal);
    float maxMip = frame.environmentParams.y;
    vec3 prefiltered = textureLod(prefilteredMap, R, s.roughness * maxMip).rgb;
    vec2 scaleBias = texture(brdfLut, vec2(NdotV, s.roughness)).rg;
    vec3 specular = prefiltered * (F0 * scaleBias.x + scaleBias.y);

    return (diffuse + specular) * s.occlusion * frame.environmentParams.x;
}

void main() {
    Surface s = loadSurface();

    uint cascade;
    float visibility = sunVisibility(s.position, s.geometryNormal, cascade);

    vec3 debugColor;
    if (debugViewColor(s, visibility, cascade, debugColor)) {
        writeGBuffer(s);
        outColor = vec4(debugColor, s.alpha);
        return;
    }
    if (frame.debugView == DEBUG_VIEW_LIGHTING) s.baseColor = vec3(0.6);

#ifdef WEATHER
    // Wet / snowy surfaces (darker porous materials, water films, puddles with ripples).
    applyWeatherSurface(s.position, s.geometryNormal, s.normal, s.baseColor, s.roughness, s.metallic);
    visibility *= cloudKeyVisibility(weatherPlanetPoint(s.position));
#endif
    // Post-weather material (wet surfaces darker and smoother), so screen-space reflections see puddles.
    writeGBuffer(s);

    vec3 F0 = mix(vec3(0.04), s.baseColor, s.metallic);

    vec3 color = vec3(0.0);
    bool deferAmbient = (frame.flags & FRAME_FLAG_DEFERRED_AMBIENT) != 0u && (pc.cascadeIndex & SCENE_DRAW_DEFER_AMBIENT) != 0u;
    if (!deferAmbient) {
#ifdef WEATHER
        color = weatherEnvironmentLight(s, F0);
#else
        color = environmentLight(s, F0);
#endif
    }
    vec3 direct = directLight(s, normalize(frame.sunDirection.xyz), frame.sunColor.rgb * (visibility * s.parallaxShadow), F0);
    // The second celestial light (the weaker of Sun and Moon), unshadowed by the scene; through the
    // clouds with its regional transmittance.
    if (frame.secondLightColor.r + frame.secondLightColor.g + frame.secondLightColor.b > 0.0) {
#ifdef WEATHER
        float secondVisibility = cloudLightVisibility(weatherPlanetPoint(s.position), 1 - keyLight());
#else
        float secondVisibility = 1.0;
#endif
        direct += directLight(s, normalize(frame.secondLightDirection.xyz), frame.secondLightColor.rgb * secondVisibility, F0);
    }
    for (uint i = 0u; i < frame.lightCount; ++i) {
        vec3 toLight = frame.lights[i].positionRange.xyz - s.position;
        float distanceSq = dot(toLight, toLight);
        float attenuation = pointLightAttenuation(distanceSq, frame.lights[i].positionRange.w);
        if (attenuation <= 0.0) continue;
        direct += directLight(s, toLight * inversesqrt(max(distanceSq, 1e-8)), frame.lights[i].color.rgb * attenuation, F0);
    }
    // 'color' holds the sky / ambient light, 'direct' the Sun, the Moon and the lamps.
#ifdef WEATHER
    if (weather.flags.w == WEATHER_DEBUG_DIRECT) color = direct;
    else if (weather.flags.w != WEATHER_DEBUG_INDIRECT) color += direct;
#else
    color += direct;
#endif
    color += s.emissive;
    outColor = vec4(color * frame.environmentParams.w, s.alpha); // pre-exposed HDR (render_settings.h)
}
