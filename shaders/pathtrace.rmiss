#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require

// Miss shader of radiance rays: the ray left the scene. Returns the environment's radiance in
// that direction (unscaled); the ray generation shader decides how it is used (background for
// camera rays, sky lighting with the sun disc clamped out for bounced rays).

#include "pt_common.glsl"

layout(set = 0, binding = 5) uniform samplerCube environmentMap;

layout(location = 0) rayPayloadInEXT HitPayload payload;

// Weather sky (PT_FLAG_WEATHER): the procedural sky + clouds cube instead of the HDR image.
#define WEATHER_SET 4
#include "weather_common.glsl"

void main() {
    payload.hitT = -1.0;
    vec3 direction = gl_WorldRayDirectionEXT;
    if ((pc.flags & PT_FLAG_WEATHER) != 0u) {
        vec3 sky = textureLod(weatherSkyCube, direction, 0.0).rgb;
        // A lightning flash lights the whole cloud deck for a moment.
        sky += vec3(0.75, 0.82, 1.0) * (weather.lightning.w * 2.5 * wSaturate(direction.y + 0.2));
        payload.emissive = sky;
        return;
    }
    payload.emissive = (pc.flags & PT_FLAG_ENVIRONMENT) != 0u ? textureLod(environmentMap, direction, 0.0).rgb : vec3(0.0);
}
