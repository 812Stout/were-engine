#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require

// Miss shader of shadow rays: nothing between the surface and the light. Shadow rays skip the
// closest-hit shader, so hitT keeps the caller's value (0 = occluded) unless this runs.

#include "pt_common.glsl"

layout(location = 0) rayPayloadInEXT HitPayload payload;

void main() {
    payload.hitT = -1.0;
}
