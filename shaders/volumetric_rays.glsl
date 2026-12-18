// Ray queries of the volumetric passes: the light that reaches a point in the air, filtered by thin
// glass like the path tracer's shadow rays (pathtrace.rahit). Needs sets 0-2 and GL_EXT_ray_query.
#ifndef VOLUMETRIC_RAYS_GLSL
#define VOLUMETRIC_RAYS_GLSL

layout(set = 0, binding = 6) uniform accelerationStructureEXT sceneTlas;
layout(set = 1, binding = 2) uniform sampler2D textures[];
#include "rt_scene.glsl"

const uint kVolMaxCandidates = 128u; // GPU safety: bounded traversal

float volFresnel(float cosI, float eta) {
    float c = clamp(abs(cosI), 0.0, 1.0);
    float g = sqrt(max(eta * eta - 1.0 + c * c, 1e-6));
    float a = (g - c) / (g + c);
    float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

// light: 1 + index of the point light the ray goes to (its own fixture does not shadow it), 0 = none.
vec3 volTransmittance(vec3 origin, vec3 direction, float maxDistance, uint light) {
    if (!(maxDistance > 0.0) || !(dot(origin, origin) < 1e24)) return vec3(0.0);
    vec3 through = vec3(1.0);
    rayQueryEXT query;
    rayQueryInitializeEXT(query, sceneTlas, gl_RayFlagsTerminateOnFirstHitEXT, 0xFFu, origin, 0.0, direction, maxDistance);
    uint candidates = 0u;
    while (rayQueryProceedEXT(query)) {
        if (++candidates > kVolMaxCandidates) return vec3(0.0);
        if (rayQueryGetIntersectionTypeEXT(query, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        RtGeometry geometry = rtGeometries[uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false)) +
                                           uint(rayQueryGetIntersectionGeometryIndexEXT(query, false))];
        uint fixture = rtFixtureLight(geometry);
        if (light != 0u && fixture != 0u && (fixture == light || fixture == 255u)) continue;
        if ((geometry.flags & RT_GEOMETRY_ALPHA_BLEND) != 0u) continue;
        bool masked = (geometry.flags & RT_GEOMETRY_ALPHA_MASK) != 0u;
        bool transmissive = (geometry.flags & RT_GEOMETRY_TRANSMISSIVE) != 0u;
        Material material = materials[geometry.material];
        if (!masked && (!transmissive || (material.flags & MATERIAL_FLAG_THIN_WALLED) == 0u)) {
            rayQueryConfirmIntersectionEXT(query);
            continue;
        }
        uint primitive = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, false));
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(query, false);
        vec4 texel = textureLod(textures[nonuniformEXT(material.baseColorTexture)], rtTriangleUv(geometry, primitive, bary), 0.0);
        if (masked) {
            float alpha = texel.a * material.baseColorFactor.a;
            if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) alpha *= rtTriangleVertexAlpha(geometry, primitive, bary);
            if (alpha >= material.alphaCutoff) rayQueryConfirmIntersectionEXT(query);
            continue;
        }
        uvec3 i = rtTriangleIndices(geometry, primitive);
        vec3 p0 = rtVertexPosition(i.x);
        mat3 toWorld = mat3(rayQueryGetIntersectionObjectToWorldEXT(query, false));
        vec3 n = cross(toWorld * (rtVertexPosition(i.y) - p0), toWorld * (rtVertexPosition(i.z) - p0));
        float F = volFresnel(dot(n, n) > 0.0 ? dot(normalize(n), direction) : 1.0, max(material.transmission.y, 1.0001));
        through *= clamp(material.transmission.x, 0.0, 1.0) * texel.rgb * material.baseColorFactor.rgb * ((1.0 - F) * (1.0 - F));
        if (max(through.r, max(through.g, through.b)) < 1e-4) return vec3(0.0);
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT ? through : vec3(0.0);
}

// Distance to the surface the camera sees along a ray: glass is looked through, masked texels are holes.
float volSurfaceDistance(vec3 origin, vec3 direction, float maxDistance) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query, sceneTlas, gl_RayFlagsNoneEXT, 0xFFu, origin, 0.0, direction, maxDistance);
    uint candidates = 0u;
    while (rayQueryProceedEXT(query)) {
        if (++candidates > kVolMaxCandidates) break;
        if (rayQueryGetIntersectionTypeEXT(query, false) != gl_RayQueryCandidateIntersectionTriangleEXT) continue;
        RtGeometry geometry = rtGeometries[uint(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false)) +
                                           uint(rayQueryGetIntersectionGeometryIndexEXT(query, false))];
        if ((geometry.flags & RT_GEOMETRY_ALPHA_BLEND) != 0u) continue;
        Material material = materials[geometry.material];
        if ((geometry.flags & RT_GEOMETRY_TRANSMISSIVE) != 0u && (material.flags & MATERIAL_FLAG_THIN_WALLED) != 0u) continue;
        if ((geometry.flags & RT_GEOMETRY_ALPHA_MASK) != 0u) {
            uint primitive = uint(rayQueryGetIntersectionPrimitiveIndexEXT(query, false));
            vec2 bary = rayQueryGetIntersectionBarycentricsEXT(query, false);
            float alpha = textureLod(textures[nonuniformEXT(material.baseColorTexture)], rtTriangleUv(geometry, primitive, bary), 0.0).a *
                          material.baseColorFactor.a;
            if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u) alpha *= rtTriangleVertexAlpha(geometry, primitive, bary);
            if (alpha < material.alphaCutoff) continue;
        }
        rayQueryConfirmIntersectionEXT(query);
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT ? -1.0
                                                                                                  : rayQueryGetIntersectionTEXT(query, true);
}
#endif
