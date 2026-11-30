#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// Closest hit: reconstructs the surface at the hit from the scene's vertex/index buffers and
// the material textures, and returns it to the ray generation shader, which does all shading.
// Texture LODs come from ray cones (Akenine-Moeller et al., "Texture Level of Detail
// Strategies for Real-Time Ray Tracing", Ray Tracing Gems).
//
// Parallax occlusion mapping is a rasterizer effect and is not applied here: the path tracer
// shades the flat triangle with its base colour and normal map.

#include "pt_common.glsl"
#include "rt_scene.glsl"

layout(location = 0) rayPayloadInEXT HitPayload payload;
hitAttributeEXT vec2 hitBarycentrics;

void main() {
    RtGeometry geometry = rtGeometries[gl_InstanceCustomIndexEXT + gl_GeometryIndexEXT];
    Material material = materials[geometry.material];
    uvec3 index = rtTriangleIndices(geometry, gl_PrimitiveID);
    vec3 bary = vec3(1.0 - hitBarycentrics.x - hitBarycentrics.y, hitBarycentrics.x, hitBarycentrics.y);

    vec3 p0 = rtVertexPosition(index.x);
    vec3 p1 = rtVertexPosition(index.y);
    vec3 p2 = rtVertexPosition(index.z);
    vec2 uv0 = rtVertexUv(index.x);
    vec2 uv1 = rtVertexUv(index.y);
    vec2 uv2 = rtVertexUv(index.z);
    vec2 uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;

    // The interpolated position is more accurate than origin + t * direction.
    vec3 position = gl_ObjectToWorldEXT * vec4(p0 * bary.x + p1 * bary.y + p2 * bary.z, 1.0);
    vec3 rayDirection = gl_WorldRayDirectionEXT;

    // Geometric normal of the triangle, turned towards the side the ray arrives from.
    vec3 edge1 = mat3(gl_ObjectToWorldEXT) * (p1 - p0);
    vec3 edge2 = mat3(gl_ObjectToWorldEXT) * (p2 - p0);
    vec3 faceCross = cross(edge1, edge2);
    float worldArea = length(faceCross); // twice the triangle area
    vec3 geometryNormal = worldArea > 0.0 ? faceCross / worldArea : -rayDirection;
    if (dot(geometryNormal, rayDirection) > 0.0) geometryNormal = -geometryNormal;

    // Interpolated vertex normal (normals transform with the inverse transpose), same side.
    vec3 objectNormal = rtVertexNormal(index.x) * bary.x + rtVertexNormal(index.y) * bary.y + rtVertexNormal(index.z) * bary.z;
    vec3 vertexNormal = normalize(vec3(objectNormal * gl_WorldToObjectEXT));
    if (dot(vertexNormal, geometryNormal) < 0.0) vertexNormal = -vertexNormal;

    // --- texture level of detail from the ray cone ---------------------------------------------
    float coneWidth = payload.coneWidth + payload.coneSpread * gl_HitTEXT;
    float uvArea = abs((uv1.x - uv0.x) * (uv2.y - uv0.y) - (uv2.x - uv0.x) * (uv1.y - uv0.y)); // twice the UV area
    float coneLod = 0.5 * log2(max(uvArea, 1e-12) / max(worldArea, 1e-12)) +
                    log2(max(coneWidth, 1e-6) / max(abs(dot(geometryNormal, rayDirection)), 0.05));
#define SAMPLE_MATERIAL(slot)                                                                         \
    textureLod(textures[nonuniformEXT(slot)], uv,                                                     \
               coneLod + 0.5 * log2(float(textureSize(textures[nonuniformEXT(slot)], 0).x) *          \
                                    float(textureSize(textures[nonuniformEXT(slot)], 0).y)))

    vec4 baseColor = SAMPLE_MATERIAL(material.baseColorTexture) * material.baseColorFactor;
    if ((frame.flags & FRAME_FLAG_VERTEX_COLORS) != 0u)
        baseColor *= rtVertexColor(index.x) * bary.x + rtVertexColor(index.y) * bary.y + rtVertexColor(index.z) * bary.z;

    vec3 normal = vertexNormal;
    if ((material.flags & MATERIAL_FLAG_HAS_NORMAL_MAP) != 0u) {
        vec4 objectTangent = rtVertexTangent(index.x) * bary.x + rtVertexTangent(index.y) * bary.y + rtVertexTangent(index.z) * bary.z;
        vec3 T = mat3(gl_ObjectToWorldEXT) * objectTangent.xyz;
        if (dot(T, T) > 1e-12) {
            T = normalize(T - vertexNormal * dot(vertexNormal, T));
            vec3 B = cross(vertexNormal, T) * (objectTangent.w < 0.0 ? -1.0 : 1.0);
            vec3 tangentNormal;
            tangentNormal.xy = SAMPLE_MATERIAL(material.normalTexture).xy * 2.0 - 1.0;
            tangentNormal.z = sqrt(max(1.0 - dot(tangentNormal.xy, tangentNormal.xy), 0.0));
            tangentNormal.xy *= material.normalScale;
            normal = normalize(T * tangentNormal.x + B * tangentNormal.y + vertexNormal * tangentNormal.z);
        }
    }

    vec4 metalRough = SAMPLE_MATERIAL(material.metallicRoughnessTexture);

    payload.position = position;
    payload.hitT = gl_HitTEXT;
    payload.normal = normal;
    payload.geometryNormal = geometryNormal;
    payload.baseColor = baseColor.rgb;
    payload.roughness = clamp(metalRough.g * material.roughnessFactor, 0.045, 1.0);
    payload.metallic = clamp(metalRough.b * material.metallicFactor, 0.0, 1.0);
    // Most materials emit nothing: skip their (default) emissive texture lookup.
    bool emits = any(greaterThan(material.emissiveFactor, vec3(0.0)));
    payload.emissive = emits ? SAMPLE_MATERIAL(material.emissiveTexture).rgb * material.emissiveFactor : vec3(0.0);
    payload.emissiveWeight = luminance(material.emissiveFactor);
    payload.shadowLight = geometry.material | ((material.flags & MATERIAL_FLAG_TRANSMISSIVE) != 0u ? HIT_TRANSMISSIVE : 0u);
    payload.coneWidth = coneWidth;
    // Acceleration structure view: one colour per TLAS instance, shaded per geometry (BLAS entry).
    if (pc.debugMode == PT_DEBUG_INSTANCE) {
        uint h = pcgHash(uint(gl_InstanceID) * 2654435761u);
        vec3 instanceColor = vec3(float(h & 255u), float((h >> 8u) & 255u), float((h >> 16u) & 255u)) / 255.0;
        payload.baseColor = instanceColor * (0.6 + 0.4 * float(gl_GeometryIndexEXT % 3u) / 2.0);
    }
}
