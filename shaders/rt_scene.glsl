// Scene geometry as seen by ray tracing shaders and ray queries (set 2): the renderer's vertex
// and index buffers bound as storage buffers, plus the geometry table that maps a hit to its
// index range and material. Mirrors gfx::GpuRtGeometry and scene::Vertex.
//
// A hit identifies its scene primitive as  instanceCustomIndex + geometryIndex.

#ifndef RT_SCENE_GLSL
#define RT_SCENE_GLSL

struct RtGeometry {
    uint firstIndex;   // into the index buffer
    uint vertexOffset; // added to every index
    uint material;     // index into the material buffer
    uint flags;        // RT_GEOMETRY_*
};

const uint RT_GEOMETRY_ALPHA_MASK = 1u;
const uint RT_GEOMETRY_ALPHA_BLEND = 2u;
const uint RT_GEOMETRY_DOUBLE_SIDED = 4u;
const uint RT_GEOMETRY_TRANSMISSIVE = 8u; // glass: non-opaque so the any-hit shader filters shadow rays through it
// Bits 8-15: 1 + index of the point light whose fixture this primitive is part of (the glass
// and bulb that enclose the light), 0 = none. Such primitives are built non-opaque so the
// any-hit shader can let that light's shadow rays - and only those - pass through them.
const uint RT_GEOMETRY_FIXTURE_SHIFT = 8u;
uint rtFixtureLight(RtGeometry geometry) {
    return (geometry.flags >> RT_GEOMETRY_FIXTURE_SHIFT) & 0xFFu;
}

// scene::Vertex is 13 floats: position 0-2, normal 3-5, tangent 6-9, uv 10-11, RGBA8 colour 12.
const uint RT_VERTEX_STRIDE = 13u;

layout(set = 2, binding = 0, std430) readonly buffer RtVertexBuffer {
    float rtVertexData[];
};
layout(set = 2, binding = 1, std430) readonly buffer RtIndexBuffer {
    uint rtIndices[];
};
layout(set = 2, binding = 2, std430) readonly buffer RtGeometryBuffer {
    RtGeometry rtGeometries[];
};

vec3 rtVertexPosition(uint v) {
    uint b = v * RT_VERTEX_STRIDE;
    return vec3(rtVertexData[b], rtVertexData[b + 1u], rtVertexData[b + 2u]);
}

vec3 rtVertexNormal(uint v) {
    uint b = v * RT_VERTEX_STRIDE + 3u;
    return vec3(rtVertexData[b], rtVertexData[b + 1u], rtVertexData[b + 2u]);
}

vec4 rtVertexTangent(uint v) {
    uint b = v * RT_VERTEX_STRIDE + 6u;
    return vec4(rtVertexData[b], rtVertexData[b + 1u], rtVertexData[b + 2u], rtVertexData[b + 3u]);
}

vec2 rtVertexUv(uint v) {
    uint b = v * RT_VERTEX_STRIDE + 10u;
    return vec2(rtVertexData[b], rtVertexData[b + 1u]);
}

vec4 rtVertexColor(uint v) {
    return unpackUnorm4x8(floatBitsToUint(rtVertexData[v * RT_VERTEX_STRIDE + 12u]));
}

// The three vertex indices of a triangle of a geometry.
uvec3 rtTriangleIndices(RtGeometry geometry, uint primitive) {
    uint base = geometry.firstIndex + 3u * primitive;
    return uvec3(rtIndices[base], rtIndices[base + 1u], rtIndices[base + 2u]) + geometry.vertexOffset;
}

// Texture coordinate at a hit given by the two barycentrics Vulkan reports (weights of vertices 1 and 2).
vec2 rtTriangleUv(RtGeometry geometry, uint primitive, vec2 barycentrics) {
    uvec3 i = rtTriangleIndices(geometry, primitive);
    return rtVertexUv(i.x) * (1.0 - barycentrics.x - barycentrics.y) + rtVertexUv(i.y) * barycentrics.x +
           rtVertexUv(i.z) * barycentrics.y;
}

// Vertex colour alpha at a hit (barycentrics as above).
float rtTriangleVertexAlpha(RtGeometry geometry, uint primitive, vec2 barycentrics) {
    uvec3 i = rtTriangleIndices(geometry, primitive);
    return rtVertexColor(i.x).a * (1.0 - barycentrics.x - barycentrics.y) + rtVertexColor(i.y).a * barycentrics.x +
           rtVertexColor(i.z).a * barycentrics.y;
}

// Moves a ray origin off the surface it starts on, robustly at any distance from the world
// origin (Waechter & Binder, "A Fast and Robust Method for Avoiding Self-Intersection",
// Ray Tracing Gems). 'n' is the geometric normal on the side the ray leaves from.
vec3 rtOffsetRayOrigin(vec3 p, vec3 n) {
    const float originScale = 1.0 / 32.0;
    const float floatScale = 1.0 / 65536.0;
    const float intScale = 256.0;
    ivec3 offsetInt = ivec3(intScale * n);
    vec3 pInt = intBitsToFloat(floatBitsToInt(p) + ivec3(p.x < 0.0 ? -offsetInt.x : offsetInt.x,
                                                         p.y < 0.0 ? -offsetInt.y : offsetInt.y,
                                                         p.z < 0.0 ? -offsetInt.z : offsetInt.z));
    return vec3(abs(p.x) < originScale ? p.x + floatScale * n.x : pInt.x,
                abs(p.y) < originScale ? p.y + floatScale * n.y : pInt.y,
                abs(p.z) < originScale ? p.z + floatScale * n.z : pInt.z);
}

#endif // RT_SCENE_GLSL
