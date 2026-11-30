// Light sampling tables of the path tracer (set 2, next to the geometry of rt_scene.glsl).
// Mirrors gfx::GpuEmissiveTriangle / gfx::GpuAliasEntry (src/renderer/light_sampling.h).
//
//   emissive triangles   every triangle of an emissive material, in world space, with an alias
//                        table that picks triangle i with probability
//                            p_i = luminance(emissiveFactor_i) * area_i / emissivePower
//                        so p_i / area_i = luminance(emissiveFactor_i) / emissivePower: the
//                        hit shader can evaluate the pdf of a triangle it hits without a lookup.
//   environment          an alias table over a 512 x 256 equirectangular grid that picks texel
//                        t with probability proportional to its (sun-clamped) luminance times
//                        sin(theta), the texel's share of the sphere.
//
// Alias tables (Walker / Vose): pick a column uniformly, keep it with probability q, otherwise
// take its alias. O(1) per sample, exact probabilities stored per entry in 'pdf'.

#ifndef PT_LIGHTS_GLSL
#define PT_LIGHTS_GLSL

#ifndef PI
#define PI 3.14159265359
#endif

const uint ENV_SAMPLE_WIDTH = 512u;
const uint ENV_SAMPLE_HEIGHT = 256u;

struct EmissiveTriangle {
    vec4 p0; // xyz = world position, w = uv0.x
    vec4 p1; // w = uv0.y
    vec4 p2; // w = uv1.x
    vec4 uv; // x = uv1.y, y = uv2.x, z = uv2.y, w = material index (bits)
};

struct AliasEntry {
    float q;     // probability of keeping this column
    uint alias;  // column taken otherwise
    float pdf;   // probability of this entry being chosen overall
    float pad;
};

layout(set = 2, binding = 3, std430) readonly buffer EmissiveTriangleBuffer {
    EmissiveTriangle emissiveTriangles[];
};
layout(set = 2, binding = 4, std430) readonly buffer EmissiveAliasBuffer {
    AliasEntry emissiveAlias[];
};
layout(set = 2, binding = 5, std430) readonly buffer EnvironmentAliasBuffer {
    AliasEntry environmentAlias[];
};

// Picks an entry of an alias table of 'count' entries from one uniform number.
#define ALIAS_SAMPLE(table, count, u, outIndex)                       \
    {                                                                 \
        float scaled_ = (u) * float(count);                           \
        uint column_ = min(uint(scaled_), (count) - 1u);              \
        AliasEntry entry_ = table[column_];                           \
        outIndex = (scaled_ - float(column_)) < entry_.q ? column_ : entry_.alias; \
    }

// --- environment ---------------------------------------------------------------------------------

// Same mapping as equirectUV() in cube_utils.glsl / equirectDirection() in environment.cpp.
vec3 envDirection(vec2 uv, out float sinTheta) {
    float phi = (uv.x - 0.5) * 2.0 * PI;
    float theta = uv.y * PI;
    sinTheta = sin(theta);
    return vec3(sinTheta * cos(phi), cos(theta), sinTheta * sin(phi));
}

// Solid-angle pdf of sampleEnvironment() for direction 'dir'.
float environmentPdf(vec3 dir) {
    float u = atan(dir.z, dir.x) / (2.0 * PI) + 0.5;
    float v = acos(clamp(dir.y, -1.0, 1.0)) / PI;
    uint x = min(uint(u * float(ENV_SAMPLE_WIDTH)), ENV_SAMPLE_WIDTH - 1u);
    uint y = min(uint(v * float(ENV_SAMPLE_HEIGHT)), ENV_SAMPLE_HEIGHT - 1u);
    float sinTheta = sqrt(max(1.0 - dir.y * dir.y, 0.0));
    if (sinTheta < 1e-6) return 0.0;
    float texelProbability = environmentAlias[y * ENV_SAMPLE_WIDTH + x].pdf;
    return texelProbability * float(ENV_SAMPLE_WIDTH * ENV_SAMPLE_HEIGHT) / (2.0 * PI * PI * sinTheta);
}

// Direction towards the environment, distributed like its luminance. Returns the solid-angle pdf.
vec3 sampleEnvironment(vec3 u, out float pdf) {
    uint texel;
    ALIAS_SAMPLE(environmentAlias, ENV_SAMPLE_WIDTH * ENV_SAMPLE_HEIGHT, u.x, texel);
    uint x = texel % ENV_SAMPLE_WIDTH;
    uint y = texel / ENV_SAMPLE_WIDTH;
    vec2 uv = vec2((float(x) + u.y) / float(ENV_SAMPLE_WIDTH), (float(y) + u.z) / float(ENV_SAMPLE_HEIGHT));
    float sinTheta;
    vec3 dir = envDirection(uv, sinTheta);
    pdf = sinTheta > 1e-6 ? environmentAlias[texel].pdf * float(ENV_SAMPLE_WIDTH * ENV_SAMPLE_HEIGHT) /
                                (2.0 * PI * PI * sinTheta)
                          : 0.0;
    return dir;
}

// --- emissive triangles -------------------------------------------------------------------------

struct EmitterSample {
    vec3 position;
    vec3 normal;     // geometric normal of the triangle (either side emits)
    vec2 uv;
    uint material;
};

// Area pdf of the point (triangle pick times uniform position): luminance(emissiveFactor) /
// emissivePower, computed by the caller from the material - the same expression the hit
// shader's MIS weight uses for a triangle found by a BSDF ray.
EmitterSample sampleEmissiveTriangle(vec3 u, uint count) {
    uint index;
    ALIAS_SAMPLE(emissiveAlias, count, u.x, index);
    EmissiveTriangle tri = emissiveTriangles[index];
    // Uniform point on the triangle (square-root parameterisation).
    float s = sqrt(u.y);
    vec3 bary = vec3(1.0 - s, s * (1.0 - u.z), s * u.z);
    EmitterSample result;
    result.position = tri.p0.xyz * bary.x + tri.p1.xyz * bary.y + tri.p2.xyz * bary.z;
    vec3 faceCross = cross(tri.p1.xyz - tri.p0.xyz, tri.p2.xyz - tri.p0.xyz);
    float twiceArea = length(faceCross);
    result.normal = twiceArea > 0.0 ? faceCross / twiceArea : vec3(0.0, 1.0, 0.0);
    vec2 uv0 = vec2(tri.p0.w, tri.p1.w);
    vec2 uv1 = vec2(tri.p2.w, tri.uv.x);
    vec2 uv2 = tri.uv.yz;
    result.uv = uv0 * bary.x + uv1 * bary.y + uv2 * bary.z;
    result.material = floatBitsToUint(tri.uv.w);
    return result;
}

#endif // PT_LIGHTS_GLSL
