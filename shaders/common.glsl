// Shared by every scene shader. Layouts are mirrored in src/renderer/renderer.cpp
// (FrameUniforms) and src/renderer/gpu_scene.h (GpuMaterial, GpuDrawData).

#ifndef COMMON_GLSL
#define COMMON_GLSL

#define MAX_POINT_LIGHTS 32
#define MAX_SHADOW_CASCADES 4

struct PointLight {
    vec4 positionRange; // xyz = world position, w = range
    vec4 color;         // rgb = colour * intensity
};

layout(set = 0, binding = 0, std140) uniform FrameData {
    mat4 view;
    mat4 proj;
    mat4 viewProj;
    mat4 invViewProj;
    vec4 cameraPosition;
    vec4 sunDirection;        // xyz = direction towards the sun
    vec4 sunColor;            // rgb = colour * intensity
    vec4 ambientSky;
    vec4 ambientGround;
    uint debugView;
    uint lightCount;
    uint flags;
    float exposure;
    mat4 cascadeViewProj[MAX_SHADOW_CASCADES];
    vec4 cascadeSplits;       // view-space distance at which each cascade ends
    vec4 cascadeTexelWorld;   // world-space size of one shadow texel, per cascade
    vec4 shadowParams;        // x = 1 / resolution, y = normal offset (texels), z = PCF radius, w = cascade count
    vec4 environmentParams;   // x = lighting intensity, y = highest mip of the prefiltered map, z = sky intensity, w = HDR pre-exposure
    vec4 rtParams;            // x = shadow ray normal bias (m), y = compare split (pixels), z = sun angular radius (rad), w = soft shadow rays (0 = one hard ray)
    vec4 pomParams;           // x = height scale (m), y = min layers, z = max layers, w = self-shadow strength
    vec4 pomParams2;          // x = fade start (m), y = fade end (m), z = self-shadow steps, w = unused
    // Weather: sunDirection / sunColor hold the KEY celestial light (Sun by day, Moon by night: it casts
    // the shadows); this is the other one, unshadowed (rgb = irradiance at normal incidence, 0 = none).
    vec4 secondLightDirection;
    vec4 secondLightColor;
    mat4 prevViewProj;        // last frame's viewProj (motion vectors); equals viewProj after a history reset
    PointLight lights[MAX_POINT_LIGHTS];
} frame;

const uint FRAME_FLAG_VERTEX_COLORS = 1u;
const uint FRAME_FLAG_SHADOWS = 2u;
const uint FRAME_FLAG_ENVIRONMENT_LIGHTING = 4u;
const uint FRAME_FLAG_RT_SHADOWS = 8u;       // sun visibility from ray queries (needs the RAY_TRACING shader variant)
const uint FRAME_FLAG_SHADOW_COMPARE = 16u;  // split screen: shadow maps left of rtParams.y, ray traced right
const uint FRAME_FLAG_POM = 32u;             // parallax occlusion mapping for materials with a height map
const uint FRAME_FLAG_POM_SELF_SHADOW = 64u;
// Hybrid stage 2: opaque surfaces leave out the ambient (sky / environment) term; the indirect
// resolve adds it from the G-buffer together with SSILVB and SSR (ssl_resolve.comp). Only draws
// whose push constant word 1 has SCENE_DRAW_DEFER_AMBIENT set (the opaque pass) do so.
const uint FRAME_FLAG_DEFERRED_AMBIENT = 128u;
const uint SCENE_DRAW_DEFER_AMBIENT = 1u;

struct Material {
    vec4 baseColorFactor;
    vec3 emissiveFactor;           // includes the emissive strength
    float alphaCutoff;
    float metallicFactor;
    float roughnessFactor;
    float normalScale;
    float occlusionStrength;
    uint flags;
    uint baseColorTexture;         // sRGB; alpha used for masking/blending
    uint normalTexture;            // tangent space, x and y in R and G (BC5 or RGBA8)
    uint metallicRoughnessTexture; // roughness in G, metalness in B (glTF convention)
    uint emissiveTexture;          // sRGB
    uint occlusionTexture;         // occlusion in R
    uint heightTexture;            // height in R: 1 = surface, 0 = deepest (only with MATERIAL_FLAG_HAS_HEIGHT_MAP)
    float heightScale;             // UV units of parallax depth per metre of height scale (includes the material's own scale)
    vec4 transmission;             // x factor, y index of refraction, z thickness (0 = thin-walled), w attenuation distance (0 = none)
    vec4 attenuation;              // rgb: colour after travelling the attenuation distance
};

const uint MATERIAL_FLAG_ALPHA_MASK = 1u;
const uint MATERIAL_FLAG_ALPHA_BLEND = 2u;
const uint MATERIAL_FLAG_HAS_NORMAL_MAP = 4u;
const uint MATERIAL_FLAG_HAS_OCCLUSION_MAP = 8u;
const uint MATERIAL_FLAG_HAS_EMISSIVE_MAP = 16u;
const uint MATERIAL_FLAG_HAS_HEIGHT_MAP = 32u;
const uint MATERIAL_FLAG_UV_CLAMP = 64u;     // textures do not tile: displaced UVs are clamped to [0, 1]
const uint MATERIAL_FLAG_TRANSMISSIVE = 128u;
const uint MATERIAL_FLAG_THIN_WALLED = 256u;

struct DrawData {
    mat4 model;
    mat4 normalMatrix; // inverse transpose of model
    uint material;
    uint pad0;
    uint pad1;
    uint pad2;
};

layout(set = 1, binding = 0, std430) readonly buffer MaterialBuffer {
    Material materials[];
};

layout(set = 1, binding = 1, std430) readonly buffer DrawBuffer {
    DrawData draws[];
};

// Ray tracing pipelines define their own push constants before including this file.
#ifndef CUSTOM_PUSH_CONSTANTS
layout(push_constant) uniform PushConstants {
    uint drawIndex;
    uint cascadeIndex; // shadow passes: the cascade; scene passes: SCENE_DRAW_* flags
} pc;
#endif

// Debug views (F3). Mirrors gfx::DebugView.
const uint DEBUG_VIEW_LIT = 0u;
const uint DEBUG_VIEW_ALBEDO = 1u;
const uint DEBUG_VIEW_NORMAL = 2u;
const uint DEBUG_VIEW_GEOMETRY_NORMAL = 3u;
const uint DEBUG_VIEW_ROUGHNESS = 4u;
const uint DEBUG_VIEW_METALLIC = 5u;
const uint DEBUG_VIEW_UV = 6u;
const uint DEBUG_VIEW_LIGHTING = 7u;
const uint DEBUG_VIEW_OCCLUSION = 8u;
const uint DEBUG_VIEW_EMISSIVE = 9u;
const uint DEBUG_VIEW_SHADOW_CASCADES = 10u;
const uint DEBUG_VIEW_SHADOW_FACTOR = 11u;
const uint DEBUG_VIEW_MIP_LEVEL = 12u;
const uint DEBUG_VIEW_LIGHT_COUNT = 13u;
const uint DEBUG_VIEW_OVERDRAW = 14u;
const uint DEBUG_VIEW_RT_SHADOW = 15u;          // ray-traced sun visibility
const uint DEBUG_VIEW_SHADOW_DIFFERENCE = 16u;  // |shadow map - ray traced|
const uint DEBUG_VIEW_RAY_COUNT = 17u;          // rays traced per pixel
const uint DEBUG_VIEW_PT_SAMPLES = 18u;         // path tracer: accumulated samples
const uint DEBUG_VIEW_POM_HEIGHT = 19u;         // height map value at the displaced UV
const uint DEBUG_VIEW_POM_DISPLACEMENT = 20u;   // UV displacement and layers used
const uint DEBUG_VIEW_DEPTH = 26u;              // distance from the camera

// Depth view: logarithmic grey ramp, white at the camera, black beyond ~120 units.
vec3 depthViewColor(float distance) {
    float t = clamp(log2(1.0 + distance) / 7.0, 0.0, 1.0);
    return vec3(pow(1.0 - t, 2.2));
}

// Point light falloff shared by the rasterizer and the path tracer: inverse square, windowed
// to reach zero at the light's range. Returns 0 out of range.
float pointLightAttenuation(float distanceSq, float range) {
    if (distanceSq >= range * range) return 0.0;
    float window = clamp(1.0 - (distanceSq * distanceSq) / (range * range * range * range), 0.0, 1.0);
    return window * window / max(distanceSq, 0.01);
}

#endif // COMMON_GLSL
