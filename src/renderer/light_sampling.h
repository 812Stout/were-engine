// CPU-side preparation of the path tracer's light sampling data (see shaders/pt_lights.glsl).
//
//   alias tables         Walker/Vose tables for O(1) sampling of a discrete distribution
//   environment          a 512 x 256 equirectangular luminance distribution of the HDR sky,
//                        sun disc clamped (the analytic sun light carries it)
//   emissive triangles   every triangle of an emissive material in world space, sampled in
//                        proportion to luminance(emissive factor) * area
//   light fixtures       for each point light, the scene primitives that enclose it (glass and
//                        light bulbs of the mesh instance around the light). They become
//                        transparent to that light's shadow rays only.
#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace scene {
struct Scene;
}

namespace gfx {

// Mirrors 'AliasEntry' in shaders/pt_lights.glsl.
struct GpuAliasEntry {
    float q;        // probability of keeping this column
    uint32_t alias; // column taken otherwise
    float pdf;      // probability of this entry overall
    float pad;
};
static_assert(sizeof(GpuAliasEntry) == 16);

// Mirrors 'EmissiveTriangle' in shaders/pt_lights.glsl.
struct GpuEmissiveTriangle {
    glm::vec4 p0; // xyz = world position, w = uv0.x
    glm::vec4 p1; // w = uv0.y
    glm::vec4 p2; // w = uv1.x
    glm::vec4 uv; // x = uv1.y, y = uv2.x, z = uv2.y, w = material index (bit pattern)
};
static_assert(sizeof(GpuEmissiveTriangle) == 64);

constexpr uint32_t kEnvironmentSampleWidth = 512; // ENV_SAMPLE_WIDTH
constexpr uint32_t kEnvironmentSampleHeight = 256;

// Builds an alias table for the given non-negative weights. Returns an empty vector if all
// weights are zero.
std::vector<GpuAliasEntry> buildAliasTable(const std::vector<double>& weights);

// Environment distribution from an equirectangular RGB float image: texel weights are the mean
// luminance (each pixel clamped to 'sunThreshold') times sin(theta). Always returns
// kEnvironmentSampleWidth * kEnvironmentSampleHeight entries.
std::vector<GpuAliasEntry> buildEnvironmentDistribution(const float* rgb, uint32_t width, uint32_t height,
                                                        float sunThreshold);

struct EmissiveTriangles {
    std::vector<GpuEmissiveTriangle> triangles;
    std::vector<GpuAliasEntry> alias;
    double power = 0.0;          // sum of luminance(emissive factor) * area
    double totalArea = 0.0;      // m^2
    uint32_t materials = 0;      // emissive materials that contributed triangles
};

// 'materialEmission[m]' = luminance of the emissive factor (incl. strength) of scene material m
// as the GPU material buffer stores it (GPU index m + 1; index 0 is the default material).
EmissiveTriangles collectEmissiveTriangles(const scene::Scene& scene, const std::vector<float>& materialEmission);

struct FixtureAssignment {
    std::vector<uint32_t> primitiveLight; // per scene primitive: 1 + point light index, 0 = none
    uint32_t fixtureLights = 0;           // lights with at least one fixture primitive
    uint32_t fixturePrimitives = 0;
    uint32_t conflicts = 0;               // primitives shared by the fixtures of several lights (left unassigned)
    std::vector<std::string> log;         // one line per light, for the log
};

// For each point light (in the renderer's order), the primitives of the mesh instance whose
// bounds contain the light that make up its emitter: light-transmitting parts (materials whose
// name contains "glass") and emissive parts (light bulbs). Metal frames and other opaque parts
// of the lantern keep casting shadows. Meshes placed by several nodes are skipped (a primitive
// can only belong to one light).
FixtureAssignment findLightFixtures(const scene::Scene& scene, const std::vector<glm::vec3>& lightPositions,
                                    const std::vector<float>& materialEmission);

} // namespace gfx
