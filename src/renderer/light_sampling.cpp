#include "renderer/light_sampling.h"

#include "core/math.h"
#include "core/parallel.h"
#include "scene/scene.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>

namespace gfx {

namespace {

float luminance(const glm::vec3& c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; }

bool containsCaseInsensitive(const std::string& text, const char* word) {
    std::string lower(text);
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.find(word) != std::string::npos;
}

core::AABB meshWorldBounds(const scene::Scene& scene, const scene::MeshInstance& instance) {
    core::AABB bounds;
    const scene::Mesh& mesh = scene.meshes[instance.mesh];
    for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
        const core::AABB& local = scene.primitives[mesh.firstPrimitive + p].bounds;
        if (local.valid()) bounds.expand(local.transformed(instance.world));
    }
    return bounds;
}

} // namespace

std::vector<GpuAliasEntry> buildAliasTable(const std::vector<double>& weights) {
    const size_t n = weights.size();
    double total = 0.0;
    for (double w : weights) total += std::max(w, 0.0);
    if (n == 0 || total <= 0.0) return {};

    std::vector<GpuAliasEntry> table(n);
    std::vector<double> scaled(n);
    std::vector<uint32_t> small;
    std::vector<uint32_t> large;
    small.reserve(n);
    large.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const double p = std::max(weights[i], 0.0) / total;
        table[i].pdf = static_cast<float>(p);
        table[i].alias = static_cast<uint32_t>(i);
        table[i].pad = 0.0f;
        scaled[i] = p * static_cast<double>(n);
        (scaled[i] < 1.0 ? small : large).push_back(static_cast<uint32_t>(i));
    }
    // Vose's method: pair each under-full column with an over-full one.
    while (!small.empty() && !large.empty()) {
        const uint32_t s = small.back();
        small.pop_back();
        const uint32_t l = large.back();
        large.pop_back();
        table[s].q = static_cast<float>(scaled[s]);
        table[s].alias = l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        (scaled[l] < 1.0 ? small : large).push_back(l);
    }
    // Leftovers are full columns up to rounding.
    for (uint32_t i : large) table[i].q = 1.0f;
    for (uint32_t i : small) table[i].q = 1.0f;
    return table;
}

std::vector<GpuAliasEntry> buildEnvironmentDistribution(const float* rgb, uint32_t width, uint32_t height,
                                                        float sunThreshold) {
    constexpr uint32_t W = kEnvironmentSampleWidth;
    constexpr uint32_t H = kEnvironmentSampleHeight;
    std::vector<double> weights(static_cast<size_t>(W) * H, 0.0);
    core::parallelFor(H, 0, [&](size_t y) {
        const uint32_t y0 = static_cast<uint32_t>(y * height / H);
        const uint32_t y1 = std::max(y0 + 1, static_cast<uint32_t>((y + 1) * height / H));
        const double sinTheta = std::sin((static_cast<double>(y) + 0.5) / H * glm::pi<double>());
        for (uint32_t x = 0; x < W; ++x) {
            const uint32_t x0 = x * width / W;
            const uint32_t x1 = std::max(x0 + 1, (x + 1) * width / W);
            double sum = 0.0;
            uint32_t count = 0;
            for (uint32_t sy = y0; sy < std::min(y1, height); ++sy)
                for (uint32_t sx = x0; sx < std::min(x1, width); ++sx) {
                    const float* p = &rgb[(static_cast<size_t>(sy) * width + sx) * 3];
                    sum += std::min(0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2], sunThreshold);
                    ++count;
                }
            weights[y * W + x] = (count ? sum / count : 0.0) * sinTheta;
        }
    });
    // A small floor keeps every direction reachable (the estimator stays unbiased either way:
    // BSDF sampling covers texels of zero probability through MIS).
    double total = 0.0;
    for (double w : weights) total += w;
    const double floorWeight = total > 0.0 ? total / static_cast<double>(weights.size()) * 1e-4 : 1.0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const double sinTheta = std::sin((static_cast<double>(i / W) + 0.5) / H * glm::pi<double>());
        weights[i] = std::max(weights[i], floorWeight * sinTheta);
    }
    return buildAliasTable(weights);
}

EmissiveTriangles collectEmissiveTriangles(const scene::Scene& scene, const std::vector<float>& materialEmission) {
    EmissiveTriangles result;
    std::vector<double> weights;
    std::vector<bool> usedMaterial(scene.materials.size(), false);
    for (const scene::MeshInstance& instance : scene.meshInstances) {
        const scene::Mesh& mesh = scene.meshes[instance.mesh];
        for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
            const scene::Primitive& prim = scene.primitives[mesh.firstPrimitive + p];
            if (prim.material < 0 || prim.material >= static_cast<int>(materialEmission.size())) continue;
            const float emission = materialEmission[prim.material];
            if (emission <= 0.0f) continue;
            usedMaterial[prim.material] = true;
            for (uint32_t t = 0; t + 2 < prim.indexCount; t += 3) {
                glm::vec3 position[3];
                glm::vec2 uv[3];
                for (int k = 0; k < 3; ++k) {
                    const scene::Vertex& v = scene.vertices[prim.vertexOffset + scene.indices[prim.firstIndex + t + k]];
                    position[k] = glm::vec3(instance.world * glm::vec4(v.position, 1.0f));
                    uv[k] = v.uv;
                }
                const double area = 0.5 * glm::length(glm::cross(position[1] - position[0], position[2] - position[0]));
                if (area <= 0.0) continue;
                GpuEmissiveTriangle tri;
                tri.p0 = glm::vec4(position[0], uv[0].x);
                tri.p1 = glm::vec4(position[1], uv[0].y);
                tri.p2 = glm::vec4(position[2], uv[1].x);
                const uint32_t gpuMaterial = static_cast<uint32_t>(prim.material + 1);
                float materialBits;
                std::memcpy(&materialBits, &gpuMaterial, sizeof(float));
                tri.uv = glm::vec4(uv[1].y, uv[2].x, uv[2].y, materialBits);
                result.triangles.push_back(tri);
                weights.push_back(static_cast<double>(emission) * area);
                result.power += static_cast<double>(emission) * area;
                result.totalArea += area;
            }
        }
    }
    result.alias = buildAliasTable(weights);
    if (result.alias.empty()) result.triangles.clear();
    for (bool used : usedMaterial) result.materials += used ? 1u : 0u;
    return result;
}

FixtureAssignment findLightFixtures(const scene::Scene& scene, const std::vector<glm::vec3>& lightPositions,
                                    const std::vector<float>& materialEmission) {
    FixtureAssignment result;
    result.primitiveLight.assign(scene.primitives.size(), 0u);
    std::vector<uint32_t> instancesPerMesh(scene.meshes.size(), 0);
    for (const scene::MeshInstance& instance : scene.meshInstances) ++instancesPerMesh[instance.mesh];
    std::vector<core::AABB> bounds;
    bounds.reserve(scene.meshInstances.size());
    for (const scene::MeshInstance& instance : scene.meshInstances) bounds.push_back(meshWorldBounds(scene, instance));

    std::vector<bool> conflicted(scene.primitives.size(), false);
    constexpr float kTolerance = 0.01f;   // metres around the bounds
    constexpr float kMaxFixtureSize = 4.0f; // larger meshes are architecture, not a lamp
    for (size_t light = 0; light < lightPositions.size() && light < 255; ++light) {
        const glm::vec3 position = lightPositions[light];
        uint32_t assigned = 0;
        std::string names;
        for (size_t i = 0; i < scene.meshInstances.size(); ++i) {
            const core::AABB& box = bounds[i];
            if (!box.valid() || glm::any(glm::lessThan(position, box.min - kTolerance)) ||
                glm::any(glm::greaterThan(position, box.max + kTolerance)))
                continue;
            const glm::vec3 extent = box.extent();
            if (std::max({extent.x, extent.y, extent.z}) > kMaxFixtureSize) continue;
            const scene::MeshInstance& instance = scene.meshInstances[i];
            if (instancesPerMesh[instance.mesh] > 1) continue;
            const scene::Mesh& mesh = scene.meshes[instance.mesh];
            for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
                const uint32_t primitive = mesh.firstPrimitive + p;
                const int material = scene.primitives[primitive].material;
                if (material < 0) continue;
                const bool glass = containsCaseInsensitive(scene.materials[material].name, "glass");
                const bool emissive = material < static_cast<int>(materialEmission.size()) && materialEmission[material] > 0.0f;
                if (!glass && !emissive) continue;
                if (conflicted[primitive]) continue;
                if (result.primitiveLight[primitive] != 0 && result.primitiveLight[primitive] != light + 1) {
                    result.primitiveLight[primitive] = 0;
                    conflicted[primitive] = true;
                    ++result.conflicts;
                    continue;
                }
                if (result.primitiveLight[primitive] == 0) {
                    result.primitiveLight[primitive] = static_cast<uint32_t>(light + 1);
                    ++assigned;
                    names += std::format("{}{}/{}", names.empty() ? "" : ", ", instance.name, scene.materials[material].name);
                }
            }
        }
        if (assigned > 0) {
            ++result.fixtureLights;
            result.fixturePrimitives += assigned;
        }
        result.log.push_back(std::format("light {} at ({:.2f}, {:.2f}, {:.2f}): {}", light, position.x, position.y,
                                         position.z, assigned ? names : std::string("no enclosing fixture")));
    }
    return result;
}

} // namespace gfx
