// CPU collision geometry for first-person exploration and audio queries (ray casts for ground
// detection, sheltering and occlusion; capsule-vs-triangle contacts for the character).
//
// Built once per scene from the CPU scene before its vertex data is released: every instance's
// triangles in world space, indexed, with a bounding volume hierarchy (median splits, leaves of
// up to 4 triangles, subtrees built in parallel). Materials that are not opaque - alpha-tested
// foliage and grilles, blended decals - are left out, so leaves and decals do not block the
// player; everything else (walls, floors, stairs, furniture, tree trunks) collides.
//
// Each triangle keeps its material index, so a ground hit tells the footstep system what the
// player stands on.
#pragma once

#include "core/math.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace scene {
struct Scene;
}

namespace explore {

struct RayHit {
    float distance = 0.0f;
    glm::vec3 position{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f}; // geometric normal, facing the ray origin
    int material = -1;                   // scene material index, -1 = none
    uint32_t triangle = 0;
};

// Closest point between a capsule's axis segment and a triangle.
struct Contact {
    glm::vec3 normal{0.0f}; // from the triangle towards the capsule axis
    float depth = 0.0f;     // penetration (radius - distance), > 0
    int material = -1;
};

class CollisionWorld {
public:
    void build(const scene::Scene& scene);
    void clear();
    bool valid() const { return !m_nodes.empty(); }

    // acoustic = also hit non-opaque surfaces (glass, foliage), which the player walks through.
    bool raycast(const glm::vec3& origin, const glm::vec3& direction, float maxDistance, RayHit& hit, bool acoustic = false) const;
    // True if anything lies between the two points (faster than raycast: first hit wins).
    bool occluded(const glm::vec3& from, const glm::vec3& to, bool acoustic = false) const;
    // Every triangle the capsule (segment a-b, radius) penetrates.
    void capsuleContacts(const glm::vec3& a, const glm::vec3& b, float radius, std::vector<Contact>& out) const;

    const core::AABB& bounds() const { return m_bounds; }
    uint32_t triangleCount() const { return static_cast<uint32_t>(m_triangles.size()); }
    uint32_t excludedTriangles() const { return m_excluded; }
    double buildMs() const { return m_buildMs; }
    uint64_t memoryBytes() const;

private:
    struct Node {
        glm::vec3 min;
        uint32_t left;   // inner: index of the left child (right = left + 1); leaf: first triangle
        glm::vec3 max;
        uint32_t count;  // 0 = inner node
    };
    struct Triangle {
        uint32_t v[3];
        int32_t material;
        uint32_t solid;  // 0 = non-opaque: sound rays only
    };

    uint32_t buildRecursive(uint32_t first, uint32_t count, std::vector<glm::vec3>& centroids, int depth);
    template <typename Visit>
    void traverse(const glm::vec3& boxMin, const glm::vec3& boxMax, Visit&& visit) const;

    std::vector<glm::vec3> m_vertices;
    std::vector<Triangle> m_triangles;
    std::vector<Node> m_nodes;
    std::vector<uint32_t> m_order; // build only
    core::AABB m_bounds;
    uint32_t m_excluded = 0;
    double m_buildMs = 0.0;
};

// Top-most upward-facing surfaces (normal.y >= minNormalY) hit by a grid x grid field of
// downward rays over the world's bounds.
std::vector<glm::vec3> sampleTopSurfaces(const CollisionWorld& world, int grid, float minNormalY);
// The main walkable level (street, floor): the lowest 0.25 m height band holding at least 3 % of
// the samples. Not simply the most common height: in a roofed scene like Sponza most downward
// rays end on the roof and only a few reach the floor through the atrium.
float estimateGroundLevel(const std::vector<glm::vec3>& samples);

} // namespace explore
