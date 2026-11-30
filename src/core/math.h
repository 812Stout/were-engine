// Small math helpers shared by scene, camera, renderer and debug code.
#pragma once

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <cfloat>

namespace core {

struct AABB {
    glm::vec3 min{FLT_MAX};
    glm::vec3 max{-FLT_MAX};

    bool valid() const { return min.x <= max.x && min.y <= max.y && min.z <= max.z; }
    void expand(const glm::vec3& p) {
        min = glm::min(min, p);
        max = glm::max(max, p);
    }
    void expand(const AABB& other) {
        min = glm::min(min, other.min);
        max = glm::max(max, other.max);
    }
    glm::vec3 center() const { return (min + max) * 0.5f; }
    glm::vec3 extent() const { return max - min; }

    // Bounds of this box after an affine transform (Arvo's method).
    AABB transformed(const glm::mat4& m) const {
        const glm::vec3 c = center();
        const glm::vec3 e = extent() * 0.5f;
        const glm::vec3 newCenter = glm::vec3(m * glm::vec4(c, 1.0f));
        const glm::mat3 absM(glm::abs(glm::vec3(m[0])), glm::abs(glm::vec3(m[1])),
                             glm::abs(glm::vec3(m[2])));
        const glm::vec3 newExtent = absM * e;
        AABB out;
        out.min = newCenter - newExtent;
        out.max = newCenter + newExtent;
        return out;
    }
};

// View frustum as six inward-facing planes (xyz = normal, w = distance). Depth range is [0, 1].
struct Frustum {
    glm::vec4 planes[6];

    static Frustum fromViewProjection(const glm::mat4& vp) {
        const auto row = [&vp](int i) { return glm::vec4(vp[0][i], vp[1][i], vp[2][i], vp[3][i]); };
        Frustum f;
        f.planes[0] = row(3) + row(0); // left
        f.planes[1] = row(3) - row(0); // right
        f.planes[2] = row(3) + row(1); // bottom
        f.planes[3] = row(3) - row(1); // top
        f.planes[4] = row(2);          // near (z >= 0)
        f.planes[5] = row(3) - row(2); // far
        for (glm::vec4& p : f.planes) p /= glm::length(glm::vec3(p));
        return f;
    }

    bool intersects(const AABB& box) const {
        for (const glm::vec4& p : planes) {
            // Corner of the box furthest along the plane normal.
            const glm::vec3 v(p.x >= 0.0f ? box.max.x : box.min.x, p.y >= 0.0f ? box.max.y : box.min.y,
                              p.z >= 0.0f ? box.max.z : box.min.z);
            if (glm::dot(glm::vec3(p), v) + p.w < 0.0f) return false;
        }
        return true;
    }
};

} // namespace core
