#include "explore/collision_world.h"

#include "core/log.h"
#include "core/parallel.h"
#include "debug/cpu_profiler.h"
#include "scene/scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

namespace explore {

namespace {

constexpr uint32_t kLeafSize = 4;
constexpr int kParallelDepth = 4; // 16 subtrees built in parallel

// --- closest-point helpers (Ericson, "Real-Time Collision Detection") --------------------------

glm::vec3 closestPointOnTriangle(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const glm::vec3 bp = p - b;
    const float d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
    const glm::vec3 cp = p - c;
    const float d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const float denom = 1.0f / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

// Closest points between segments p1-q1 and p2-q2.
void closestPointsSegments(const glm::vec3& p1, const glm::vec3& q1, const glm::vec3& p2, const glm::vec3& q2, glm::vec3& c1,
                           glm::vec3& c2) {
    const glm::vec3 d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
    const float a = glm::dot(d1, d1), e = glm::dot(d2, d2), f = glm::dot(d2, r);
    float s = 0.0f, t = 0.0f;
    if (a <= 1e-12f && e <= 1e-12f) {
        c1 = p1;
        c2 = p2;
        return;
    }
    if (a <= 1e-12f) {
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const float c = glm::dot(d1, r);
        if (e <= 1e-12f) {
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const float b = glm::dot(d1, d2), denom = a * e - b * b;
            s = denom != 0.0f ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

// Moeller-Trumbore, both faces. Returns the distance along dir (unit) or a negative value.
float rayTriangle(const glm::vec3& o, const glm::vec3& d, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    const glm::vec3 e1 = b - a, e2 = c - a;
    const glm::vec3 p = glm::cross(d, e2);
    const float det = glm::dot(e1, p);
    if (std::abs(det) < 1e-12f) return -1.0f;
    const float inv = 1.0f / det;
    const glm::vec3 s = o - a;
    const float u = glm::dot(s, p) * inv;
    if (u < 0.0f || u > 1.0f) return -1.0f;
    const glm::vec3 q = glm::cross(s, e1);
    const float v = glm::dot(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return -1.0f;
    return glm::dot(e2, q) * inv;
}

bool rayBox(const glm::vec3& o, const glm::vec3& invD, const glm::vec3& bmin, const glm::vec3& bmax, float maxT) {
    const glm::vec3 t0 = (bmin - o) * invD, t1 = (bmax - o) * invD;
    const glm::vec3 tmin = glm::min(t0, t1), tmax = glm::max(t0, t1);
    const float enter = std::max(std::max(tmin.x, tmin.y), std::max(tmin.z, 0.0f));
    const float exit = std::min(std::min(tmax.x, tmax.y), std::min(tmax.z, maxT));
    return enter <= exit;
}

} // namespace

void CollisionWorld::clear() {
    m_vertices.clear();
    m_triangles.clear();
    m_nodes.clear();
    m_bounds = {};
    m_excluded = 0;
}

uint64_t CollisionWorld::memoryBytes() const {
    return m_vertices.capacity() * sizeof(glm::vec3) + m_triangles.capacity() * sizeof(Triangle) +
           m_nodes.capacity() * sizeof(Node);
}

void CollisionWorld::build(const scene::Scene& scene) {
    CPU_PROFILE_SCOPE("Build Collision World");
    const auto start = std::chrono::steady_clock::now();
    clear();

    // --- world-space triangles of every collidable instance ---------------------------------------
    size_t vertexCount = 0, triangleCount = 0;
    for (const scene::Instance& inst : scene.instances) {
        const scene::Primitive& prim = scene.primitives[inst.primitive];
        vertexCount += prim.vertexCount;
        triangleCount += prim.indexCount / 3;
    }
    m_vertices.reserve(vertexCount);
    m_triangles.reserve(triangleCount);
    for (const scene::Instance& inst : scene.instances) {
        const scene::Primitive& prim = scene.primitives[inst.primitive];
        const bool opaque = prim.material < 0 || scene.materials[static_cast<size_t>(prim.material)].alphaMode == scene::AlphaMode::Opaque;
        // Non-opaque surfaces (glass, foliage, curtains) stay in the BVH for sound rays but the
        // player passes through them.
        if (!opaque) m_excluded += prim.indexCount / 3;
        const uint32_t base = static_cast<uint32_t>(m_vertices.size());
        for (uint32_t v = 0; v < prim.vertexCount; ++v)
            m_vertices.push_back(glm::vec3(inst.world * glm::vec4(scene.vertices[prim.vertexOffset + v].position, 1.0f)));
        for (uint32_t i = 0; i + 2 < prim.indexCount; i += 3) {
            Triangle t;
            for (int k = 0; k < 3; ++k) t.v[k] = base + scene.indices[prim.firstIndex + i + static_cast<uint32_t>(k)];
            t.material = prim.material;
            t.solid = opaque ? 1 : 0;
            m_triangles.push_back(t);
        }
    }
    if (m_triangles.empty()) {
        LOG_WARN("explore", "No collidable geometry: exploration mode will have nothing to stand on");
        return;
    }
    for (const glm::vec3& v : m_vertices) m_bounds.expand(v);

    // --- BVH -----------------------------------------------------------------------------------
    std::vector<glm::vec3> centroids(m_triangles.size());
    for (size_t i = 0; i < m_triangles.size(); ++i) {
        const Triangle& t = m_triangles[i];
        centroids[i] = (m_vertices[t.v[0]] + m_vertices[t.v[1]] + m_vertices[t.v[2]]) * (1.0f / 3.0f);
    }
    m_order.resize(m_triangles.size());
    for (uint32_t i = 0; i < m_order.size(); ++i) m_order[i] = i;
    m_nodes.reserve(m_triangles.size() / kLeafSize * 2 + 64);
    m_nodes.emplace_back();
    buildRecursive(0, static_cast<uint32_t>(m_triangles.size()), centroids, 0);
    m_nodes.shrink_to_fit();
    {
        std::vector<Triangle> ordered(m_triangles.size());
        for (size_t i = 0; i < m_order.size(); ++i) ordered[i] = m_triangles[m_order[i]];
        m_triangles.swap(ordered);
        m_order.clear();
        m_order.shrink_to_fit();
    }
    m_buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    LOG_INFO("explore", "Collision world: {} triangles ({} non-opaque: sound only), {} BVH nodes, {:.0f} MiB, built in {:.0f} ms",
             m_triangles.size(), m_excluded, m_nodes.size(), memoryBytes() / 1048576.0, m_buildMs);
}

// Builds the BVH over m_order[first, first + count) (triangle ids, partitioned in place by
// centroid). Children are adjacent (left, left + 1). The top kParallelDepth levels are split here;
// the subtrees below are built into private node lists in parallel and spliced in. Leaves index
// m_order positions; build() reorders the triangles to match afterwards.
uint32_t CollisionWorld::buildRecursive(uint32_t first, uint32_t count, std::vector<glm::vec3>& centroids, int depth) {
    // Bounds + split of one range; returns false for a leaf.
    const auto split = [&](uint32_t first, uint32_t count, Node& node, uint32_t& mid) {
        glm::vec3 bmin(FLT_MAX), bmax(-FLT_MAX), cmin(FLT_MAX), cmax(-FLT_MAX);
        for (uint32_t i = first; i < first + count; ++i) {
            const Triangle& t = m_triangles[m_order[i]];
            for (int k = 0; k < 3; ++k) {
                bmin = glm::min(bmin, m_vertices[t.v[k]]);
                bmax = glm::max(bmax, m_vertices[t.v[k]]);
            }
            cmin = glm::min(cmin, centroids[m_order[i]]);
            cmax = glm::max(cmax, centroids[m_order[i]]);
        }
        node.min = bmin;
        node.max = bmax;
        if (count <= kLeafSize) {
            node.left = first;
            node.count = count;
            return false;
        }
        const glm::vec3 extent = cmax - cmin;
        const int axis = extent.x > extent.y ? (extent.x > extent.z ? 0 : 2) : (extent.y > extent.z ? 1 : 2);
        mid = first + count / 2;
        std::nth_element(m_order.begin() + first, m_order.begin() + mid, m_order.begin() + first + count,
                         [&](uint32_t a, uint32_t b) { return centroids[a][axis] < centroids[b][axis]; });
        node.count = 0;
        return true;
    };
    const auto buildInto = [&](auto& self, std::vector<Node>& nodes, uint32_t slot, uint32_t first, uint32_t count) -> void {
        uint32_t mid = 0;
        Node node{};
        const bool inner = split(first, count, node, mid);
        if (inner) {
            node.left = static_cast<uint32_t>(nodes.size());
            nodes.emplace_back();
            nodes.emplace_back();
        }
        nodes[slot] = node;
        if (!inner) return;
        self(self, nodes, node.left, first, mid - first);
        self(self, nodes, node.left + 1, mid, first + count - mid);
    };

    struct Task {
        uint32_t slot, first, count;
    };
    std::vector<Task> tasks;
    const auto top = [&](auto& self, uint32_t slot, uint32_t first, uint32_t count, int depth) -> void {
        if (depth >= kParallelDepth || count <= 4096) {
            tasks.push_back({slot, first, count});
            return;
        }
        uint32_t mid = 0;
        Node node{};
        if (!split(first, count, node, mid)) {
            m_nodes[slot] = node;
            return;
        }
        node.left = static_cast<uint32_t>(m_nodes.size());
        m_nodes.emplace_back();
        m_nodes.emplace_back();
        m_nodes[slot] = node;
        self(self, node.left, first, mid - first, depth + 1);
        self(self, node.left + 1, mid, first + count - mid, depth + 1);
    };
    top(top, static_cast<uint32_t>(m_nodes.size()) - 1, first, count, depth);

    std::vector<std::vector<Node>> subtrees(tasks.size());
    core::parallelFor(tasks.size(), 0, [&](size_t i) {
        subtrees[i].reserve(tasks[i].count / kLeafSize * 2 + 8);
        subtrees[i].emplace_back();
        buildInto(buildInto, subtrees[i], 0, tasks[i].first, tasks[i].count);
    });
    core::setCurrentThreadName("main");
    // Splice: local node j >= 1 goes to base + j - 1; the local root replaces the reserved slot.
    for (size_t i = 0; i < tasks.size(); ++i) {
        const std::vector<Node>& local = subtrees[i];
        const uint32_t base = static_cast<uint32_t>(m_nodes.size());
        const auto remap = [base](Node node) {
            if (node.count == 0) node.left = base + node.left - 1;
            return node;
        };
        m_nodes[tasks[i].slot] = remap(local[0]);
        for (size_t j = 1; j < local.size(); ++j) m_nodes.push_back(remap(local[j]));
    }
    return 0;
}

template <typename Visit>
void CollisionWorld::traverse(const glm::vec3& boxMin, const glm::vec3& boxMax, Visit&& visit) const {
    uint32_t stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const Node& node = m_nodes[stack[--top]];
        if (glm::any(glm::lessThan(node.max, boxMin)) || glm::any(glm::greaterThan(node.min, boxMax))) continue;
        if (node.count > 0) {
            for (uint32_t i = node.left; i < node.left + node.count; ++i) visit(i);
        } else if (top < 62) {
            stack[top++] = node.left;
            stack[top++] = node.left + 1;
        }
    }
}

bool CollisionWorld::raycast(const glm::vec3& origin, const glm::vec3& direction, float maxDistance, RayHit& hit, bool acoustic) const {
    if (m_nodes.empty()) return false;
    const glm::vec3 d = glm::normalize(direction);
    const glm::vec3 invD(1.0f / (std::abs(d.x) > 1e-12f ? d.x : 1e-12f), 1.0f / (std::abs(d.y) > 1e-12f ? d.y : 1e-12f),
                         1.0f / (std::abs(d.z) > 1e-12f ? d.z : 1e-12f));
    float best = maxDistance;
    int64_t bestTri = -1;
    uint32_t stack[64];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
        const Node& node = m_nodes[stack[--top]];
        if (!rayBox(origin, invD, node.min, node.max, best)) continue;
        if (node.count > 0) {
            for (uint32_t i = node.left; i < node.left + node.count; ++i) {
                const Triangle& t = m_triangles[i];
                if (!t.solid && !acoustic) continue;
                const float dist = rayTriangle(origin, d, m_vertices[t.v[0]], m_vertices[t.v[1]], m_vertices[t.v[2]]);
                if (dist >= 0.0f && dist < best) {
                    best = dist;
                    bestTri = i;
                }
            }
        } else if (top < 62) {
            stack[top++] = node.left;
            stack[top++] = node.left + 1;
        }
    }
    if (bestTri < 0) return false;
    const Triangle& t = m_triangles[static_cast<size_t>(bestTri)];
    const glm::vec3 a = m_vertices[t.v[0]], b = m_vertices[t.v[1]], c = m_vertices[t.v[2]];
    glm::vec3 n = glm::cross(b - a, c - a);
    const float len = glm::length(n);
    n = len > 0.0f ? n / len : glm::vec3(0.0f, 1.0f, 0.0f);
    if (glm::dot(n, d) > 0.0f) n = -n;
    hit.distance = best;
    hit.position = origin + d * best;
    hit.normal = n;
    hit.material = t.material;
    hit.triangle = static_cast<uint32_t>(bestTri);
    return true;
}

bool CollisionWorld::occluded(const glm::vec3& from, const glm::vec3& to, bool acoustic) const {
    const glm::vec3 delta = to - from;
    const float distance = glm::length(delta);
    if (distance < 1e-4f) return false;
    RayHit hit;
    return raycast(from, delta / distance, distance * 0.999f, hit, acoustic);
}

void CollisionWorld::capsuleContacts(const glm::vec3& a, const glm::vec3& b, float radius, std::vector<Contact>& out) const {
    out.clear();
    if (m_nodes.empty()) return;
    const glm::vec3 boxMin = glm::min(a, b) - glm::vec3(radius), boxMax = glm::max(a, b) + glm::vec3(radius);
    traverse(boxMin, boxMax, [&](uint32_t i) {
        const Triangle& t = m_triangles[i];
        if (!t.solid) return;
        const glm::vec3 p0 = m_vertices[t.v[0]], p1 = m_vertices[t.v[1]], p2 = m_vertices[t.v[2]];
        glm::vec3 faceNormal = glm::cross(p1 - p0, p2 - p0);
        const float area = glm::length(faceNormal);
        if (area < 1e-10f) return;
        faceNormal /= area;
        // Closest pair: segment endpoints vs the triangle, segment vs each edge.
        glm::vec3 bestOnSeg = a, bestOnTri = closestPointOnTriangle(a, p0, p1, p2);
        float best = glm::dot(bestOnSeg - bestOnTri, bestOnSeg - bestOnTri);
        const auto consider = [&](const glm::vec3& s, const glm::vec3& tri) {
            const float d = glm::dot(s - tri, s - tri);
            if (d < best) {
                best = d;
                bestOnSeg = s;
                bestOnTri = tri;
            }
        };
        consider(b, closestPointOnTriangle(b, p0, p1, p2));
        const glm::vec3 edges[3][2] = {{p0, p1}, {p1, p2}, {p2, p0}};
        for (const auto& e : edges) {
            glm::vec3 cs, ct;
            closestPointsSegments(a, b, e[0], e[1], cs, ct);
            consider(cs, ct);
        }
        // A segment crossing the triangle's interior: distance 0.
        const glm::vec3 ab = b - a;
        const float segLength = glm::length(ab);
        if (segLength > 1e-6f) {
            const float hitT = rayTriangle(a, ab / segLength, p0, p1, p2);
            if (hitT >= 0.0f && hitT <= segLength) {
                best = 0.0f;
                bestOnSeg = bestOnTri = a + ab * (hitT / segLength);
            }
        }
        if (best >= radius * radius) return;
        const float distance = std::sqrt(best);
        Contact contact;
        if (distance > 1e-5f) {
            contact.normal = (bestOnSeg - bestOnTri) / distance;
        } else {
            // Axis touches or crosses the triangle: push along the face normal towards the capsule's centre.
            const glm::vec3 centre = (a + b) * 0.5f;
            contact.normal = glm::dot(centre - p0, faceNormal) >= 0.0f ? faceNormal : -faceNormal;
        }
        contact.depth = radius - distance;
        contact.material = t.material;
        out.push_back(contact);
    });
}

std::vector<glm::vec3> sampleTopSurfaces(const CollisionWorld& world, int grid, float minNormalY) {
    std::vector<glm::vec3> hits;
    if (!world.valid()) return hits;
    const core::AABB& b = world.bounds();
    for (int i = 0; i < grid; ++i)
        for (int j = 0; j < grid; ++j) {
            const glm::vec3 origin(glm::mix(b.min.x, b.max.x, (static_cast<float>(i) + 0.5f) / static_cast<float>(grid)), b.max.y + 1.0f,
                                   glm::mix(b.min.z, b.max.z, (static_cast<float>(j) + 0.5f) / static_cast<float>(grid)));
            RayHit hit;
            if (world.raycast(origin, glm::vec3(0.0f, -1.0f, 0.0f), b.max.y - b.min.y + 2.0f, hit) && hit.normal.y >= minNormalY)
                hits.push_back(hit.position);
        }
    return hits;
}

float estimateGroundLevel(const std::vector<glm::vec3>& samples) {
    if (samples.empty()) return 0.0f;
    std::map<int, size_t> bands;
    for (const glm::vec3& p : samples) ++bands[static_cast<int>(std::floor(p.y * 4.0f))];
    const size_t needed = std::max<size_t>(1, samples.size() * 3 / 100);
    for (const auto& [band, count] : bands)
        if (count >= needed) return (static_cast<float>(band) + 0.5f) * 0.25f;
    return (static_cast<float>(bands.begin()->first) + 0.5f) * 0.25f;
}

} // namespace explore
