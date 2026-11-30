#include "debug/debug_draw.h"

#include "debug/debug_font.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>

namespace dbg {

DebugDraw& debugDraw() {
    static DebugDraw instance;
    return instance;
}

Color colorFromIndex(uint32_t index) {
    // Golden-ratio hue stepping gives well separated colours for neighbouring indices.
    const float hue = std::fmod(static_cast<float>(index) * 0.61803398875f, 1.0f) * 6.0f;
    const float x = 1.0f - std::fabs(std::fmod(hue, 2.0f) - 1.0f);
    float r = 0.0f, g = 0.0f, b = 0.0f;
    switch (static_cast<int>(hue)) {
    case 0: r = 1.0f; g = x; break;
    case 1: r = x; g = 1.0f; break;
    case 2: g = 1.0f; b = x; break;
    case 3: g = x; b = 1.0f; break;
    case 4: r = x; b = 1.0f; break;
    default: r = 1.0f; b = x; break;
    }
    const auto toByte = [](float v) { return static_cast<uint8_t>(90.0f + v * 165.0f); };
    return rgba(toByte(r), toByte(g), toByte(b));
}

void DebugDraw::beginFrame(const glm::mat4& viewProjection, const glm::vec2& viewportSize, float deltaSeconds) {
    m_viewProjection = viewProjection;
    m_viewport = glm::max(viewportSize, glm::vec2(1.0f));
    m_lines[0].clear();
    m_lines[1].clear();
    m_triangles.clear();

    // Age timed primitives and re-emit the survivors.
    std::erase_if(m_timedLines, [deltaSeconds](TimedLine& timed) {
        timed.remaining -= deltaSeconds;
        return timed.remaining <= 0.0f;
    });
    if (m_enabled) {
        for (const TimedLine& timed : m_timedLines) {
            std::vector<LineVertex>& list = m_lines[static_cast<size_t>(timed.depth)];
            list.push_back(timed.a);
            list.push_back(timed.b);
        }
    }
}

void DebugDraw::clear() {
    m_lines[0].clear();
    m_lines[1].clear();
    m_triangles.clear();
    m_timedLines.clear();
}

// ---------------------------------------------------------------------------------------------
// 3D
// ---------------------------------------------------------------------------------------------

void DebugDraw::line(const glm::vec3& a, const glm::vec3& b, Color color, DepthMode depth, float duration) {
    if (!m_enabled) return;
    std::vector<LineVertex>& list = m_lines[static_cast<size_t>(depth)];
    list.push_back({a, color});
    list.push_back({b, color});
    if (duration > 0.0f) m_timedLines.push_back({{a, color}, {b, color}, duration, depth});
}

void DebugDraw::orientedBox(const glm::mat4& transform, const core::AABB& box, Color color, DepthMode depth,
                            float duration) {
    if (!m_enabled) return;
    glm::vec3 corners[8];
    for (int i = 0; i < 8; ++i) {
        const glm::vec3 local((i & 1) ? box.max.x : box.min.x, (i & 2) ? box.max.y : box.min.y,
                              (i & 4) ? box.max.z : box.min.z);
        corners[i] = glm::vec3(transform * glm::vec4(local, 1.0f));
    }
    static const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                     {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (const auto& edge : edges) line(corners[edge[0]], corners[edge[1]], color, depth, duration);
}

void DebugDraw::aabb(const core::AABB& box, Color color, DepthMode depth, float duration) {
    orientedBox(glm::mat4(1.0f), box, color, depth, duration);
}

void DebugDraw::axes(const glm::mat4& transform, float size, DepthMode depth, float duration) {
    if (!m_enabled) return;
    const glm::vec3 origin(transform[3]);
    line(origin, origin + glm::normalize(glm::vec3(transform[0])) * size, colors::Red, depth, duration);
    line(origin, origin + glm::normalize(glm::vec3(transform[1])) * size, colors::Green, depth, duration);
    line(origin, origin + glm::normalize(glm::vec3(transform[2])) * size, colors::Blue, depth, duration);
}

void DebugDraw::frustum(const glm::mat4& inverseViewProjection, Color color, DepthMode depth, float duration) {
    if (!m_enabled) return;
    glm::vec3 corners[8];
    for (int i = 0; i < 8; ++i) {
        const glm::vec4 ndc((i & 1) ? 1.0f : -1.0f, (i & 2) ? 1.0f : -1.0f, (i & 4) ? 1.0f : 0.0f, 1.0f);
        const glm::vec4 world = inverseViewProjection * ndc;
        corners[i] = glm::vec3(world) / world.w;
    }
    static const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                     {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
    for (const auto& edge : edges) line(corners[edge[0]], corners[edge[1]], color, depth, duration);
}

void DebugDraw::circle(const glm::vec3& center, const glm::vec3& normal, float radius, Color color, DepthMode depth,
                       float duration, int segments) {
    if (!m_enabled) return;
    const glm::vec3 n = glm::normalize(normal);
    const glm::vec3 helper = std::fabs(n.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 u = glm::normalize(glm::cross(helper, n));
    const glm::vec3 v = glm::cross(n, u);
    segments = std::max(segments, 3);
    glm::vec3 previous = center + u * radius;
    for (int i = 1; i <= segments; ++i) {
        const float angle = glm::two_pi<float>() * static_cast<float>(i) / static_cast<float>(segments);
        const glm::vec3 point = center + (u * std::cos(angle) + v * std::sin(angle)) * radius;
        line(previous, point, color, depth, duration);
        previous = point;
    }
}

void DebugDraw::sphere(const glm::vec3& center, float radius, Color color, DepthMode depth, float duration) {
    circle(center, glm::vec3(1.0f, 0.0f, 0.0f), radius, color, depth, duration);
    circle(center, glm::vec3(0.0f, 1.0f, 0.0f), radius, color, depth, duration);
    circle(center, glm::vec3(0.0f, 0.0f, 1.0f), radius, color, depth, duration);
}

void DebugDraw::cross(const glm::vec3& position, float size, Color color, DepthMode depth, float duration) {
    const float h = size * 0.5f;
    line(position - glm::vec3(h, 0.0f, 0.0f), position + glm::vec3(h, 0.0f, 0.0f), color, depth, duration);
    line(position - glm::vec3(0.0f, h, 0.0f), position + glm::vec3(0.0f, h, 0.0f), color, depth, duration);
    line(position - glm::vec3(0.0f, 0.0f, h), position + glm::vec3(0.0f, 0.0f, h), color, depth, duration);
}

void DebugDraw::arrow(const glm::vec3& from, const glm::vec3& to, Color color, DepthMode depth, float duration) {
    if (!m_enabled) return;
    line(from, to, color, depth, duration);
    const glm::vec3 delta = to - from;
    const float length = glm::length(delta);
    if (length < 1e-6f) return;
    const glm::vec3 dir = delta / length;
    const glm::vec3 helper = std::fabs(dir.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 side = glm::normalize(glm::cross(dir, helper));
    const glm::vec3 up = glm::cross(side, dir);
    const float head = std::min(length * 0.25f, 0.3f);
    const glm::vec3 base = to - dir * head;
    for (const glm::vec3& offset : {side, -side, up, -up}) line(to, base + offset * head * 0.4f, color, depth, duration);
}

void DebugDraw::cylinder(const glm::vec3& base, const glm::vec3& top, float radius, Color color, DepthMode depth,
                         float duration) {
    if (!m_enabled) return;
    const glm::vec3 axis = top - base;
    if (glm::dot(axis, axis) < 1e-12f) return;
    circle(base, axis, radius, color, depth, duration);
    circle(top, axis, radius, color, depth, duration);
    const glm::vec3 n = glm::normalize(axis);
    const glm::vec3 helper = std::fabs(n.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 u = glm::normalize(glm::cross(helper, n)) * radius;
    const glm::vec3 v = glm::cross(n, u);
    for (const glm::vec3& offset : {u, -u, v, -v}) line(base + offset, top + offset, color, depth, duration);
}

void DebugDraw::grid(const glm::vec3& center, float cellSize, int halfCellCount, Color color, DepthMode depth) {
    if (!m_enabled) return;
    const float extent = cellSize * static_cast<float>(halfCellCount);
    for (int i = -halfCellCount; i <= halfCellCount; ++i) {
        const float offset = cellSize * static_cast<float>(i);
        line(center + glm::vec3(offset, 0.0f, -extent), center + glm::vec3(offset, 0.0f, extent), color, depth);
        line(center + glm::vec3(-extent, 0.0f, offset), center + glm::vec3(extent, 0.0f, offset), color, depth);
    }
}

// ---------------------------------------------------------------------------------------------
// 2D
// ---------------------------------------------------------------------------------------------

void DebugDraw::quad(const glm::vec2& p0, const glm::vec2& p1, const glm::vec2& p2, const glm::vec2& p3,
                     const glm::vec2& uv0, const glm::vec2& uv1, Color color) {
    // p0..p3 clockwise from top-left; uv0 = top-left, uv1 = bottom-right.
    const Vertex2D v0{p0, uv0, color};
    const Vertex2D v1{p1, {uv1.x, uv0.y}, color};
    const Vertex2D v2{p2, uv1, color};
    const Vertex2D v3{p3, {uv0.x, uv1.y}, color};
    m_triangles.insert(m_triangles.end(), {v0, v1, v2, v0, v2, v3});
}

void DebugDraw::rect(float x, float y, float width, float height, Color color) {
    if (!m_enabled || !m_font) return;
    const glm::vec2 uv = m_font->whiteUV();
    quad({x, y}, {x + width, y}, {x + width, y + height}, {x, y + height}, uv, uv, color);
}

void DebugDraw::rectOutline(float x, float y, float width, float height, Color color, float thickness) {
    rect(x, y, width, thickness, color);
    rect(x, y + height - thickness, width, thickness, color);
    rect(x, y + thickness, thickness, height - 2.0f * thickness, color);
    rect(x + width - thickness, y + thickness, thickness, height - 2.0f * thickness, color);
}

void DebugDraw::line2D(const glm::vec2& a, const glm::vec2& b, Color color, float thickness) {
    if (!m_enabled || !m_font) return;
    const glm::vec2 delta = b - a;
    const float length = glm::length(delta);
    if (length < 1e-4f) return;
    const glm::vec2 normal = glm::vec2(-delta.y, delta.x) / length * (thickness * 0.5f);
    const glm::vec2 uv = m_font->whiteUV();
    quad(a + normal, b + normal, b - normal, a - normal, uv, uv, color);
}

void DebugDraw::text(float x, float y, std::string_view text, Color color, bool shadow) {
    if (!m_enabled || !m_font || !m_font->valid()) return;
    if (shadow) this->text(x + 1.0f, y + 1.0f, text, rgba(0, 0, 0, static_cast<uint8_t>(color >> 24)), false);

    // Snap to whole pixels so glyphs stay crisp.
    const float startX = std::round(x);
    float penX = startX;
    float baseline = std::round(y) + m_font->ascent();
    for (const char c : text) {
        if (c == '\n') {
            penX = startX;
            baseline += m_font->lineHeight();
            continue;
        }
        const Glyph* g = m_font->glyph(c);
        if (!g) g = m_font->glyph('?');
        if (!g) continue;
        if (c != ' ') {
            quad({penX + g->x0, baseline + g->y0}, {penX + g->x1, baseline + g->y0}, {penX + g->x1, baseline + g->y1},
                 {penX + g->x0, baseline + g->y1}, {g->u0, g->v0}, {g->u1, g->v1}, color);
        }
        penX += g->advance;
    }
}

bool DebugDraw::project(const glm::vec3& worldPosition, glm::vec2& outPixels) const {
    const glm::vec4 clip = m_viewProjection * glm::vec4(worldPosition, 1.0f);
    if (clip.w <= 1e-4f) return false;
    const glm::vec2 ndc = glm::vec2(clip) / clip.w;
    outPixels = (ndc * 0.5f + 0.5f) * m_viewport;
    return true;
}

void DebugDraw::text3D(const glm::vec3& worldPosition, std::string_view text, Color color) {
    if (!m_enabled || !m_font || !m_font->valid()) return;
    glm::vec2 pixel;
    if (!project(worldPosition, pixel)) return;
    if (pixel.x < -200.0f || pixel.y < -50.0f || pixel.x > m_viewport.x + 200.0f || pixel.y > m_viewport.y + 50.0f)
        return;
    this->text(pixel.x - m_font->textWidth(text) * 0.5f, pixel.y - m_font->lineHeight() * 0.5f, text, color, true);
}

float DebugDraw::lineHeight() const { return m_font ? m_font->lineHeight() : 16.0f; }
float DebugDraw::textWidth(std::string_view text) const { return m_font ? m_font->textWidth(text) : 0.0f; }

} // namespace dbg
