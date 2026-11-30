// Immediate-mode debug drawing: 3D wireframe primitives and 2D screen-space text/rectangles.
//
// This class only accumulates vertices; it knows nothing about Vulkan. A backend
// (debug_renderer) uploads and draws the lists each frame, separately from scene geometry.
// Primitives last for one frame unless a duration is given. Main-thread only.
#pragma once

#include "core/math.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace dbg {

class DebugFont;

// RGBA8, red in the lowest byte (matches VK_FORMAT_R8G8B8A8_UNORM vertex attributes).
using Color = uint32_t;

constexpr Color rgba(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) {
    return static_cast<Color>(r) | (static_cast<Color>(g) << 8) | (static_cast<Color>(b) << 16) |
           (static_cast<Color>(a) << 24);
}

namespace colors {
constexpr Color White = rgba(255, 255, 255);
constexpr Color Black = rgba(0, 0, 0);
constexpr Color Gray = rgba(150, 150, 150);
constexpr Color Red = rgba(240, 70, 60);
constexpr Color Green = rgba(80, 220, 90);
constexpr Color Blue = rgba(70, 130, 250);
constexpr Color Yellow = rgba(250, 220, 60);
constexpr Color Orange = rgba(250, 150, 40);
constexpr Color Cyan = rgba(70, 220, 230);
constexpr Color Magenta = rgba(230, 80, 220);
} // namespace colors

// Stable pseudo-random colour for an index (object ids, mesh ids, ...).
Color colorFromIndex(uint32_t index);

enum class DepthMode : uint8_t {
    Tested,      // hidden behind scene geometry
    AlwaysOnTop, // drawn over everything ("x-ray")
};

struct LineVertex {
    glm::vec3 position;
    Color color;
};

struct Vertex2D {
    glm::vec2 position; // pixels, origin top-left
    glm::vec2 uv;
    Color color;
};

class DebugDraw {
public:
    // The font provides glyph metrics for text and the solid texel for rectangles.
    void setFont(const DebugFont* font) { m_font = font; }
    const DebugFont* font() const { return m_font; }

    // When disabled every draw call returns immediately and nothing is rendered.
    void setEnabled(bool enabled) { m_enabled = enabled; }
    bool enabled() const { return m_enabled; }

    // Starts a new frame: drops last frame's primitives, keeps timed ones that are still alive.
    void beginFrame(const glm::mat4& viewProjection, const glm::vec2& viewportSize, float deltaSeconds);

    // Drops everything, including timed primitives that have not expired yet.
    void clear();

    // --- 3D wireframe primitives ---------------------------------------------------------
    void line(const glm::vec3& a, const glm::vec3& b, Color color, DepthMode depth = DepthMode::Tested,
              float duration = 0.0f);
    void aabb(const core::AABB& box, Color color, DepthMode depth = DepthMode::Tested, float duration = 0.0f);
    // Oriented box: 'box' in local space transformed by 'transform'.
    void orientedBox(const glm::mat4& transform, const core::AABB& box, Color color,
                     DepthMode depth = DepthMode::Tested, float duration = 0.0f);
    // Red/green/blue lines along the transform's X/Y/Z axes.
    void axes(const glm::mat4& transform, float size, DepthMode depth = DepthMode::AlwaysOnTop, float duration = 0.0f);
    // Frustum described by the inverse of a view-projection matrix (depth range 0..1).
    void frustum(const glm::mat4& inverseViewProjection, Color color, DepthMode depth = DepthMode::Tested,
                 float duration = 0.0f);
    void circle(const glm::vec3& center, const glm::vec3& normal, float radius, Color color,
                DepthMode depth = DepthMode::Tested, float duration = 0.0f, int segments = 32);
    void sphere(const glm::vec3& center, float radius, Color color, DepthMode depth = DepthMode::Tested,
                float duration = 0.0f);
    void cross(const glm::vec3& position, float size, Color color, DepthMode depth = DepthMode::Tested,
               float duration = 0.0f);
    void arrow(const glm::vec3& from, const glm::vec3& to, Color color, DepthMode depth = DepthMode::Tested,
               float duration = 0.0f);
    void cylinder(const glm::vec3& base, const glm::vec3& top, float radius, Color color,
                  DepthMode depth = DepthMode::Tested, float duration = 0.0f);
    // Grid on the XZ plane.
    void grid(const glm::vec3& center, float cellSize, int halfCellCount, Color color,
              DepthMode depth = DepthMode::Tested);

    // --- text ----------------------------------------------------------------------------
    // Screen-space text; (x, y) is the top-left corner in pixels. '\n' starts a new line.
    void text(float x, float y, std::string_view text, Color color = colors::White, bool shadow = false);
    // Text anchored to a world position (centered); skipped when behind the camera.
    void text3D(const glm::vec3& worldPosition, std::string_view text, Color color = colors::White);

    // --- 2D shapes -----------------------------------------------------------------------
    void rect(float x, float y, float width, float height, Color color);
    void rectOutline(float x, float y, float width, float height, Color color, float thickness = 1.0f);
    void line2D(const glm::vec2& a, const glm::vec2& b, Color color, float thickness = 1.0f);

    // --- output for the backend ----------------------------------------------------------
    const std::vector<LineVertex>& lines(DepthMode depth) const { return m_lines[static_cast<size_t>(depth)]; }
    const std::vector<Vertex2D>& triangles2D() const { return m_triangles; }
    bool empty() const { return m_lines[0].empty() && m_lines[1].empty() && m_triangles.empty(); }

    float lineHeight() const;
    float textWidth(std::string_view text) const;
    glm::vec2 viewportSize() const { return m_viewport; }
    // Projects a world position to pixels; false if it is behind the camera.
    bool project(const glm::vec3& worldPosition, glm::vec2& outPixels) const;

private:
    struct TimedLine {
        LineVertex a;
        LineVertex b;
        float remaining;
        DepthMode depth;
    };

    void quad(const glm::vec2& p0, const glm::vec2& p1, const glm::vec2& p2, const glm::vec2& p3,
              const glm::vec2& uv0, const glm::vec2& uv1, Color color);

    const DebugFont* m_font = nullptr;
    bool m_enabled = true;
    glm::mat4 m_viewProjection{1.0f};
    glm::vec2 m_viewport{1.0f};

    std::vector<LineVertex> m_lines[2];
    std::vector<Vertex2D> m_triangles;
    std::vector<TimedLine> m_timedLines;
};

// Shared instance so any system can emit debug geometry without plumbing a reference.
DebugDraw& debugDraw();

} // namespace dbg
