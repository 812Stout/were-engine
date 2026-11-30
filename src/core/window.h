// GLFW window wrapper: creation, event polling and per-frame input state.
#pragma once

#include <glm/glm.hpp>

#include "core/window_state.h"

#include <array>
#include <string>
#include <vector>

struct GLFWwindow;

namespace core {

class Window {
public:
    // visible = false: a hidden window (the ray tracing compile check child process needs a surface only).
    Window(int width, int height, const std::string& title, bool visible = true);
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    GLFWwindow* handle() const { return m_window; }

    // Clears per-frame input (edges, deltas) and pumps the OS event queue.
    void pollEvents();
    // Blocks until an event arrives; used while the window is minimized.
    void waitEvents();

    bool shouldClose() const;
    void requestClose();
    void setTitle(const std::string& title);
    void setSize(int width, int height);
    void iconify();
    void restore();

    glm::ivec2 framebufferSize() const;
    bool minimized() const;
    // True once after the framebuffer size changed.
    bool consumeResized();
    // Focus / minimize / framebuffer events since the last call (diagnostics: core/window_state.h).
    std::vector<WindowEvent> consumeEvents();
    float contentScale() const;

    bool keyDown(int key) const;      // held
    bool keyPressed(int key) const;   // went down this frame
    bool mouseDown(int button) const;
    bool mousePressed(int button) const;
    glm::vec2 mouseDelta() const { return m_mouseDelta; }
    float scrollDelta() const { return m_scrollDelta; }

    void setCursorCaptured(bool captured);
    bool cursorCaptured() const { return m_cursorCaptured; }

private:
    static constexpr int kMaxKeys = 512;
    static constexpr int kMaxButtons = 8;

    GLFWwindow* m_window = nullptr;
    std::array<bool, kMaxKeys> m_keyDown{};
    std::array<bool, kMaxKeys> m_keyPressed{};
    std::array<bool, kMaxButtons> m_mouseDown{};
    std::array<bool, kMaxButtons> m_mousePressed{};
    glm::vec2 m_mouseDelta{0.0f};
    glm::dvec2 m_lastCursor{0.0};
    bool m_haveLastCursor = false;
    float m_scrollDelta = 0.0f;
    bool m_cursorCaptured = false;
    bool m_resized = false;
    std::vector<WindowEvent> m_events;
};

} // namespace core
