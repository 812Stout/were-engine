// Window focus / minimize state for diagnostics (2026-11-16: the user observed GPU black screens while
// Were was unfocused or minimized; no log recorded either). The window's GLFW callbacks queue events;
// the main loop applies them here, logs each transition once (with how long the previous state lasted)
// and the status trail carries the current state. Pure logic: --window-state-test checks it on the CPU.
#pragma once

#include <cstdint>
#include <string>

namespace core {

enum class WindowEventType { FocusGained, FocusLost, Minimized, Restored, FramebufferResized };

struct WindowEvent {
    WindowEventType type = WindowEventType::FocusGained;
    int width = 0;  // FramebufferResized
    int height = 0;
};

class WindowStateTracker {
public:
    // Applies an event at 'seconds' (program time). Returns the line to log, or empty when the event
    // changes nothing (repeated focus events, an unchanged size).
    std::string apply(const WindowEvent& event, double seconds);

    bool focused() const { return m_focused; }
    bool minimized() const { return m_minimized || m_width == 0 || m_height == 0; }
    int width() const { return m_width; }
    int height() const { return m_height; }
    // "focused" / "unfocused" / "minimized", and for how long (status trail).
    std::string describe(double seconds) const;
    uint32_t focusLosses() const { return m_focusLosses; }
    uint32_t minimizes() const { return m_minimizes; }

    void setInitialSize(int width, int height) { m_width = width; m_height = height; }

private:
    const char* label() const { return minimized() ? "minimized" : (m_focused ? "focused" : "unfocused"); }

    bool m_focused = true;
    bool m_minimized = false;
    int m_width = -1, m_height = -1; // unknown until set
    double m_since = 0.0;            // when the current focus / minimize state began
    uint32_t m_focusLosses = 0;
    uint32_t m_minimizes = 0;
};

// CPU-only test (--window-state-test). 0 = passed.
int runWindowStateTest();

} // namespace core
