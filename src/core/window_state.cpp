#include "core/window_state.h"

#include <cstdio>
#include <format>

namespace core {

std::string WindowStateTracker::apply(const WindowEvent& event, double seconds) {
    const std::string before = label();
    const double lasted = seconds - m_since;
    switch (event.type) {
    case WindowEventType::FocusGained:
        if (m_focused) return {};
        m_focused = true;
        break;
    case WindowEventType::FocusLost:
        if (!m_focused) return {};
        m_focused = false;
        ++m_focusLosses;
        break;
    case WindowEventType::Minimized:
        if (m_minimized) return {};
        m_minimized = true;
        ++m_minimizes;
        break;
    case WindowEventType::Restored:
        if (!m_minimized) return {};
        m_minimized = false;
        break;
    case WindowEventType::FramebufferResized: {
        if (event.width == m_width && event.height == m_height) return {};
        const bool wasZero = minimized();
        m_width = event.width;
        m_height = event.height;
        if (wasZero == minimized())
            return std::format("framebuffer {}x{}", m_width, m_height);
        break; // a zero size starts / ends the minimized state: reported as a state change below
    }
    }
    const std::string after = label();
    if (after == before) {
        // The event changed a flag but not the visible state (focus while minimized, iconify after
        // the zero size, restore before the size returns).
        const char* what = event.type == WindowEventType::FocusLost   ? "lost focus"
                           : event.type == WindowEventType::FocusGained ? "gained focus"
                           : event.type == WindowEventType::Minimized   ? "iconified"
                                                                        : "restored, framebuffer still empty";
        return std::format("window {} ({})", after, what);
    }
    m_since = seconds;
    std::string line = std::format("window {} -> {} after {:.1f} s (framebuffer {}x{})", before, after, lasted, m_width, m_height);
    if (after == "minimized") line += "; rendering paused (no GPU work is submitted while minimized)";
    if (before == "minimized") line += "; rendering resumed";
    return line;
}

std::string WindowStateTracker::describe(double seconds) const {
    return std::format("window {} {:.0f} s", label(), seconds - m_since);
}

// --- CPU-only test -------------------------------------------------------------------------------
namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
}
} // namespace

int runWindowStateTest() {
    std::printf("Window state test (CPU only)\n");
    WindowStateTracker t;
    t.setInitialSize(1920, 1009);
    check(t.focused() && !t.minimized() && t.describe(5.0) == "window focused 5 s", "starts focused, not minimized");

    std::string line = t.apply({WindowEventType::FocusLost}, 10.0);
    check(line == "window focused -> unfocused after 10.0 s (framebuffer 1920x1009)" && !t.focused(), "alt-tab: focus lost logged with duration (" + line + ")");
    check(t.apply({WindowEventType::FocusLost}, 11.0).empty(), "a repeated focus-lost event logs nothing");
    check(t.describe(40.0) == "window unfocused 30 s", "trail: unfocused and for how long");

    // Minimize: GLFW reports iconify and a 0x0 framebuffer, in either order.
    line = t.apply({WindowEventType::FramebufferResized, 0, 0}, 50.0);
    check(t.minimized() && line.find("unfocused -> minimized") != std::string::npos && line.find("rendering paused") != std::string::npos,
          "0x0 framebuffer: minimized, rendering paused (" + line + ")");
    line = t.apply({WindowEventType::Minimized}, 50.0);
    check(line == "window minimized (iconified)", "iconify after the zero size: no second transition (" + line + ")");
    check(t.minimizes() == 1, "minimize counted once");

    line = t.apply({WindowEventType::Restored}, 80.0);
    check(t.minimized() && line == "window minimized (restored, framebuffer still empty)",
          "restore while the framebuffer is still 0x0 stays minimized: rendering stays paused (" + line + ")");
    line = t.apply({WindowEventType::FramebufferResized, 1920, 1009}, 80.1);
    check(!t.minimized() && line.find("minimized -> unfocused") != std::string::npos && line.find("rendering resumed") != std::string::npos,
          "size back: rendering resumed (" + line + ")");
    line = t.apply({WindowEventType::FocusGained}, 81.0);
    check(t.focused() && line.find("unfocused -> focused") != std::string::npos, "focus back (" + line + ")");
    check(t.apply({WindowEventType::FramebufferResized, 1600, 900}, 90.0) == "framebuffer 1600x900", "a plain resize is logged as a size only");
    check(t.apply({WindowEventType::FramebufferResized, 1600, 900}, 91.0).empty(), "an unchanged size logs nothing");
    check(t.focusLosses() == 1, "one focus loss counted");

    std::printf("Window state test: %d of %d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}

} // namespace core
