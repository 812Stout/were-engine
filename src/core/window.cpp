#include "core/window.h"

#include "core/assert.h"
#include "core/log.h"

#include <GLFW/glfw3.h>

namespace core {

namespace {
int g_windowCount = 0;

void glfwErrorCallback(int code, const char* description) {
    LOG_ERROR("window", "GLFW error {}: {}", code, description ? description : "(no description)");
}
} // namespace

Window::Window(int width, int height, const std::string& title, bool visible) {
    if (g_windowCount == 0) {
        glfwSetErrorCallback(glfwErrorCallback);
        if (!glfwInit()) SPZ_FATAL("glfwInit failed");
    }
    if (!glfwVulkanSupported()) {
        if (g_windowCount == 0) glfwTerminate();
        SPZ_FATAL("GLFW reports no Vulkan loader/ICD on this system");
    }

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    m_window = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!m_window) {
        if (g_windowCount == 0) glfwTerminate();
        SPZ_FATAL("glfwCreateWindow failed ({}x{})", width, height);
    }
    ++g_windowCount;

    glfwSetWindowUserPointer(m_window, this);

    glfwSetKeyCallback(m_window, [](GLFWwindow* w, int key, int, int action, int) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        if (key < 0 || key >= kMaxKeys) return;
        if (action == GLFW_PRESS) {
            self->m_keyDown[key] = true;
            self->m_keyPressed[key] = true;
        } else if (action == GLFW_RELEASE) {
            self->m_keyDown[key] = false;
        }
    });
    glfwSetMouseButtonCallback(m_window, [](GLFWwindow* w, int button, int action, int) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        if (button < 0 || button >= kMaxButtons) return;
        if (action == GLFW_PRESS) {
            self->m_mouseDown[button] = true;
            self->m_mousePressed[button] = true;
        } else if (action == GLFW_RELEASE) {
            self->m_mouseDown[button] = false;
        }
    });
    glfwSetCursorPosCallback(m_window, [](GLFWwindow* w, double x, double y) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        if (self->m_haveLastCursor)
            self->m_mouseDelta += glm::vec2(glm::dvec2(x, y) - self->m_lastCursor);
        self->m_lastCursor = {x, y};
        self->m_haveLastCursor = true;
    });
    glfwSetScrollCallback(m_window, [](GLFWwindow* w, double, double yoffset) {
        static_cast<Window*>(glfwGetWindowUserPointer(w))->m_scrollDelta += static_cast<float>(yoffset);
    });
    glfwSetFramebufferSizeCallback(m_window, [](GLFWwindow* w, int width, int height) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        self->m_resized = true;
        if (self->m_events.size() < 64) self->m_events.push_back({WindowEventType::FramebufferResized, width, height});
    });
    glfwSetWindowIconifyCallback(m_window, [](GLFWwindow* w, int iconified) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        if (self->m_events.size() < 64) self->m_events.push_back({iconified ? WindowEventType::Minimized : WindowEventType::Restored});
    });
    glfwSetWindowFocusCallback(m_window, [](GLFWwindow* w, int focused) {
        // Losing focus while keys are held would otherwise leave them stuck.
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(w));
        if (self->m_events.size() < 64) self->m_events.push_back({focused ? WindowEventType::FocusGained : WindowEventType::FocusLost});
        if (!focused) {
            self->m_keyDown.fill(false);
            self->m_mouseDown.fill(false);
        }
    });
}

Window::~Window() {
    if (m_window) {
        glfwDestroyWindow(m_window);
        if (--g_windowCount == 0) glfwTerminate();
    }
}

void Window::pollEvents() {
    m_keyPressed.fill(false);
    m_mousePressed.fill(false);
    m_mouseDelta = glm::vec2(0.0f);
    m_scrollDelta = 0.0f;
    glfwPollEvents();
}

void Window::waitEvents() {
    m_keyPressed.fill(false);
    m_mousePressed.fill(false);
    m_mouseDelta = glm::vec2(0.0f);
    m_scrollDelta = 0.0f;
    glfwWaitEventsTimeout(0.1);
}

bool Window::shouldClose() const { return glfwWindowShouldClose(m_window) != 0; }
void Window::requestClose() { glfwSetWindowShouldClose(m_window, GLFW_TRUE); }
void Window::setTitle(const std::string& title) { glfwSetWindowTitle(m_window, title.c_str()); }

void Window::setSize(int width, int height) { glfwSetWindowSize(m_window, width, height); }
void Window::iconify() { glfwIconifyWindow(m_window); }
void Window::restore() { glfwRestoreWindow(m_window); }

glm::ivec2 Window::framebufferSize() const {
    int w = 0, h = 0;
    glfwGetFramebufferSize(m_window, &w, &h);
    return {w, h};
}

bool Window::minimized() const {
    const glm::ivec2 size = framebufferSize();
    return size.x == 0 || size.y == 0;
}

std::vector<WindowEvent> Window::consumeEvents() {
    std::vector<WindowEvent> events;
    events.swap(m_events);
    return events;
}

bool Window::consumeResized() {
    const bool resized = m_resized;
    m_resized = false;
    return resized;
}

float Window::contentScale() const {
    float sx = 1.0f, sy = 1.0f;
    glfwGetWindowContentScale(m_window, &sx, &sy);
    return sx > 0.0f ? sx : 1.0f;
}

bool Window::keyDown(int key) const { return key >= 0 && key < kMaxKeys && m_keyDown[key]; }
bool Window::keyPressed(int key) const { return key >= 0 && key < kMaxKeys && m_keyPressed[key]; }
bool Window::mouseDown(int button) const {
    return button >= 0 && button < kMaxButtons && m_mouseDown[button];
}
bool Window::mousePressed(int button) const {
    return button >= 0 && button < kMaxButtons && m_mousePressed[button];
}

void Window::setCursorCaptured(bool captured) {
    if (captured == m_cursorCaptured) return;
    m_cursorCaptured = captured;
    glfwSetInputMode(m_window, GLFW_CURSOR, captured ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    if (glfwRawMouseMotionSupported())
        glfwSetInputMode(m_window, GLFW_RAW_MOUSE_MOTION, captured ? GLFW_TRUE : GLFW_FALSE);
    // The cursor jumps when the mode changes; do not turn that into a camera movement.
    m_haveLastCursor = false;
    m_mouseDelta = glm::vec2(0.0f);
}

} // namespace core
