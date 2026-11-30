// Dear ImGui integration: context, GLFW input backend and the Vulkan renderer backend
// (dynamic rendering, drawn by the renderer's "Developer UI" pass).
//
// The panels themselves are built by the application (core/application_ui.cpp); this class
// only owns the ImGui lifecycle. While the interface is hidden no ImGui frame is started and
// nothing is recorded, so it costs nothing beyond GLFW's input callbacks.
#pragma once

#include "renderer/vk_common.h"

#include <filesystem>
#include <string>

struct GLFWwindow;

namespace gfx {
class VulkanContext;
}

namespace dbg {

class DevUi {
public:
    DevUi() = default;
    ~DevUi() { shutdown(); }
    DevUi(const DevUi&) = delete;
    DevUi& operator=(const DevUi&) = delete;

    void init(gfx::VulkanContext& context, GLFWwindow* window, VkFormat colorFormat, uint32_t imageCount,
              float contentScale, const std::filesystem::path& layoutFile);
    void shutdown();

    // The swapchain format is baked into the backend's pipeline.
    void setColorFormat(VkFormat format);

    bool visible() const { return m_visible; }
    void setVisible(bool visible) { m_visible = visible; }

    // True while the mouse/keyboard is used by the interface; the application ignores the
    // input for camera control and hotkeys then. Always false while hidden.
    bool wantsMouse() const;
    bool wantsKeyboard() const;

    // Starts a UI frame. Only call while visible; follow with the application's panel code and
    // endFrame().
    void beginFrame();
    void endFrame();
    // Records the draw data of the last endFrame() into a rendering pass on the swapchain.
    void record(VkCommandBuffer cmd);

    // Registers an image for ImGui::Image(). Returns an ImTextureID-compatible handle.
    VkDescriptorSet addTexture(VkSampler sampler, VkImageView view);
    void removeTexture(VkDescriptorSet set);

private:
    void initVulkanBackend(VkFormat colorFormat);

    gfx::VulkanContext* m_context = nullptr;
    uint32_t m_imageCount = 2;
    bool m_initialized = false;
    bool m_vulkanInitialized = false;
    bool m_visible = false;
    bool m_frameReady = false;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
    std::string m_layoutFile; // ImGui keeps a pointer to the string
};

} // namespace dbg
