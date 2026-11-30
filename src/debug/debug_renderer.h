// Vulkan backend for DebugDraw: uploads the frame's debug vertices into per-frame-slot
// buffers and draws them with their own pipelines, independent of scene geometry.
#pragma once

#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <filesystem>
#include <vector>

namespace gfx {
class VulkanContext;
}

namespace dbg {

class DebugDraw;
class DebugFont;

class DebugRenderer {
public:
    void init(gfx::VulkanContext& context, const std::filesystem::path& shaderDirectory, VkFormat colorFormat,
              VkFormat depthFormat, const DebugFont& font, uint32_t frameSlots);
    void shutdown();

    // Pipelines bake in the attachment formats; call when the swapchain format changes.
    void recreatePipelines(VkFormat colorFormat, VkFormat depthFormat);

    // Copies this frame's debug geometry to the slot's buffers. The slot's previous frame must
    // have finished on the GPU. Returns false when there is nothing to draw.
    bool upload(uint32_t slot, const DebugDraw& draw);

    // Records the draws. Must be inside a rendering pass with colour and depth attachments.
    void draw(VkCommandBuffer cmd, uint32_t slot, const glm::mat4& viewProjection, VkExtent2D extent);

private:
    struct SlotData {
        gfx::Buffer lineBuffer;
        gfx::Buffer triangleBuffer;
        uint32_t testedLineVertices = 0;
        uint32_t overlayLineVertices = 0;
        uint32_t triangleVertices = 0;
    };

    void createPipelines(VkFormat colorFormat, VkFormat depthFormat);
    void destroyPipelines();
    void ensureCapacity(gfx::Buffer& buffer, VkDeviceSize bytes, const char* name);

    gfx::VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    std::vector<SlotData> m_slots;

    gfx::Image m_fontImage;
    VkSampler m_fontSampler = VK_NULL_HANDLE;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_fontSetLayout = VK_NULL_HANDLE;
    VkDescriptorSet m_fontSet = VK_NULL_HANDLE;

    VkPipelineLayout m_lineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_triangleLayout = VK_NULL_HANDLE;
    VkPipeline m_lineTestedPipeline = VK_NULL_HANDLE;
    VkPipeline m_lineOverlayPipeline = VK_NULL_HANDLE;
    VkPipeline m_trianglePipeline = VK_NULL_HANDLE;
};

} // namespace dbg
