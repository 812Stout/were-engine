// Post-processing chain: HDR scene colour -> tone mapping -> (FXAA) -> swapchain, plus the
// shadow map preview tiles.
//
//   FXAA on:   tonemap.frag writes sRGB-encoded colour + luma into an RGBA8 intermediate,
//              fxaa.frag reads it and writes the swapchain.
//   FXAA off:  tonemap.frag writes the swapchain directly.
//
// Each pass reads one sampled image through its own descriptor set, so a future temporal
// pass (TAA) slots in between the scene and tone mapping as another "HDR in, HDR out" step
// with a history image, without touching the passes around it.
#pragma once

#include "renderer/gpu_resources.h"
#include "renderer/render_settings.h"

#include <filesystem>

namespace gfx {

class VulkanContext;

struct TonemapParams {
    float exposure = 1.0f;  // linear scale
    uint32_t tonemapper = 0;
    uint32_t mode = 0;      // 0 = tone map, 1 = pass through, 2 = overdraw heat map
    // Night vision (perceptual, applied after the radiometry): 0 = off, else the luminance (cd/m^2) of
    // one renderer unit of radiance (5333) - the mesopic / scotopic response needs absolute luminance.
    float nightVisionCdPerUnit = 0.0f;
    bool opticsInput = false; // read the camera optics' image instead of the HDR target
};

class PostProcess {
public:
    // depthFormat: the scene depth format; the debug pass the previews are drawn in has it attached.
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkFormat swapchainFormat,
              VkFormat depthFormat);
    void shutdown();

    // Pipelines bake in the swapchain format.
    void recreatePipelines(VkFormat swapchainFormat);

    // Points the passes at their inputs. Call after the inputs were (re)created, with the
    // device idle.
    void setInputs(VkImageView hdr, VkImageView ldr, VkImageView shadowArray, VkSampler shadowSampler);
    // The image TonemapParams::opticsInput selects instead of the HDR target (camera_optics.h).
    void setOpticsInput(VkImageView optics);

    static constexpr VkFormat kLdrFormat = VK_FORMAT_R8G8B8A8_UNORM;

    // Each must be recorded inside a rendering pass on the matching target.
    void recordTonemap(VkCommandBuffer cmd, const TonemapParams& params, bool toLdr);
    void recordFxaa(VkCommandBuffer cmd, VkExtent2D extent);
    // Tiles in the bottom-right corner, one per cascade.
    void recordShadowPreview(VkCommandBuffer cmd, VkExtent2D extent, uint32_t cascadeCount);

private:
    void createPipelines(VkFormat swapchainFormat);
    void destroyPipelines();

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    VkFormat m_depthFormat = VK_FORMAT_UNDEFINED;

    VkSampler m_pointSampler = VK_NULL_HANDLE;
    VkSampler m_linearSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSet m_hdrSet = VK_NULL_HANDLE;
    VkDescriptorSet m_opticsSet = VK_NULL_HANDLE;
    VkDescriptorSet m_ldrSet = VK_NULL_HANDLE;
    VkDescriptorSet m_shadowSet = VK_NULL_HANDLE;

    VkPipelineLayout m_tonemapLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_fxaaLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_previewLayout = VK_NULL_HANDLE;
    VkPipeline m_tonemapToSwapchain = VK_NULL_HANDLE;
    VkPipeline m_tonemapToLdr = VK_NULL_HANDLE;
    VkPipeline m_fxaa = VK_NULL_HANDLE;
    VkPipeline m_shadowPreview = VK_NULL_HANDLE;
};

} // namespace gfx
