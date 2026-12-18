// Shader module loading and graphics pipeline creation (dynamic rendering, no render passes).
#pragma once

#include "renderer/vk_common.h"

#include <filesystem>
#include <string>
#include <vector>

namespace gfx {

class VulkanContext;

VkShaderModule loadShaderModule(VulkanContext& context, const std::filesystem::path& spirvPath);

struct GraphicsPipelineDesc {
    std::string name;
    VkShaderModule vertexShader = VK_NULL_HANDLE;
    VkShaderModule fragmentShader = VK_NULL_HANDLE; // optional for depth-only pipelines
    VkPipelineLayout layout = VK_NULL_HANDLE;

    std::vector<VkVertexInputBindingDescription> vertexBindings;
    std::vector<VkVertexInputAttributeDescription> vertexAttributes;

    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPolygonMode polygonMode = VK_POLYGON_MODE_FILL;
    VkCullModeFlags cullMode = VK_CULL_MODE_NONE;
    VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    // Cull mode and front face become dynamic state (set per draw) instead of the values above.
    bool dynamicCullAndFrontFace = false;

    bool depthTest = true;
    bool depthWrite = true;
    VkCompareOp depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
    bool alphaBlend = false; // standard "over" blending
    bool additiveBlend = false; // src + dst, used by the overdraw visualization
    // Depth bias is enabled and its values are set per draw with vkCmdSetDepthBias.
    bool dynamicDepthBias = false;
    // Clamp instead of clip at the near/far planes (shadow casters in front of the near plane).
    bool depthClamp = false;

    VkFormat colorFormat = VK_FORMAT_UNDEFINED; // UNDEFINED = no colour attachment
    VkFormat depthFormat = VK_FORMAT_UNDEFINED; // UNDEFINED = no depth attachment
    // Further colour attachments after the first (the raster G-buffer: render passes that write it
    // declare these formats for every pipeline drawn inside them). Never blended; written only when
    // 'writeExtraColor' is set, otherwise their write mask is 0 and the fragment shader need not
    // output them.
    std::vector<VkFormat> extraColorFormats;
    bool writeExtraColor = false;
};

// Viewport and scissor are always dynamic.
VkPipeline createGraphicsPipeline(VulkanContext& context, const GraphicsPipelineDesc& desc);

VkPipeline createComputePipeline(VulkanContext& context, VkShaderModule shader, VkPipelineLayout layout,
                                 const std::string& name);

} // namespace gfx
