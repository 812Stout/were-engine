#include "renderer/post_process.h"

#include "core/assert.h"
#include "debug/debug_markers.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>

namespace gfx {

namespace {

struct TonemapPush {
    float exposure;
    uint32_t tonemapper;
    uint32_t mode;
    uint32_t encodeForFxaa;
    float nightVisionCdPerUnit;
};

struct FxaaPush {
    float rcpFrame[2];
    float subpixel;
    float edgeThreshold;
    float edgeThresholdMin;
};

struct PreviewPush {
    float rect[4];
    uint32_t layer;
    float depthPower;
};

VkPipelineLayout makeLayout(VkDevice device, VkDescriptorSetLayout setLayout, uint32_t pushSize,
                            VkShaderStageFlags pushStages, const char* name) {
    const VkPushConstantRange range{pushStages, 0, pushSize};
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.setLayoutCount = 1;
    info.pSetLayouts = &setLayout;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &layout));
    dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, layout, name);
    return layout;
}

} // namespace

void PostProcess::init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkFormat swapchainFormat,
                       VkFormat depthFormat) {
    SPZ_ASSERT(!m_context);
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    m_depthFormat = depthFormat;
    VkDevice device = context.device;

    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_pointSampler));
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
    VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_linearSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_pointSampler, "Post Point Sampler");
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_linearSampler, "Post Linear Sampler");

    const VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                                               VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));

    const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 4;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_pool, "Post Descriptor Pool");

    const VkDescriptorSetLayout layouts[4] = {m_setLayout, m_setLayout, m_setLayout, m_setLayout};
    VkDescriptorSet sets[4]{};
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 4;
    allocInfo.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &allocInfo, sets));
    m_hdrSet = sets[0];
    m_ldrSet = sets[1];
    m_shadowSet = sets[2];
    m_opticsSet = sets[3];

    m_tonemapLayout = makeLayout(device, m_setLayout, sizeof(TonemapPush), VK_SHADER_STAGE_FRAGMENT_BIT, "Tonemap Layout");
    m_fxaaLayout = makeLayout(device, m_setLayout, sizeof(FxaaPush), VK_SHADER_STAGE_FRAGMENT_BIT, "FXAA Layout");
    m_previewLayout = makeLayout(device, m_setLayout, sizeof(PreviewPush),
                                 VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, "Shadow Preview Layout");
    createPipelines(swapchainFormat);
}

void PostProcess::createPipelines(VkFormat swapchainFormat) {
    VulkanContext& context = *m_context;
    VkShaderModule fullscreen = VK_NULL_HANDLE, tonemap = VK_NULL_HANDLE, fxaa = VK_NULL_HANDLE,
                   previewVert = VK_NULL_HANDLE, previewFrag = VK_NULL_HANDLE;
    const auto cleanup = [&] {
        for (VkShaderModule shader : {fullscreen, tonemap, fxaa, previewVert, previewFrag})
            if (shader) vkDestroyShaderModule(context.device, shader, nullptr);
    };
    try {
        fullscreen = loadShaderModule(context, m_shaderDirectory / "fullscreen.vert.spv");
        tonemap = loadShaderModule(context, m_shaderDirectory / "tonemap.frag.spv");
        fxaa = loadShaderModule(context, m_shaderDirectory / "fxaa.frag.spv");
        previewVert = loadShaderModule(context, m_shaderDirectory / "shadow_preview.vert.spv");
        previewFrag = loadShaderModule(context, m_shaderDirectory / "shadow_preview.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexShader = fullscreen;
        desc.depthTest = false;
        desc.depthWrite = false;

        desc.name = "Tonemap Pipeline (to swapchain)";
        desc.fragmentShader = tonemap;
        desc.layout = m_tonemapLayout;
        desc.colorFormat = swapchainFormat;
        m_tonemapToSwapchain = createGraphicsPipeline(context, desc);

        desc.name = "Tonemap Pipeline (to FXAA input)";
        desc.colorFormat = kLdrFormat;
        m_tonemapToLdr = createGraphicsPipeline(context, desc);

        desc.name = "FXAA Pipeline";
        desc.fragmentShader = fxaa;
        desc.layout = m_fxaaLayout;
        desc.colorFormat = swapchainFormat;
        m_fxaa = createGraphicsPipeline(context, desc);

        // Drawn inside the debug pass, which also has the scene depth attached.
        desc.name = "Shadow Preview Pipeline";
        desc.vertexShader = previewVert;
        desc.fragmentShader = previewFrag;
        desc.layout = m_previewLayout;
        desc.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        desc.colorFormat = swapchainFormat;
        desc.depthFormat = m_depthFormat;
        m_shadowPreview = createGraphicsPipeline(context, desc);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

void PostProcess::destroyPipelines() {
    if (!m_context) return;
    for (VkPipeline* pipeline : {&m_tonemapToSwapchain, &m_tonemapToLdr, &m_fxaa, &m_shadowPreview}) {
        if (*pipeline) vkDestroyPipeline(m_context->device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
}

void PostProcess::recreatePipelines(VkFormat swapchainFormat) {
    destroyPipelines();
    createPipelines(swapchainFormat);
}

void PostProcess::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyPipelines();
    for (VkPipelineLayout* layout : {&m_tonemapLayout, &m_fxaaLayout, &m_previewLayout}) {
        if (*layout) vkDestroyPipelineLayout(device, *layout, nullptr);
        *layout = VK_NULL_HANDLE;
    }
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_setLayout) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    if (m_pointSampler) vkDestroySampler(device, m_pointSampler, nullptr);
    if (m_linearSampler) vkDestroySampler(device, m_linearSampler, nullptr);
    m_pool = VK_NULL_HANDLE;
    m_setLayout = VK_NULL_HANDLE;
    m_pointSampler = m_linearSampler = VK_NULL_HANDLE;
    m_context = nullptr;
}

void PostProcess::setInputs(VkImageView hdr, VkImageView ldr, VkImageView shadowArray, VkSampler shadowSampler) {
    const VkDescriptorImageInfo infos[3] = {
        {m_pointSampler, hdr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {m_linearSampler, ldr, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {shadowSampler, shadowArray, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    const VkDescriptorSet sets[3] = {m_hdrSet, m_ldrSet, m_shadowSet};
    VkWriteDescriptorSet writes[3]{};
    for (int i = 0; i < 3; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = sets[i];
        writes[i].dstBinding = 0;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[i].pImageInfo = &infos[i];
    }
    vkUpdateDescriptorSets(m_context->device, 3, writes, 0, nullptr);
}

void PostProcess::setOpticsInput(VkImageView optics) {
    const VkDescriptorImageInfo info{m_pointSampler, optics, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = m_opticsSet;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &info;
    vkUpdateDescriptorSets(m_context->device, 1, &write, 0, nullptr);
}

void PostProcess::recordTonemap(VkCommandBuffer cmd, const TonemapParams& params, bool toLdr) {
    const TonemapPush push{params.exposure, params.tonemapper, params.mode, toLdr ? 1u : 0u, params.nightVisionCdPerUnit};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, toLdr ? m_tonemapToLdr : m_tonemapToSwapchain);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_tonemapLayout, 0, 1, params.opticsInput ? &m_opticsSet : &m_hdrSet, 0, nullptr);
    vkCmdPushConstants(cmd, m_tonemapLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void PostProcess::recordFxaa(VkCommandBuffer cmd, VkExtent2D extent) {
    // Defaults of the FXAA 3.11 quality preset.
    const FxaaPush push{{1.0f / static_cast<float>(extent.width), 1.0f / static_cast<float>(extent.height)},
                        0.75f, 0.166f, 0.0833f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_fxaa);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_fxaaLayout, 0, 1, &m_ldrSet, 0, nullptr);
    vkCmdPushConstants(cmd, m_fxaaLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
}

void PostProcess::recordShadowPreview(VkCommandBuffer cmd, VkExtent2D extent, uint32_t cascadeCount) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_shadowPreview);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_previewLayout, 0, 1, &m_shadowSet, 0, nullptr);
    // Square tiles along the bottom edge, right-aligned, 10 px margins.
    const float tile = std::min(static_cast<float>(extent.height) * 0.22f, 256.0f);
    const float margin = 10.0f;
    for (uint32_t i = 0; i < cascadeCount; ++i) {
        const float x1 = static_cast<float>(extent.width) - margin - static_cast<float>(cascadeCount - 1 - i) * (tile + margin);
        const float x0 = x1 - tile;
        const float y1 = static_cast<float>(extent.height) - margin;
        const float y0 = y1 - tile;
        PreviewPush push{};
        push.rect[0] = x0 / extent.width * 2.0f - 1.0f;
        push.rect[1] = y0 / extent.height * 2.0f - 1.0f;
        push.rect[2] = x1 / extent.width * 2.0f - 1.0f;
        push.rect[3] = y1 / extent.height * 2.0f - 1.0f;
        push.layer = i;
        push.depthPower = 0.6f;
        vkCmdPushConstants(cmd, m_previewLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                           sizeof(push), &push);
        vkCmdDraw(cmd, 4, 1, 0, 0);
    }
}

} // namespace gfx
