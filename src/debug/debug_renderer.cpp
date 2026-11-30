#include "debug/debug_renderer.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_draw.h"
#include "debug/debug_font.h"
#include "debug/debug_markers.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace dbg {

void DebugRenderer::init(gfx::VulkanContext& context, const std::filesystem::path& shaderDirectory,
                         VkFormat colorFormat, VkFormat depthFormat, const DebugFont& font, uint32_t frameSlots) {
    SPZ_ASSERT(!m_context);
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    m_slots.resize(frameSlots);
    VkDevice device = context.device;

    // Font atlas (single channel) and its sampler.
    m_fontImage = gfx::createTextureFromPixels(context, font.atlas().data(), font.atlasWidth(), font.atlasHeight(),
                                               VK_FORMAT_R8_UNORM, 1, false, "Debug Font Atlas");
    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW =
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_fontSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_fontSampler, "Debug Font Sampler");

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_fontSetLayout));

    const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_descriptorPool, "Debug Descriptor Pool");

    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = m_descriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &m_fontSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, &m_fontSet));

    const VkDescriptorImageInfo imageInfo{m_fontSampler, m_fontImage.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet = m_fontSet;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    write.pImageInfo = &imageInfo;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    // Pipeline layouts: lines take a view-projection matrix, 2D geometry a pixel-to-NDC scale.
    {
        const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4)};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &m_lineLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_lineLayout, "Debug Line Layout");
    }
    {
        const VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::vec2)};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 1;
        info.pSetLayouts = &m_fontSetLayout;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &m_triangleLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_triangleLayout, "Debug 2D Layout");
    }

    createPipelines(colorFormat, depthFormat);
}

void DebugRenderer::createPipelines(VkFormat colorFormat, VkFormat depthFormat) {
    gfx::VulkanContext& context = *m_context;
    VkShaderModule lineVert = VK_NULL_HANDLE, lineFrag = VK_NULL_HANDLE, triVert = VK_NULL_HANDLE,
                   triFrag = VK_NULL_HANDLE;
    const auto destroyModules = [&] {
        for (VkShaderModule shader : {lineVert, lineFrag, triVert, triFrag})
            if (shader) vkDestroyShaderModule(context.device, shader, nullptr);
    };
    try {
        lineVert = gfx::loadShaderModule(context, m_shaderDirectory / "debug_line.vert.spv");
        lineFrag = gfx::loadShaderModule(context, m_shaderDirectory / "debug_line.frag.spv");
        triVert = gfx::loadShaderModule(context, m_shaderDirectory / "debug_2d.vert.spv");
        triFrag = gfx::loadShaderModule(context, m_shaderDirectory / "debug_2d.frag.spv");

        gfx::GraphicsPipelineDesc line;
        line.vertexShader = lineVert;
        line.fragmentShader = lineFrag;
        line.layout = m_lineLayout;
        line.vertexBindings = {{0, sizeof(LineVertex), VK_VERTEX_INPUT_RATE_VERTEX}};
        line.vertexAttributes = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(LineVertex, position)},
            {1, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(LineVertex, color)},
        };
        line.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        line.alphaBlend = true;
        line.colorFormat = colorFormat;
        line.depthFormat = depthFormat;

        line.name = "Debug Line Pipeline (depth tested)";
        line.depthTest = true;
        line.depthWrite = false;
        m_lineTestedPipeline = gfx::createGraphicsPipeline(context, line);

        line.name = "Debug Line Pipeline (always on top)";
        line.depthTest = false;
        m_lineOverlayPipeline = gfx::createGraphicsPipeline(context, line);

        gfx::GraphicsPipelineDesc tri;
        tri.name = "Debug 2D Pipeline";
        tri.vertexShader = triVert;
        tri.fragmentShader = triFrag;
        tri.layout = m_triangleLayout;
        tri.vertexBindings = {{0, sizeof(Vertex2D), VK_VERTEX_INPUT_RATE_VERTEX}};
        tri.vertexAttributes = {
            {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex2D, position)},
            {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex2D, uv)},
            {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(Vertex2D, color)},
        };
        tri.depthTest = false;
        tri.alphaBlend = true;
        tri.colorFormat = colorFormat;
        tri.depthFormat = depthFormat;
        m_trianglePipeline = gfx::createGraphicsPipeline(context, tri);
    } catch (...) {
        destroyModules();
        throw;
    }
    destroyModules();
}

void DebugRenderer::destroyPipelines() {
    if (!m_context) return;
    for (VkPipeline* pipeline : {&m_lineTestedPipeline, &m_lineOverlayPipeline, &m_trianglePipeline}) {
        if (*pipeline) vkDestroyPipeline(m_context->device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
}

void DebugRenderer::recreatePipelines(VkFormat colorFormat, VkFormat depthFormat) {
    destroyPipelines();
    createPipelines(colorFormat, depthFormat);
}

void DebugRenderer::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyPipelines();
    if (m_lineLayout) vkDestroyPipelineLayout(device, m_lineLayout, nullptr);
    if (m_triangleLayout) vkDestroyPipelineLayout(device, m_triangleLayout, nullptr);
    if (m_descriptorPool) vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
    if (m_fontSetLayout) vkDestroyDescriptorSetLayout(device, m_fontSetLayout, nullptr);
    if (m_fontSampler) vkDestroySampler(device, m_fontSampler, nullptr);
    gfx::destroyImage(*m_context, m_fontImage);
    for (SlotData& slot : m_slots) {
        gfx::destroyBuffer(*m_context, slot.lineBuffer);
        gfx::destroyBuffer(*m_context, slot.triangleBuffer);
    }
    m_slots.clear();
    m_lineLayout = m_triangleLayout = VK_NULL_HANDLE;
    m_descriptorPool = VK_NULL_HANDLE;
    m_fontSetLayout = VK_NULL_HANDLE;
    m_fontSampler = VK_NULL_HANDLE;
    m_fontSet = VK_NULL_HANDLE;
    m_context = nullptr;
}

void DebugRenderer::ensureCapacity(gfx::Buffer& buffer, VkDeviceSize bytes, const char* name) {
    if (buffer.size >= bytes) return;
    // Safe to destroy right away: the slot's previous frame has completed.
    gfx::destroyBuffer(*m_context, buffer);
    const VkDeviceSize capacity = std::max<VkDeviceSize>(bytes + bytes / 2, 64 * 1024);
    buffer = gfx::createBuffer(*m_context, capacity, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, gfx::BufferMemory::CpuToGpu, name);
}

bool DebugRenderer::upload(uint32_t slotIndex, const DebugDraw& draw) {
    SPZ_ASSERT(m_context && slotIndex < m_slots.size());
    SlotData& slot = m_slots[slotIndex];
    const std::vector<LineVertex>& tested = draw.lines(DepthMode::Tested);
    const std::vector<LineVertex>& overlay = draw.lines(DepthMode::AlwaysOnTop);
    const std::vector<Vertex2D>& triangles = draw.triangles2D();

    slot.testedLineVertices = static_cast<uint32_t>(tested.size());
    slot.overlayLineVertices = static_cast<uint32_t>(overlay.size());
    slot.triangleVertices = static_cast<uint32_t>(triangles.size());

    const VkDeviceSize lineBytes = (tested.size() + overlay.size()) * sizeof(LineVertex);
    if (lineBytes > 0) {
        ensureCapacity(slot.lineBuffer, lineBytes, "Debug Line Vertices");
        auto* dst = static_cast<uint8_t*>(slot.lineBuffer.mapped);
        if (!tested.empty()) std::memcpy(dst, tested.data(), tested.size() * sizeof(LineVertex));
        if (!overlay.empty())
            std::memcpy(dst + tested.size() * sizeof(LineVertex), overlay.data(), overlay.size() * sizeof(LineVertex));
        vmaFlushAllocation(m_context->allocator, slot.lineBuffer.allocation, 0, lineBytes);
    }
    const VkDeviceSize triangleBytes = triangles.size() * sizeof(Vertex2D);
    if (triangleBytes > 0) {
        ensureCapacity(slot.triangleBuffer, triangleBytes, "Debug 2D Vertices");
        std::memcpy(slot.triangleBuffer.mapped, triangles.data(), static_cast<size_t>(triangleBytes));
        vmaFlushAllocation(m_context->allocator, slot.triangleBuffer.allocation, 0, triangleBytes);
    }
    return lineBytes > 0 || triangleBytes > 0;
}

void DebugRenderer::draw(VkCommandBuffer cmd, uint32_t slotIndex, const glm::mat4& viewProjection,
                         VkExtent2D extent) {
    SPZ_ASSERT(m_context && slotIndex < m_slots.size());
    const SlotData& slot = m_slots[slotIndex];
    const VkDeviceSize offset = 0;

    if (slot.testedLineVertices + slot.overlayLineVertices > 0) {
        vkCmdBindVertexBuffers(cmd, 0, 1, &slot.lineBuffer.handle, &offset);
        vkCmdPushConstants(cmd, m_lineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::mat4), &viewProjection);
        if (slot.testedLineVertices > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_lineTestedPipeline);
            vkCmdDraw(cmd, slot.testedLineVertices, 1, 0, 0);
        }
        if (slot.overlayLineVertices > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_lineOverlayPipeline);
            vkCmdDraw(cmd, slot.overlayLineVertices, 1, slot.testedLineVertices, 0);
        }
    }

    if (slot.triangleVertices > 0) {
        const glm::vec2 pixelToNdc(2.0f / static_cast<float>(extent.width), 2.0f / static_cast<float>(extent.height));
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_trianglePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_triangleLayout, 0, 1, &m_fontSet, 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &slot.triangleBuffer.handle, &offset);
        vkCmdPushConstants(cmd, m_triangleLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(glm::vec2), &pixelToNdc);
        vkCmdDraw(cmd, slot.triangleVertices, 1, 0, 0);
    }
}

} // namespace dbg
