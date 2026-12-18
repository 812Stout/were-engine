#include "renderer/raster_gbuffer.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <format>

namespace gfx {

namespace {

// Mirrors the push constants of shaders/hiz_build.comp.
struct HiZPush {
    glm::ivec2 srcSize;
    glm::ivec2 dstSize;
    uint32_t fromDepth;
};

// Mirrors the push constants of shaders/gbuffer_debug.comp.
struct DebugPush {
    glm::mat4 invViewProj;
    glm::vec4 cameraPosition;
    glm::uvec4 params; // mode, Hi-Z level, width, height
};
static_assert(sizeof(DebugPush) <= 128);

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kDepthStages =
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
const glm::vec4 kLabel{0.85f, 0.55f, 0.25f, 1.0f};

VkPipeline makeCompute(VulkanContext& context, const std::filesystem::path& file, VkPipelineLayout layout, const char* name) {
    VkShaderModule module = loadShaderModule(context, file);
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        pipeline = createComputePipeline(context, module, layout, name);
    } catch (...) {
        vkDestroyShaderModule(context.device, module, nullptr);
        throw;
    }
    vkDestroyShaderModule(context.device, module, nullptr);
    return pipeline;
}

} // namespace

void RasterGBuffer::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    m_context = &context;
    VkDevice device = context.device;

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = VK_FILTER_NEAREST;
    sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_nearest));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_nearest, "G-buffer Nearest Sampler");

    // Hi-Z: 0 depth (sampled), 1 source mip (storage), 2 destination mip (storage).
    {
        const VkDescriptorSetLayoutBinding bindings[3] = {
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = 3;
        info.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_hizSetLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_hizSetLayout, "Hi-Z Set Layout");
    }
    // Debug: 0 normal, 1 material, 2 motion, 3 Hi-Z (this frame), 4 Hi-Z (previous), 5 depth (sampled), 6 HDR (storage).
    {
        VkDescriptorSetLayoutBinding bindings[7]{};
        for (uint32_t i = 0; i < 6; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = 7;
        info.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_debugSetLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_debugSetLayout, "G-buffer Debug Set Layout");
    }
    const auto layout = [&](VkDescriptorSetLayout set, uint32_t pushSize, const char* name) {
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 1;
        info.pSetLayouts = &set;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &push;
        VkPipelineLayout result = VK_NULL_HANDLE;
        VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &result));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, result, name);
        return result;
    };
    m_hizLayout = layout(m_hizSetLayout, sizeof(HiZPush), "Hi-Z Pipeline Layout");
    m_debugLayout = layout(m_debugSetLayout, sizeof(DebugPush), "G-buffer Debug Pipeline Layout");
    m_hizPipeline = makeCompute(context, shaderDirectory / "hiz_build.comp.spv", m_hizLayout, "Hi-Z Build");
    m_debugPipeline = makeCompute(context, shaderDirectory / "gbuffer_debug.comp.spv", m_debugLayout, "G-buffer Debug");
}

void RasterGBuffer::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyTargets();
    for (VkPipeline p : {m_hizPipeline, m_debugPipeline})
        if (p) vkDestroyPipeline(device, p, nullptr);
    for (VkPipelineLayout l : {m_hizLayout, m_debugLayout})
        if (l) vkDestroyPipelineLayout(device, l, nullptr);
    for (VkDescriptorSetLayout l : {m_hizSetLayout, m_debugSetLayout})
        if (l) vkDestroyDescriptorSetLayout(device, l, nullptr);
    if (m_nearest) vkDestroySampler(device, m_nearest, nullptr);
    m_hizPipeline = m_debugPipeline = VK_NULL_HANDLE;
    m_hizLayout = m_debugLayout = VK_NULL_HANDLE;
    m_hizSetLayout = m_debugSetLayout = VK_NULL_HANDLE;
    m_nearest = VK_NULL_HANDLE;
    m_context = nullptr;
}

void RasterGBuffer::destroyTargets() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    for (auto& views : m_hizMipViews) {
        for (VkImageView view : views) vkDestroyImageView(device, view, nullptr);
        views.clear();
    }
    for (Image* image : {&m_normal, &m_material, &m_motion, &m_hiz[0], &m_hiz[1]}) destroyImage(*m_context, *image);
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    m_pool = VK_NULL_HANDLE;
    m_hizSets[0].clear();
    m_hizSets[1].clear();
    m_debugSets = {};
}

void RasterGBuffer::resize(VkExtent2D extent, const Image& depth, const Image& hdr) {
    SPZ_ASSERT(m_context);
    destroyTargets();
    VulkanContext& context = *m_context;
    m_extent = extent;
    m_depthImage = depth.handle;
    m_hdrImage = hdr.handle;
    const uint32_t w = std::max(extent.width, 1u);
    const uint32_t h = std::max(extent.height, 1u);
    const VkImageUsageFlags attachment = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    m_normal = createImage2D(context, w, h, kNormalFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT, 1, "G-buffer Normal Roughness AO");
    m_material = createImage2D(context, w, h, kMaterialFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT, 1, "G-buffer Base Colour Metallic");
    m_motion = createImage2D(context, w, h, kMotionFormat, attachment, VK_IMAGE_ASPECT_COLOR_BIT, 1, "G-buffer Motion");
    const uint32_t mips = mipLevelCount(w, h);
    for (uint32_t p = 0; p < 2; ++p) {
        m_hiz[p] = createImage2D(context, w, h, kHiZFormat, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, mips, std::format("Hi-Z Pyramid {}", p));
        for (uint32_t m = 0; m < mips; ++m)
            m_hizMipViews[p].push_back(createImageView(context, m_hiz[p], VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, m, 1, 0,
                                                       1, std::format("Hi-Z Pyramid {} Mip {}", p, m)));
    }
    // The pyramids live in GENERAL (written as storage, read with texelFetch); the G-buffer
    // starts out sampleable so a debug pass reading it before the first scene pass is defined.
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        for (const Image* image : {&m_hiz[0], &m_hiz[1]})
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        for (const Image* image : {&m_normal, &m_material, &m_motion})
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_NONE, 0, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });

    // Descriptor pool for this size: Hi-Z sets per pyramid and mip, plus the two debug sets.
    const uint32_t hizSets = 2 * mips;
    const VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, hizSets + 2 * 6},
                                           {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, hizSets * 2 + 2}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = hizSets + 2;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &m_pool));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_pool, "G-buffer Descriptor Pool");
    for (uint32_t p = 0; p < 2; ++p) {
        m_hizSets[p].resize(mips);
        std::vector<VkDescriptorSetLayout> layouts(mips, m_hizSetLayout);
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = m_pool;
        alloc.descriptorSetCount = mips;
        alloc.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(context.device, &alloc, m_hizSets[p].data()));
    }
    {
        const VkDescriptorSetLayout layouts[2] = {m_debugSetLayout, m_debugSetLayout};
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = m_pool;
        alloc.descriptorSetCount = 2;
        alloc.pSetLayouts = layouts;
        VK_CHECK(vkAllocateDescriptorSets(context.device, &alloc, m_debugSets.data()));
    }
    writeDescriptors(depth, hdr);
    m_parity = 0;
    invalidateHistory("resolution changed");
    LOG_INFO("gbuffer", "G-buffer and Hi-Z allocated at {}x{} ({} Hi-Z levels): {:.1f} MiB", w, h, mips,
             static_cast<double>(memoryBytes()) / 1048576.0);
}

void RasterGBuffer::writeDescriptors(const Image& depth, const Image& hdr) {
    std::vector<VkDescriptorImageInfo> infos;
    std::vector<VkWriteDescriptorSet> writes;
    const uint32_t mips = m_hiz[0].mipLevels;
    infos.reserve(2 * mips * 3 + 2 * 7);
    const auto add = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type, VkImageView view, VkImageLayout layout) {
        infos.push_back({type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ? m_nearest : VK_NULL_HANDLE, view, layout});
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = type;
        write.pImageInfo = &infos.back();
        writes.push_back(write);
    };
    for (uint32_t p = 0; p < 2; ++p) {
        for (uint32_t m = 0; m < mips; ++m) {
            const VkDescriptorSet set = m_hizSets[p][m];
            add(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth.view, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
            add(set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, m_hizMipViews[p][m == 0 ? 0 : m - 1], VK_IMAGE_LAYOUT_GENERAL);
            add(set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, m_hizMipViews[p][m], VK_IMAGE_LAYOUT_GENERAL);
        }
        const VkDescriptorSet set = m_debugSets[p];
        add(set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_normal.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add(set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_material.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add(set, 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_motion.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        add(set, 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_hiz[p].view, VK_IMAGE_LAYOUT_GENERAL);
        add(set, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_hiz[p ^ 1u].view, VK_IMAGE_LAYOUT_GENERAL);
        add(set, 5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, depth.view, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
        add(set, 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, hdr.view, VK_IMAGE_LAYOUT_GENERAL);
    }
    vkUpdateDescriptorSets(m_context->device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

std::array<VkRenderingAttachmentInfo, RasterGBuffer::kAttachmentCount> RasterGBuffer::beginScenePass(VkCommandBuffer cmd) {
    std::array<VkRenderingAttachmentInfo, kAttachmentCount> attachments{};
    const Image* images[kAttachmentCount] = {&m_normal, &m_material, &m_motion};
    for (uint32_t i = 0; i < kAttachmentCount; ++i) {
        // Last frame's readers (debug pass, later stages) sampled it in compute: write-after-read;
        // a late scene pass (beginLateScenePass) stored it: write-after-write.
        imageBarrier(cmd, images[i]->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     kCompute | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo& a = attachments[i];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = images[i]->view;
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.clearValue.color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    }
    return attachments;
}

std::array<VkRenderingAttachmentInfo, RasterGBuffer::kAttachmentCount> RasterGBuffer::beginLateScenePass(VkCommandBuffer cmd) {
    std::array<VkRenderingAttachmentInfo, kAttachmentCount> attachments{};
    const Image* images[kAttachmentCount] = {&m_normal, &m_material, &m_motion};
    for (uint32_t i = 0; i < kAttachmentCount; ++i) {
        imageBarrier(cmd, images[i]->handle, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     kCompute, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        VkRenderingAttachmentInfo& a = attachments[i];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = images[i]->view;
        a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    return attachments;
}

void RasterGBuffer::recordPostScene(VkCommandBuffer cmd, const PostSceneParams& params, prof::GpuProfiler& profiler) {
    SPZ_ASSERT(allocated());
    for (const Image* image : {&m_normal, &m_material, &m_motion})
        imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, kDepthStages,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);

    m_parity ^= 1u;
    const Image& pyramid = m_hiz[m_parity];
    {
        prof::GpuZone zone(profiler, cmd, "Hi-Z Build", kLabel);
        // Two frames ago this pyramid was read (debug pass, history readers): write-after-read.
        imageBarrier(cmd, pyramid.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hizPipeline);
        glm::ivec2 src(static_cast<int>(pyramid.extent.width), static_cast<int>(pyramid.extent.height));
        for (uint32_t m = 0; m < pyramid.mipLevels; ++m) {
            const glm::ivec2 dst = m == 0 ? src : glm::max(src / 2, glm::ivec2(1));
            if (m > 0)
                imageBarrier(cmd, pyramid.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kCompute,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1);
            const HiZPush push{src, dst, m == 0 ? 1u : 0u};
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_hizLayout, 0, 1, &m_hizSets[m_parity][m], 0, nullptr);
            vkCmdPushConstants(cmd, m_hizLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
            vkCmdDispatch(cmd, (static_cast<uint32_t>(dst.x) + 7) / 8, (static_cast<uint32_t>(dst.y) + 7) / 8, 1);
            src = dst;
        }
        // Readers of the finished pyramid (debug pass now; later stages) sample it in compute.
        imageBarrier(cmd, pyramid.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }

    if (params.debug != DebugMode::None) {
        prof::GpuZone zone(profiler, cmd, "G-buffer Debug", kLabel);
        imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        DebugPush push{};
        push.invViewProj = params.invViewProj;
        push.cameraPosition = glm::vec4(params.cameraPosition, 1.0f);
        push.params = glm::uvec4(static_cast<uint32_t>(params.debug), std::min(params.hizLevel, pyramid.mipLevels - 1),
                                 m_extent.width, m_extent.height);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_debugPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_debugLayout, 0, 1, &m_debugSets[m_parity], 0, nullptr);
        vkCmdPushConstants(cmd, m_debugLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);
        imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // The weather composite and the debug pass depth-test or sample it from DEPTH_ATTACHMENT_OPTIMAL.
    imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kDepthStages | kCompute,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);
    ++m_validFrames;
}

void RasterGBuffer::invalidateHistory(const std::string& reason) {
    if (m_validFrames == 0 && reason == m_invalidationReason) return;
    m_validFrames = 0;
    ++m_invalidations;
    m_invalidationReason = reason;
    LOG_INFO("gbuffer", "History reset: {}", reason);
}

uint64_t RasterGBuffer::memoryBytes() const {
    return m_normal.sizeBytes + m_material.sizeBytes + m_motion.sizeBytes + m_hiz[0].sizeBytes + m_hiz[1].sizeBytes;
}

} // namespace gfx
