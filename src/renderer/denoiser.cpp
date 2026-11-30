#include "renderer/denoiser.h"

#include "core/assert.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cstring>
#include <format>

namespace gfx {

namespace {

// Mirrors 'DenoisePush' in shaders/denoise_common.glsl.
struct DenoisePush {
    glm::vec4 cameraPosition;
    glm::vec4 rayOrigin;
    glm::vec4 rayDx;
    glm::vec4 rayDy;
    uint32_t flags;
    uint32_t stepSize;
    uint32_t historyCap;
    uint32_t movingHistoryCap;
    float phiColor;
    float phiNormal;
    float phiDepth;
    float depthTolerance;
    float normalTolerance;
    float taaBlend;
    float splitX;
    uint32_t mode;
    uint32_t sourceIndex;
    uint32_t statsSlot;
    uint32_t pad[2];
};
static_assert(sizeof(DenoisePush) == 128);

constexpr uint32_t kFlagTemporal = 1u;
constexpr uint32_t kFlagSpatial = 2u;
constexpr uint32_t kFlagReset = 4u;
constexpr uint32_t kFlagWideKernel = 8u;
constexpr uint32_t kFlagTaa = 16u;
constexpr uint32_t kFlagCompare = 32u;
constexpr uint32_t kFlagToFilter = 64u;
constexpr uint32_t kFlagSpecular = 128u;

constexpr uint32_t kMaxIterations = 8;
constexpr uint32_t kBindingCount = 24;  // see shaders/denoise_common.glsl
constexpr uint32_t kFilterBinding = 10;
constexpr uint32_t kFilterImages = 4;
const char* const kAtrousNames[kMaxIterations] = {"Denoise A-Trous 1", "Denoise A-Trous 2", "Denoise A-Trous 3",
                                                  "Denoise A-Trous 4", "Denoise A-Trous 5", "Denoise A-Trous 6",
                                                  "Denoise A-Trous 7", "Denoise A-Trous 8"};
const glm::vec4 kLabelDenoise{0.55f, 0.85f, 0.95f, 1.0f};

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

// Execution + memory dependency between dependent compute passes (images stay in GENERAL).
void computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = kCompute;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = kCompute;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

} // namespace

void Denoiser::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    m_context = &context;
    VkDevice device = context.device;

    VkDescriptorSetLayoutBinding bindings[kBindingCount]{};
    for (uint32_t i = 0; i < kBindingCount; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, i == kFilterBinding ? kFilterImages : 1u, VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
    bindings[12] = {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = kBindingCount;
    layoutInfo.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_setLayout, "Denoiser Set Layout");

    const VkDescriptorPoolSize poolSizes[2] = {{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, (kBindingCount - 1 + kFilterImages - 1) * 2},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
    const VkDescriptorSetLayout layouts[2] = {m_setLayout, m_setLayout};
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = m_pool;
    setInfo.descriptorSetCount = 2;
    setInfo.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, m_sets.data()));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_sets[0], "Denoiser Set (even frames)");
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_sets[1], "Denoiser Set (odd frames)");

    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DenoisePush)};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &m_setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &push;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &m_pipelineLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, "Denoiser Pipeline Layout");

    const auto make = [&](const char* file, const char* name) {
        VkShaderModule module = loadShaderModule(context, shaderDirectory / file);
        VkPipeline pipeline = VK_NULL_HANDLE;
        try {
            pipeline = createComputePipeline(context, module, m_pipelineLayout, name);
        } catch (...) {
            vkDestroyShaderModule(device, module, nullptr);
            throw;
        }
        vkDestroyShaderModule(device, module, nullptr);
        return pipeline;
    };
    m_statsDevice = createBuffer(context, 4 * sizeof(uint32_t),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 BufferMemory::GpuOnly, "Denoiser Statistics Counters");
    m_statsBuffer = createBuffer(context, 3 * 4 * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu,
                                 "Denoiser Statistics Readback");
    std::memset(m_statsBuffer.mapped, 0, static_cast<size_t>(m_statsBuffer.size));
    m_temporal = make("denoise_temporal.comp.spv", "Denoise Temporal");
    m_variance = make("denoise_variance.comp.spv", "Denoise Variance");
    m_atrous = make("denoise_atrous.comp.spv", "Denoise A-Trous");
    m_composite = make("denoise_composite.comp.spv", "Denoise Composite");
    m_taa = make("denoise_taa.comp.spv", "Denoise TAA");
}

void Denoiser::releaseImages() {
    if (!m_context) return;
    for (Image* image : allImages()) destroyImage(*m_context, *image);
    m_extent = {};
    m_output = VK_NULL_HANDLE;
}

void Denoiser::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    releaseImages();
    destroyBuffer(*m_context, m_statsBuffer);
    destroyBuffer(*m_context, m_statsDevice);
    for (VkPipeline* pipeline : {&m_temporal, &m_variance, &m_atrous, &m_composite, &m_taa}) {
        if (*pipeline) vkDestroyPipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
    if (m_pipelineLayout) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_setLayout) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    m_pipelineLayout = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_setLayout = VK_NULL_HANDLE;
    m_sets = {};
    m_context = nullptr;
}

bool Denoiser::ensureImages(VkCommandBuffer cmd, VkExtent2D extent, const Image& noisy, const Image& output) {
    SPZ_ASSERT(m_context);
    if (allocated() && extent.width == m_extent.width && extent.height == m_extent.height && output.handle == m_output)
        return false;
    // Only reached on first use or after resize()/releaseImages(), when nothing in flight uses them.
    releaseImages();
    VulkanContext& context = *m_context;
    const uint32_t w = extent.width;
    const uint32_t h = extent.height;
    const VkImageUsageFlags storage = VK_IMAGE_USAGE_STORAGE_BIT;
    const auto make = [&](VkFormat format, VkImageUsageFlags usage, const char* name) {
        return createImage2D(context, w, h, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name);
    };
    m_albedo = make(VK_FORMAT_R8G8B8A8_UNORM, storage, "Denoiser Albedo");
    m_emission = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, "Denoiser Emission");
    m_motion = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, "Denoiser Motion Vectors");
    m_specularNoisy = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, "Denoiser Specular Samples");
    m_specularAlbedo = make(VK_FORMAT_R8G8B8A8_UNORM, storage, "Denoiser Specular Albedo Roughness");
    m_specularMotion = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, "Denoiser Specular Motion");
    for (uint32_t i = 0; i < 2; ++i) {
        m_normalDepth[i] = make(VK_FORMAT_R32G32_UINT, storage, i ? "Denoiser Normal Depth 1" : "Denoiser Normal Depth 0");
        m_history[i] = make(VK_FORMAT_R32G32B32A32_SFLOAT, storage, i ? "Denoiser History 1" : "Denoiser History 0");
        m_length[i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, i ? "Denoiser History Length 1" : "Denoiser History Length 0");
        m_filter[i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                           i ? "Denoiser Filter 1" : "Denoiser Filter 0");
        m_filter[2 + i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, i ? "Denoiser Specular Filter 1" : "Denoiser Specular Filter 0");
        m_specularHistory[i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage,
                                    i ? "Denoiser Specular History 1" : "Denoiser Specular History 0");
        m_specularAlbedoHistory[i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage,
                                          i ? "Denoiser Specular Albedo History 1" : "Denoiser Specular Albedo History 0");
        m_albedoHistory[i] = make(VK_FORMAT_R16G16B16A16_SFLOAT, storage, i ? "Denoiser Albedo History 1" : "Denoiser Albedo History 0");
        m_radianceHistory[i] = make(VK_FORMAT_R32G32B32A32_SFLOAT, storage,
                                    i ? "Denoiser Radiance History 1" : "Denoiser Radiance History 0");
    }
    m_extent = extent;
    m_output = output.handle;
    for (const Image* image : allImages())
        imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR | kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    writeDescriptors(noisy, output);
    return true;
}

void Denoiser::writeDescriptors(const Image& noisy, const Image& output) {
    for (uint32_t parity = 0; parity < 2; ++parity) {
        const uint32_t cur = parity;
        const uint32_t prev = 1u - parity;
        struct Entry {
            uint32_t binding;
            uint32_t element;
            VkImageView view;
        };
        const Entry entries[] = {
            {0, 0, noisy.view},
            {1, 0, m_albedo.view},
            {2, 0, m_emission.view},
            {3, 0, m_normalDepth[cur].view},
            {4, 0, m_normalDepth[prev].view},
            {5, 0, m_motion.view},
            {6, 0, m_history[cur].view},
            {7, 0, m_history[prev].view},
            {8, 0, m_length[cur].view},
            {9, 0, m_length[prev].view},
            {10, 0, m_filter[0].view},
            {10, 1, m_filter[1].view},
            {10, 2, m_filter[2].view},
            {10, 3, m_filter[3].view},
            {11, 0, output.view},
            {13, 0, m_albedoHistory[cur].view},
            {14, 0, m_albedoHistory[prev].view},
            {15, 0, m_radianceHistory[cur].view},
            {16, 0, m_radianceHistory[prev].view},
            {17, 0, m_specularNoisy.view},
            {18, 0, m_specularAlbedo.view},
            {19, 0, m_specularMotion.view},
            {20, 0, m_specularHistory[cur].view},
            {21, 0, m_specularHistory[prev].view},
            {22, 0, m_specularAlbedoHistory[cur].view},
            {23, 0, m_specularAlbedoHistory[prev].view},
        };
        constexpr size_t kEntries = sizeof(entries) / sizeof(entries[0]);
        VkDescriptorImageInfo infos[kEntries]{};
        VkWriteDescriptorSet writes[kEntries + 1]{};
        for (size_t i = 0; i < kEntries; ++i) {
            infos[i] = {VK_NULL_HANDLE, entries[i].view, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet& write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = m_sets[parity];
            write.dstBinding = entries[i].binding;
            write.dstArrayElement = entries[i].element;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            write.pImageInfo = &infos[i];
        }
        const VkDescriptorBufferInfo statsInfo{m_statsDevice.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet& stats = writes[kEntries];
        stats.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        stats.dstSet = m_sets[parity];
        stats.dstBinding = 12;
        stats.descriptorCount = 1;
        stats.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        stats.pBufferInfo = &statsInfo;
        vkUpdateDescriptorSets(m_context->device, static_cast<uint32_t>(kEntries + 1), writes, 0, nullptr);
    }
}

std::vector<Image*> Denoiser::allImages() {
    return {&m_albedo,          &m_emission,         &m_motion,         &m_normalDepth[0],   &m_normalDepth[1],
            &m_history[0],      &m_history[1],       &m_length[0],      &m_length[1],        &m_filter[0],
            &m_filter[1],       &m_filter[2],        &m_filter[3],      &m_albedoHistory[0], &m_albedoHistory[1],
            &m_radianceHistory[0], &m_radianceHistory[1], &m_specularNoisy, &m_specularAlbedo, &m_specularMotion,
            &m_specularHistory[0], &m_specularHistory[1], &m_specularAlbedoHistory[0], &m_specularAlbedoHistory[1]};
}

void Denoiser::record(VkCommandBuffer cmd, const FrameParams& params, prof::GpuProfiler& profiler) {
    SPZ_ASSERT(allocated());
    const DenoiserSettings& s = params.settings;
    const bool spatial = s.spatial;
    const bool finalMode = params.mode == Mode::Final;
    const bool taa = s.taa && finalMode;
    const uint32_t iterations = std::min(s.iterations, kMaxIterations);

    DenoisePush push{};
    push.cameraPosition = glm::vec4(params.cameraPosition, 1.0f);
    push.rayOrigin = glm::vec4(params.rayOrigin, 0.0f);
    push.rayDx = glm::vec4(params.rayDx, 0.0f);
    push.rayDy = glm::vec4(params.rayDy, 0.0f);
    push.flags = (s.temporal ? kFlagTemporal : 0u) | (spatial ? kFlagSpatial : 0u) | (params.reset ? kFlagReset : 0u) |
                 (s.wideKernel ? kFlagWideKernel : 0u) | (taa ? kFlagTaa : 0u) | (s.compare && finalMode ? kFlagCompare : 0u) |
                 (s.specularSignal ? kFlagSpecular : 0u);
    push.historyCap = std::max(s.historyCap, 1u);
    push.movingHistoryCap = std::max(std::min(s.movingHistoryCap, s.historyCap), 1u);
    push.phiColor = std::max(s.phiColor, 0.0f);
    push.phiNormal = std::max(s.phiNormal, 0.0f);
    push.phiDepth = std::max(s.phiDepth, 1e-3f);
    push.depthTolerance = std::max(s.depthTolerance, 0.0f);
    push.normalTolerance = std::clamp(s.normalTolerance, -1.0f, 2.0f); // above 1 rejects every texel
    push.taaBlend = std::clamp(s.taaBlend, 0.01f, 1.0f);
    push.splitX = std::clamp(s.compareSplit, 0.0f, 1.0f) * static_cast<float>(m_extent.width);
    push.mode = static_cast<uint32_t>(params.mode);

    // Statistics: this frame fills slot (n % 3); slot (n + 1) % 3 was written two frames ago,
    // whose command buffer has completed (the renderer waited on that frame slot's fence).
    {
        const uint32_t slot = m_statsFrame % 3;
        if (m_statsFrame >= 2) {
            VK_CHECK(vmaInvalidateAllocation(m_context->allocator, m_statsBuffer.allocation, 0, VK_WHOLE_SIZE));
            const uint32_t* counters = static_cast<const uint32_t*>(m_statsBuffer.mapped) + ((m_statsFrame + 1) % 3) * 4;
            m_stats.valid = counters[0] > 0;
            m_stats.surfacePixels = counters[0];
            m_stats.reusedPixels = counters[1];
            m_stats.meanHistory = counters[0] ? static_cast<double>(counters[2]) / counters[0] : 0.0;
            m_stats.pixels = m_extent.width * m_extent.height;
            m_stats.raysPerPixel = m_stats.pixels ? static_cast<double>(counters[3]) / 16.0 / m_stats.pixels : 0.0;
        }
        // The previous frame's temporal pass (atomics) and readback copy used the same counters;
        // nothing else orders this clear after them (the path tracer's frame-start barrier only
        // reaches the ray tracing stage). Write-after-write / write-after-read on one buffer.
        {
            VkMemoryBarrier2 before{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            before.srcStageMask = kCompute | VK_PIPELINE_STAGE_2_COPY_BIT;
            before.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            before.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
            before.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.memoryBarrierCount = 1;
            dependency.pMemoryBarriers = &before;
            vkCmdPipelineBarrier2(cmd, &dependency);
        }
        vkCmdFillBuffer(cmd, m_statsDevice.handle, 0, 16, 0);
        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = kCompute;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dependency);
        push.statsSlot = 0;
        m_statsSlot = slot;
        ++m_statsFrame;
    }

    const VkDescriptorSet set = m_sets[params.parity & 1u];
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
    const uint32_t groupsX = (m_extent.width + 7) / 8;
    const uint32_t groupsY = (m_extent.height + 7) / 8;
    const auto dispatch = [&](VkPipeline pipeline) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
    };

    {
        prof::GpuZone zone(profiler, cmd, "Denoise Temporal", kLabelDenoise);
        dispatch(m_temporal);
        // Counters -> this frame's readback slot.
        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = kCompute;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dependency);
        const VkBufferCopy copy{0, m_statsSlot * 16ull, 16};
        vkCmdCopyBuffer(cmd, m_statsDevice.handle, m_statsBuffer.handle, 1, &copy);
    }
    computeBarrier(cmd);

    uint32_t finalIndex = 0;
    if (spatial) {
        {
            prof::GpuZone zone(profiler, cmd, "Denoise Variance", kLabelDenoise);
            dispatch(m_variance);
        }
        computeBarrier(cmd);
        uint32_t source = 0;
        for (uint32_t i = 0; i < iterations; ++i) {
            prof::GpuZone zone(profiler, cmd, kAtrousNames[i], kLabelDenoise);
            push.stepSize = 1u << i;
            push.sourceIndex = source;
            dispatch(m_atrous);
            computeBarrier(cmd);
            source = 1u - source;
        }
        finalIndex = source;
    }

    // The previous frame's final image stays in the HDR target (tone mapping only read it):
    // keep its contents for TAA.
    imageBarrier(cmd, m_output, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    {
        prof::GpuZone zone(profiler, cmd, "Denoise Composite", kLabelDenoise);
        push.sourceIndex = finalIndex;
        push.flags |= taa ? kFlagToFilter : 0u;
        dispatch(m_composite);
    }
    if (taa) {
        prof::GpuZone zone(profiler, cmd, "TAA", kLabelDenoise);
        computeBarrier(cmd);
        push.sourceIndex = 1u - finalIndex;
        dispatch(m_taa);
        // Result (filterImages[finalIndex]) -> HDR target.
        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = kCompute;
        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dependency);
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.extent = {m_extent.width, m_extent.height, 1};
        vkCmdCopyImage(cmd, m_filter[finalIndex].handle, VK_IMAGE_LAYOUT_GENERAL, m_output, VK_IMAGE_LAYOUT_GENERAL, 1,
                       &region);
        imageBarrier(cmd, m_output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
        imageBarrier(cmd, m_output, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
}

uint64_t Denoiser::memoryBytes() const {
    uint64_t bytes = 0;
    for (const Image* image : const_cast<Denoiser*>(this)->allImages()) bytes += image->sizeBytes;
    return bytes;
}

} // namespace gfx
