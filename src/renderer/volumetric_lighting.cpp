#include "renderer/volumetric_lighting.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace gfx {

namespace {

constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkAccessFlags2 kReadWrite =
    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr uint32_t kBindings = 16;
// Cells of the enclosure grid per dust volume.
constexpr uint32_t kGridX = 48, kGridY = 24, kGridZ = 48;
constexpr uint32_t kGridSlicesPerFrame = 2;
const glm::vec4 kLabel{1.0f, 0.85f, 0.45f, 1.0f};

constexpr uint32_t kFlagAir = 1u, kFlagEnclosure = 2u, kFlagEnvironment = 4u, kFlagShadowMaps = 8u;

// Mirrors VolumetricData in shaders/volumetric_common.glsl (std140).
struct GpuDustVolume {
    glm::vec4 minFeather, maxSigma, albedo, gain;
};
struct VolumetricUniforms {
    glm::mat4 invViewProj, prevViewProj;
    glm::vec4 cameraPosition, prevCameraPosition, resolution, medium, range, temporal;
    glm::uvec4 counts, state;
    GpuDustVolume volumes[kMaxDustVolumes];
};
struct Push {
    uint32_t a = 0, b = 0;
};

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dst, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = src;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dst;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}
void computeToCompute(VkCommandBuffer cmd) { memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute, kReadWrite); }

VkDescriptorType bindingType(uint32_t b) {
    switch (b) {
    case 0: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case 2: case 5: case 6: case 7: case 8: case 13: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    default: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
}

Image createGrid(VulkanContext& context) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_3D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM; // a storage format every device has
    info.extent = {kGridX, kGridY, kGridZ * kMaxDustVolumes};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    Image image;
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateImage(context.allocator, &info, &allocInfo, &image.handle, &image.allocation, &result));
    image.format = info.format;
    image.extent = {kGridX, kGridY};
    image.sizeBytes = result.size;
    vmaSetAllocationName(context.allocator, image.allocation, "Dust Enclosure Grid");
    dbg::setObjectName(VK_OBJECT_TYPE_IMAGE, image.handle, "Dust Enclosure Grid");
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.handle;
    view.viewType = VK_IMAGE_VIEW_TYPE_3D;
    view.format = info.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(context.device, &view, nullptr, &image.view) != VK_SUCCESS) {
        destroyImage(context, image);
        throw std::runtime_error("cannot create the dust enclosure grid's view");
    }
    return image;
}

} // namespace

const char* volumetricQualityName(VolumetricQuality quality) {
    switch (quality) {
    case VolumetricQuality::Low: return "low";
    case VolumetricQuality::Medium: return "medium";
    case VolumetricQuality::High: return "high";
    case VolumetricQuality::Ultra: return "ultra";
    case VolumetricQuality::Custom: return "custom";
    default: return "?";
    }
}

VolumetricSettings resolveVolumetricQuality(const VolumetricSettings& settings) {
    VolumetricSettings s = settings;
    const auto set = [&s](uint32_t divisor, uint32_t dust, uint32_t air, uint32_t lamps, uint32_t sky, uint32_t passes) {
        s.resolutionDivisor = divisor;
        s.dustSamples = dust;
        s.airSamples = air;
        s.lampSamples = lamps;
        s.skySamples = sky;
        s.filterPasses = passes;
    };
    switch (settings.quality) {
    case VolumetricQuality::Low: set(4, 8, 4, 1, 0, 2); break;
    case VolumetricQuality::Medium: set(3, 12, 6, 1, 1, 2); break;
    case VolumetricQuality::High: set(2, 14, 8, 1, 1, 2); break;
    case VolumetricQuality::Ultra: set(2, 32, 16, 2, 2, 1); break;
    default: break;
    }
    s.resolutionDivisor = std::clamp(s.resolutionDivisor, 1u, 4u);
    s.dustSamples = std::min(s.dustSamples, 128u);
    s.airSamples = std::min(s.airSamples, 64u);
    s.lampSamples = std::min(s.lampSamples, 8u);
    s.skySamples = std::min(s.skySamples, 8u);
    s.filterPasses = std::min(s.filterPasses, 4u);
    return s;
}

VkPipeline VolumetricLighting::computePipeline(const char* file, const char* name) {
    VkShaderModule module = loadShaderModule(*m_context, m_shaderDirectory / file);
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        pipeline = createComputePipeline(*m_context, module, m_layout, name);
    } catch (...) {
        vkDestroyShaderModule(m_context->device, module, nullptr);
        throw;
    }
    vkDestroyShaderModule(m_context->device, module, nullptr);
    return pipeline;
}

void VolumetricLighting::init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
                              VkDescriptorSetLayout sceneSetLayout, VkDescriptorSetLayout geometrySetLayout, VkDescriptorSetLayout weatherSetLayout) {
    SPZ_ASSERT(!m_context);
    if (context.properties.limits.maxBoundDescriptorSets < 5)
        throw std::runtime_error(std::format("the device binds only {} descriptor sets (5 needed)", context.properties.limits.maxBoundDescriptorSets));
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;
    try {
        VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_NEAREST;
        samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_pointSampler));
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
        VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_linearSampler));

        std::array<VkDescriptorSetLayoutBinding, kBindings> bindings{};
        for (uint32_t b = 0; b < kBindings; ++b) bindings[b] = {b, bindingType(b), 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_emptySetLayout)); // set 2 without ray tracing
        layoutInfo.bindingCount = kBindings;
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));

        uint32_t images = 0, textures = 0;
        for (uint32_t b = 1; b < kBindings; ++b) (bindingType(b) == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? images : textures) += 2;
        const VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, textures},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, images}};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 2;
        poolInfo.poolSizeCount = 3;
        poolInfo.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
        const VkDescriptorSetLayout setLayouts[2] = {m_setLayout, m_setLayout};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = m_pool;
        allocate.descriptorSetCount = 2;
        allocate.pSetLayouts = setLayouts;
        VK_CHECK(vkAllocateDescriptorSets(device, &allocate, m_sets.data()));

        const bool rays = context.rayTracingEnabled && geometrySetLayout;
        const VkDescriptorSetLayout layouts[5] = {frameSetLayout, sceneSetLayout, rays ? geometrySetLayout : m_emptySetLayout, m_setLayout, weatherSetLayout};
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineInfo.setLayoutCount = 5;
        pipelineInfo.pSetLayouts = layouts;
        pipelineInfo.pushConstantRangeCount = 1;
        pipelineInfo.pPushConstantRanges = &push;
        VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &m_layout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_layout, "Volumetric Lighting Layout");

        m_guideRaster = computePipeline("volumetric_guide.comp.spv", "Volumetric Guide (depth)");
        m_guideWeather = computePipeline("volumetric_guide_wx.comp.spv", "Volumetric Guide (path tracer)");
        m_trace[0] = computePipeline("volumetric_trace.comp.spv", "Volumetric Trace (shadow maps)");
        m_trace[2] = computePipeline("volumetric_trace_wx.comp.spv", "Volumetric Trace (shadow maps, weather)");
        if (rays) {
            m_guideRays = computePipeline("volumetric_guide_rt.comp.spv", "Volumetric Guide (rays)");
            m_enclosurePipeline = computePipeline("volumetric_enclosure.comp.spv", "Dust Enclosure");
            m_trace[1] = computePipeline("volumetric_trace_rt.comp.spv", "Volumetric Trace");
            m_trace[3] = computePipeline("volumetric_trace_rt_wx.comp.spv", "Volumetric Trace (weather)");
        }
        m_temporalPipeline = computePipeline("volumetric_temporal.comp.spv", "Volumetric Temporal");
        m_filterPipeline = computePipeline("volumetric_filter.comp.spv", "Volumetric Filter");
        m_compositePipeline = computePipeline("volumetric_composite.comp.spv", "Volumetric Composite");

        for (size_t i = 0; i < m_uniforms.size(); ++i)
            m_uniforms[i] = createBuffer(context, sizeof(VolumetricUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, BufferMemory::CpuToGpu,
                                         std::format("Volumetric Uniforms {}", i));
        m_available = true;
    } catch (...) {
        shutdown();
        throw;
    }
}

void VolumetricLighting::destroySized() {
    for (Image* image : {&m_guide, &m_rawScatter, &m_rawInfo, &m_history[0], &m_history[1], &m_historyInfo[0], &m_historyInfo[1], &m_filter[0],
                         &m_filter[1], &m_enclosure}) {
        destroyImage(*m_context, *image);
        *image = {};
    }
    m_divisor = 0;
    m_historyValid = false;
    m_enclosureFilled = false;
}

void VolumetricLighting::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroySized();
    for (Buffer& buffer : m_uniforms) destroyBuffer(*m_context, buffer);
    for (VkPipeline pipeline : {m_guideRaster, m_guideWeather, m_guideRays, m_enclosurePipeline, m_trace[0], m_trace[1], m_trace[2], m_trace[3],
                                m_temporalPipeline, m_filterPipeline, m_compositePipeline})
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    if (m_layout) vkDestroyPipelineLayout(device, m_layout, nullptr);
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    for (VkDescriptorSetLayout layout : {m_setLayout, m_emptySetLayout})
        if (layout) vkDestroyDescriptorSetLayout(device, layout, nullptr);
    for (VkSampler sampler : {m_pointSampler, m_linearSampler})
        if (sampler) vkDestroySampler(device, sampler, nullptr);
    *this = {};
}

void VolumetricLighting::resize(VkExtent2D extent, const Image& hdr, const Image& depth) {
    if (!m_available) return;
    destroySized();
    m_extent = extent;
    m_hdrImage = hdr.handle;
    m_hdrView = hdr.view;
    m_depthImage = depth.handle;
    m_depthView = depth.view;
}

void VolumetricLighting::configure(const VolumetricSettings& settings) {
    if (!m_available || m_extent.width == 0) return;
    const uint32_t divisor = settings.enabled ? resolveVolumetricQuality(settings).resolutionDivisor : 0u;
    if (divisor == m_divisor) return;
    VK_CHECK(vkDeviceWaitIdle(m_context->device));
    destroySized();
    if (divisor == 0) return;
    VulkanContext& context = *m_context;
    m_low = {std::max((m_extent.width + divisor - 1) / divisor, 1u), std::max((m_extent.height + divisor - 1) / divisor, 1u)};
    try {
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const auto low = [&](const char* name) { return createImage2D(context, m_low.width, m_low.height, kFormat, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name); };
        m_guide = createImage2D(context, m_extent.width, m_extent.height, VK_FORMAT_R32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Volumetric Guide");
        m_rawScatter = low("Volumetric Scatter");
        m_rawInfo = low("Volumetric Info");
        for (uint32_t i = 0; i < 2; ++i) {
            m_history[i] = low(i ? "Volumetric History 1" : "Volumetric History 0");
            m_historyInfo[i] = low(i ? "Volumetric History Info 1" : "Volumetric History Info 0");
            m_filter[i] = low(i ? "Volumetric Filter 1" : "Volumetric Filter 0");
        }
        m_enclosure = createGrid(context);
    } catch (const std::exception& e) {
        LOG_ERROR("volumetric", "Volumetric lighting off: {}", e.what());
        destroySized();
        m_available = false;
        return;
    }
    m_divisor = divisor;
    m_imagesFresh = m_enclosureFresh = true;
    LOG_INFO("volumetric", "Volumetric lighting: {} x {} (1/{} of {} x {}), {:.1f} MiB", m_low.width, m_low.height, divisor, m_extent.width, m_extent.height,
             static_cast<double>(memoryBytes()) / (1024.0 * 1024.0));
}

bool VolumetricLighting::active(const VolumetricSettings& settings, bool rayTraced, bool shadowMaps) const {
    return m_available && m_divisor != 0 && settings.enabled && ((rayTraced && m_trace[1]) || shadowMaps);
}

uint64_t VolumetricLighting::memoryBytes() const {
    uint64_t bytes = m_guide.sizeBytes + m_rawScatter.sizeBytes + m_rawInfo.sizeBytes + m_enclosure.sizeBytes;
    for (uint32_t i = 0; i < 2; ++i) bytes += m_history[i].sizeBytes + m_historyInfo[i].sizeBytes + m_filter[i].sizeBytes;
    return bytes;
}

void VolumetricLighting::writeDescriptors(uint32_t slot) {
    const uint32_t now = m_parity, before = m_parity ^ 1u;
    const VkImageView views[kBindings] = {VK_NULL_HANDLE,          m_guide.view,           m_depthView,           m_rawScatter.view,
                                          m_rawInfo.view,          m_rawScatter.view,      m_rawInfo.view,        m_history[before].view,
                                          m_historyInfo[before].view, m_history[now].view, m_historyInfo[now].view, m_filter[0].view,
                                          m_filter[1].view,        m_enclosure.view,       m_enclosure.view,      m_hdrView};
    const VkDescriptorBufferInfo buffer{m_uniforms[slot].handle, 0, VK_WHOLE_SIZE};
    std::array<VkDescriptorImageInfo, kBindings> images{};
    std::array<VkWriteDescriptorSet, kBindings> writes{};
    for (uint32_t b = 0; b < kBindings; ++b) {
        images[b] = {b == 13 ? m_linearSampler : m_pointSampler, views[b],
                     b == 2 ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
        writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[b].dstSet = m_sets[slot];
        writes[b].dstBinding = b;
        writes[b].descriptorCount = 1;
        writes[b].descriptorType = bindingType(b);
        if (b == 0) writes[b].pBufferInfo = &buffer;
        else writes[b].pImageInfo = &images[b];
    }
    vkUpdateDescriptorSets(m_context->device, kBindings, writes.data(), 0, nullptr);
}

void VolumetricLighting::record(VkCommandBuffer cmd, uint32_t slot, const VolumetricSettings& requested, const VolumetricInputs& in,
                                prof::GpuProfiler& profiler) {
    const bool rays = in.rayTraced && m_trace[1];
    if (!active(requested, in.rayTraced, in.shadowMaps)) return;
    slot &= 1u;
    prof::GpuZone zone(profiler, cmd, "Volumetric Lighting", kLabel);
    const VolumetricSettings s = resolveVolumetricQuality(requested);
    const float scale = std::max(in.worldScale, 1e-4f);

    // --- uniforms -----------------------------------------------------------------------------------
    const float storage = std::exp2(in.exposureEv); // what is stored has display brightness: fits half floats at any light level
    const bool continuous = m_historyValid && s.temporal && m_lastFrame + 1 == in.frameNumber && m_lastVersion == in.sceneVersion &&
                            glm::length(in.cameraPosition - m_prevCamera) < 3.0f * scale;
    VolumetricUniforms u{};
    u.invViewProj = glm::inverse(in.viewProj);
    u.prevViewProj = continuous ? m_prevViewProj : in.viewProj;
    u.cameraPosition = glm::vec4(in.cameraPosition, scale);
    u.prevCameraPosition = glm::vec4(continuous ? m_prevCamera : in.cameraPosition, continuous ? storage / m_prevStorage : 1.0f);
    u.resolution = glm::vec4(m_extent.width, m_extent.height, m_low.width, m_low.height);
    u.medium = glm::vec4(std::max(s.haze, 0.0f) / scale, std::clamp(s.anisotropy, -0.95f, 0.95f), std::max(s.sunIntensity, 0.0f), std::max(s.lampIntensity, 0.0f));
    // The weather's air is only taken over where the composite was told to leave it out.
    const bool air = in.weather && in.airRangeMetres > 0.0f;
    u.range = glm::vec4((air ? in.airRangeMetres : std::max(s.range, 1.0f)) * scale, storage, in.preExposure, std::max(s.skyIntensity, 0.0f));
    // Shafts turn with the sun: keep no more history than it needs to move half a degree.
    float history = s.temporal ? static_cast<float>(std::clamp(s.historyFrames, 1u, 128u)) : 1.0f;
    const float turned = glm::degrees(glm::length(in.lightDirection - m_prevLight));
    if (continuous && turned > 1e-4f) history = std::min(history, std::max(0.5f / turned, 4.0f));
    u.temporal = glm::vec4(history, continuous ? 1.0f : 0.0f,
                           std::fmod(in.time, 3600.0f), std::clamp(s.densityVariation, 0.0f, 1.0f));
    u.counts = glm::uvec4(s.dustSamples, s.airSamples, s.lampSamples, s.skySamples);
    const float density = std::max(s.density, 0.0f);
    const float albedo = std::clamp(s.albedo, 0.0f, 1.0f);
    uint32_t volumes = 0;
    bool enclosed = false;
    std::array<glm::vec4, 8> boxes{};
    for (uint32_t i = 0; i < std::min(s.volumeCount, kMaxDustVolumes); ++i) {
        const DustVolume& v = s.volumes[i];
        const glm::vec3 size = v.max - v.min;
        if (density * v.density <= 0.0f || std::min({size.x, size.y, size.z}) <= 0.0f) continue;
        GpuDustVolume& g = u.volumes[volumes];
        g.minFeather = glm::vec4(v.min, std::max(v.feather, 0.0f) * scale);
        g.maxSigma = glm::vec4(v.max, density * v.density / scale);
        g.albedo = glm::vec4(glm::clamp(v.tint, glm::vec3(0.0f), glm::vec3(1.0f)) * albedo, v.enclosedOnly ? 1.0f : 0.0f);
        g.gain = glm::vec4(std::max(v.sunGain, 0.0f), std::max(v.lampGain, 0.0f), std::max(v.skyGain, 0.0f), 0.0f);
        boxes[2 * volumes] = glm::vec4(v.min, 1.0f);
        boxes[2 * volumes + 1] = glm::vec4(v.max, scale);
        enclosed = enclosed || v.enclosedOnly;
        ++volumes;
    }
    const bool grid = enclosed && rays && m_enclosurePipeline;
    u.state = glm::uvec4(static_cast<uint32_t>(in.frameNumber & 0xFFFFFFu), volumes, m_divisor,
                         (air ? kFlagAir : 0u) | (grid ? kFlagEnclosure : 0u) | (in.environment ? kFlagEnvironment : 0u) | (in.shadowMaps ? kFlagShadowMaps : 0u));
    std::memcpy(m_uniforms[slot].mapped, &u, sizeof(u));
    VK_CHECK(vmaFlushAllocation(m_context->allocator, m_uniforms[slot].allocation, 0, VK_WHOLE_SIZE));
    writeDescriptors(slot);

    // --- synchronization: the previous frame's passes and whatever wrote this frame's inputs -----------
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute, kReadWrite);
    const auto toGeneral = [&](const Image& image) {
        imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kCompute, 0, kCompute, kReadWrite);
    };
    if (m_imagesFresh) {
        for (const Image* image : {&m_guide, &m_rawScatter, &m_rawInfo, &m_history[0], &m_history[1], &m_historyInfo[0], &m_historyInfo[1], &m_filter[0],
                                   &m_filter[1]})
            toGeneral(*image);
        m_imagesFresh = false;
    }
    if (m_enclosureFresh) {
        toGeneral(m_enclosure);
        m_enclosureFresh = false;
    }

    const auto bind = [&](VkPipeline pipeline) { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline); };
    const auto push = [&](uint32_t a, uint32_t b) {
        const Push values{a, b};
        vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(values), &values);
    };
    const auto full = [&] { vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1); };
    const auto low = [&] { vkCmdDispatch(cmd, (m_low.width + 7) / 8, (m_low.height + 7) / 8, 1); };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &in.frameSet, 0, nullptr);
    if (rays) {
        const VkDescriptorSet scene[2] = {in.sceneSet, in.geometrySet};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 1, 2, scene, 0, nullptr);
    }
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 3, 1, &m_sets[slot], 0, nullptr);
    if (in.weather) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 4, 1, &in.weatherSet, 0, nullptr);

    // --- guide and enclosure ------------------------------------------------------------------------
    {
        prof::GpuZone z(profiler, cmd, "Volumetric Guide", kLabel);
        constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        if (in.rasterDepth)
            imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                         VK_IMAGE_ASPECT_DEPTH_BIT);
        bind(in.rasterDepth ? m_guideRaster : in.weather ? m_guideWeather : m_guideRays);
        full();
        if (in.rasterDepth)
            imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute, 0, depthStages,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    }
    if (grid) {
        prof::GpuZone z(profiler, cmd, "Dust Enclosure", kLabel);
        bind(m_enclosurePipeline);
        const uint32_t total = kGridZ * volumes;
        const bool all = !m_enclosureFilled || boxes != m_enclosedBoxes; // other boxes: at once, else a few slices per frame
        if (all) m_enclosureSlice = 0;
        push(m_enclosureSlice % total, 0);
        vkCmdDispatch(cmd, (kGridX + 7) / 8, (kGridY + 7) / 8, all ? total : kGridSlicesPerFrame);
        m_enclosureSlice = (m_enclosureSlice + kGridSlicesPerFrame) % total;
        m_enclosureFilled = true;
        m_enclosedBoxes = boxes;
    }
    computeToCompute(cmd);

    // --- scattering, accumulation, filter -------------------------------------------------------------
    {
        prof::GpuZone z(profiler, cmd, "Volumetric Trace", kLabel);
        bind(m_trace[(rays ? 1u : 0u) | (in.weather ? 2u : 0u)]);
        low();
    }
    computeToCompute(cmd);
    {
        prof::GpuZone z(profiler, cmd, "Volumetric Temporal", kLabel);
        bind(m_temporalPipeline);
        low();
    }
    computeToCompute(cmd);
    if (s.filterPasses > 0) {
        prof::GpuZone z(profiler, cmd, "Volumetric Filter", kLabel);
        bind(m_filterPipeline);
        for (uint32_t i = 0; i < s.filterPasses; ++i) {
            push(i, 0);
            low();
            computeToCompute(cmd);
        }
    }

    // --- onto the image ---------------------------------------------------------------------------------
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                 VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    {
        prof::GpuZone z(profiler, cmd, "Volumetric Composite", kLabel);
        bind(m_compositePipeline);
        push(s.filterPasses, s.debugView);
        full();
    }
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 kCompute | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    m_historyValid = true;
    m_parity ^= 1u;
    m_lastFrame = in.frameNumber;
    m_lastVersion = in.sceneVersion;
    m_prevViewProj = in.viewProj;
    m_prevCamera = in.cameraPosition;
    m_prevLight = in.lightDirection;
    m_prevStorage = storage;
}

} // namespace gfx
