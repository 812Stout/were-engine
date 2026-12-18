#include "renderer/screen_space_lighting.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/raster_gbuffer.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <format>

namespace gfx {

namespace {

// Mirrors SslData in shaders/ssl_common.glsl (std140).
struct SslUniforms {
    glm::mat4 view;
    glm::mat4 invView;
    glm::mat4 proj;
    glm::mat4 invProj;
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::mat4 prevViewProj;
    glm::vec4 cameraPosition;
    glm::vec4 screen;
    glm::vec4 halfScreen;
    glm::uvec4 frameInfo;
    glm::vec4 gi;
    glm::vec4 gi2;
    glm::vec4 ssrParams;
    glm::vec4 exposure;
};
static_assert(sizeof(SslUniforms) == 7 * 64 + 8 * 16);

constexpr uint32_t kFlagHistory = 1u, kFlagSsilvb = 2u, kFlagSsr = 4u, kFlagTemporal = 8u, kFlagDenoise = 16u;

// Descriptor bindings (shaders/ssl_common.glsl and the pass shaders).
enum Binding : uint32_t {
    kUniforms = 0,
    kDepth = 1, kNormal = 2, kMaterial = 3, kMotion = 4, kHiZ = 5, kPrevHiZ = 6,
    kPrevRadiance = 7, kRadianceOut = 8,
    kGiTraceOutA = 9, kGiTraceOutB = 10, kGiTraceA = 11, kGiTraceB = 12,
    kGiHistoryA = 13, kGiHistoryB = 14, kGiHistoryOutA = 15, kGiHistoryOutB = 16, kGiCurrentA = 17, kGiCurrentB = 18,
    kGiFilteredOutA = 19, kGiFilteredOutB = 20, kGiFilteredA = 21, kGiFilteredB = 22,
    kSsrTraceOut = 23, kSsrTrace = 24, kSsrHistory = 25, kSsrHistoryOut = 26, kSsrCurrent = 27,
    kHdr = 28,
    kBindingCount = 29
};
constexpr uint32_t kStorageBindings[] = {kRadianceOut, kGiTraceOutA, kGiTraceOutB, kGiHistoryOutA, kGiHistoryOutB,
                                         kGiFilteredOutA, kGiFilteredOutB, kSsrTraceOut, kSsrHistoryOut, kHdr};
constexpr uint32_t kStorageCount = sizeof(kStorageBindings) / sizeof(kStorageBindings[0]);

bool isStorage(uint32_t binding) {
    return std::find(std::begin(kStorageBindings), std::end(kStorageBindings), binding) != std::end(kStorageBindings);
}

constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kDepthStages =
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
const glm::vec4 kLabel{0.35f, 0.75f, 0.55f, 1.0f};

void computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = kCompute;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = kCompute;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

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

uint32_t groups(uint32_t size) { return (size + 7) / 8; }

} // namespace

void ScreenSpaceLighting::init(VulkanContext& context, const std::filesystem::path& shaderDirectory,
                               VkDescriptorSetLayout frameSetLayout, VkDescriptorSetLayout weatherSetLayout) {
    m_context = &context;
    VkDevice device = context.device;

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_nearest));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_nearest, "SSL Nearest Sampler");
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linear));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_linear, "SSL Linear Sampler");

    {
        std::array<VkDescriptorSetLayoutBinding, kBindingCount> bindings{};
        for (uint32_t b = 0; b < kBindingCount; ++b) {
            const VkDescriptorType type = b == kUniforms ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                          : isStorage(b) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                         : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[b] = {b, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = kBindingCount;
        info.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_setLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_setLayout, "SSL Set Layout");
        VkDescriptorSetLayoutCreateInfo empty{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        VK_CHECK(vkCreateDescriptorSetLayout(device, &empty, nullptr, &m_emptyLayout));
    }
    // Set 0: the frame set (frame uniforms, environment maps), set 1: unused (the scene set in the
    // mesh pipelines), set 2: SSL resources, set 3: weather (resolve variant).
    {
        const VkDescriptorSetLayout sets[4] = {frameSetLayout, m_emptyLayout, m_setLayout,
                                               weatherSetLayout ? weatherSetLayout : m_emptyLayout};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 4;
        info.pSetLayouts = sets;
        VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &m_layout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_layout, "SSL Pipeline Layout");
    }
    m_giTracePipeline = makeCompute(context, shaderDirectory / "ssilvb_trace.comp.spv", m_layout, "SSILVB Trace");
    m_giTemporalPipeline = makeCompute(context, shaderDirectory / "ssilvb_temporal.comp.spv", m_layout, "SSILVB Temporal");
    m_giDenoisePipeline = makeCompute(context, shaderDirectory / "ssilvb_denoise.comp.spv", m_layout, "SSILVB Denoise");
    m_ssrTracePipeline = makeCompute(context, shaderDirectory / "ssr_trace.comp.spv", m_layout, "SSR Trace");
    m_ssrTemporalPipeline = makeCompute(context, shaderDirectory / "ssr_temporal.comp.spv", m_layout, "SSR Temporal");
    m_resolvePipeline = makeCompute(context, shaderDirectory / "ssl_resolve.comp.spv", m_layout, "Indirect Resolve");
    if (weatherSetLayout)
        m_resolveWeatherPipeline =
            makeCompute(context, shaderDirectory / "ssl_resolve_wx.comp.spv", m_layout, "Indirect Resolve (weather)");
    m_uniforms = createBuffer(context, sizeof(SslUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              BufferMemory::GpuOnly, "SSL Uniforms");
}

void ScreenSpaceLighting::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyTargets();
    destroyBuffer(*m_context, m_uniforms);
    for (VkPipeline p : {m_giTracePipeline, m_giTemporalPipeline, m_giDenoisePipeline, m_ssrTracePipeline,
                         m_ssrTemporalPipeline, m_resolvePipeline, m_resolveWeatherPipeline})
        if (p) vkDestroyPipeline(device, p, nullptr);
    m_giTracePipeline = m_giTemporalPipeline = m_giDenoisePipeline = VK_NULL_HANDLE;
    m_ssrTracePipeline = m_ssrTemporalPipeline = m_resolvePipeline = m_resolveWeatherPipeline = VK_NULL_HANDLE;
    if (m_layout) vkDestroyPipelineLayout(device, m_layout, nullptr);
    for (VkDescriptorSetLayout l : {m_setLayout, m_emptyLayout})
        if (l) vkDestroyDescriptorSetLayout(device, l, nullptr);
    for (VkSampler s : {m_nearest, m_linear})
        if (s) vkDestroySampler(device, s, nullptr);
    m_layout = VK_NULL_HANDLE;
    m_setLayout = m_emptyLayout = VK_NULL_HANDLE;
    m_nearest = m_linear = VK_NULL_HANDLE;
    m_context = nullptr;
}

void ScreenSpaceLighting::destroyTargets() {
    if (!m_context) return;
    for (Image* image : {&m_radiance[0], &m_radiance[1], &m_giTraceA, &m_giTraceB, &m_giFilteredA, &m_giFilteredB,
                         &m_giHistoryA[0], &m_giHistoryA[1], &m_giHistoryB[0], &m_giHistoryB[1], &m_ssrTrace,
                         &m_ssrHistory[0], &m_ssrHistory[1]})
        destroyImage(*m_context, *image);
    if (m_pool) vkDestroyDescriptorPool(m_context->device, m_pool, nullptr);
    m_pool = VK_NULL_HANDLE;
    m_sets = {};
}

void ScreenSpaceLighting::resize(VkExtent2D extent, const Image& depth, const Image& hdr, const RasterGBuffer& gbuffer) {
    SPZ_ASSERT(m_context);
    destroyTargets();
    VulkanContext& context = *m_context;
    m_extent = {std::max(extent.width, 1u), std::max(extent.height, 1u)};
    m_halfExtent = {(m_extent.width + 1) / 2, (m_extent.height + 1) / 2};
    m_depthImage = depth.handle;
    m_hdrImage = hdr.handle;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkFormat f = VK_FORMAT_R16G16B16A16_SFLOAT;
    const auto full = [&](const std::string& name) {
        return createImage2D(context, m_extent.width, m_extent.height, f, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name);
    };
    const auto half = [&](const std::string& name) {
        return createImage2D(context, m_halfExtent.width, m_halfExtent.height, f, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name);
    };
    for (uint32_t i = 0; i < 2; ++i) {
        m_radiance[i] = full(std::format("SSL Radiance {}", i));
        m_giHistoryA[i] = half(std::format("SSILVB History A {}", i));
        m_giHistoryB[i] = half(std::format("SSILVB History B {}", i));
        m_ssrHistory[i] = full(std::format("SSR History {}", i));
    }
    m_giTraceA = half("SSILVB Trace A");
    m_giTraceB = half("SSILVB Trace B");
    m_giFilteredA = half("SSILVB Filtered A");
    m_giFilteredB = half("SSILVB Filtered B");
    m_ssrTrace = full("SSR Trace");
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        for (const Image* image : {&m_radiance[0], &m_radiance[1], &m_giTraceA, &m_giTraceB, &m_giFilteredA, &m_giFilteredB,
                                   &m_giHistoryA[0], &m_giHistoryA[1], &m_giHistoryB[0], &m_giHistoryB[1], &m_ssrTrace,
                                   &m_ssrHistory[0], &m_ssrHistory[1]}) {
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            const VkClearColorValue zero{};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = kCompute;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    });

    // Four sets: [own parity] swaps the histories, [G-buffer parity] which pyramid is current.
    constexpr uint32_t kSets = 4;
    const VkDescriptorPoolSize sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kSets},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSets * kStorageCount},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSets * (kBindingCount - 1 - kStorageCount)},
    };
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = kSets;
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = sizes;
    VK_CHECK(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &m_pool));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_pool, "SSL Descriptor Pool");
    const VkDescriptorSetLayout layouts[kSets] = {m_setLayout, m_setLayout, m_setLayout, m_setLayout};
    VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    alloc.descriptorPool = m_pool;
    alloc.descriptorSetCount = kSets;
    alloc.pSetLayouts = layouts;
    VkDescriptorSet sets[kSets];
    VK_CHECK(vkAllocateDescriptorSets(context.device, &alloc, sets));

    std::vector<VkDescriptorImageInfo> infos;
    infos.reserve(kSets * kBindingCount);
    std::vector<VkWriteDescriptorSet> writes;
    const VkDescriptorBufferInfo uniformInfo{m_uniforms.handle, 0, sizeof(SslUniforms)};
    for (uint32_t own = 0; own < 2; ++own) {
        for (uint32_t gp = 0; gp < 2; ++gp) {
            const VkDescriptorSet set = sets[own * 2 + gp];
            m_sets[own][gp] = set;
            const uint32_t prev = own ^ 1u;
            const auto image = [&](uint32_t binding, VkImageView view, VkImageLayout layout, bool linear = false) {
                const bool storage = isStorage(binding);
                infos.push_back({storage ? VK_NULL_HANDLE : (linear ? m_linear : m_nearest), view, layout});
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = set;
                w.dstBinding = binding;
                w.descriptorCount = 1;
                w.descriptorType = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                w.pImageInfo = &infos.back();
                writes.push_back(w);
            };
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = set;
            w.dstBinding = kUniforms;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            w.pBufferInfo = &uniformInfo;
            writes.push_back(w);
            const VkImageLayout G = VK_IMAGE_LAYOUT_GENERAL, RO = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            image(kDepth, depth.view, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
            image(kNormal, gbuffer.normal().view, RO);
            image(kMaterial, gbuffer.material().view, RO);
            image(kMotion, gbuffer.motion().view, RO);
            image(kHiZ, gbuffer.pyramid(gp).view, G);
            image(kPrevHiZ, gbuffer.pyramid(gp ^ 1u).view, G);
            image(kPrevRadiance, m_radiance[prev].view, G, true);
            image(kRadianceOut, m_radiance[own].view, G);
            image(kGiTraceOutA, m_giTraceA.view, G);
            image(kGiTraceOutB, m_giTraceB.view, G);
            image(kGiTraceA, m_giTraceA.view, G);
            image(kGiTraceB, m_giTraceB.view, G);
            image(kGiHistoryA, m_giHistoryA[prev].view, G, true);
            image(kGiHistoryB, m_giHistoryB[prev].view, G, true);
            image(kGiHistoryOutA, m_giHistoryA[own].view, G);
            image(kGiHistoryOutB, m_giHistoryB[own].view, G);
            image(kGiCurrentA, m_giHistoryA[own].view, G);
            image(kGiCurrentB, m_giHistoryB[own].view, G);
            image(kGiFilteredOutA, m_giFilteredA.view, G);
            image(kGiFilteredOutB, m_giFilteredB.view, G);
            image(kGiFilteredA, m_giFilteredA.view, G);
            image(kGiFilteredB, m_giFilteredB.view, G);
            image(kSsrTraceOut, m_ssrTrace.view, G);
            image(kSsrTrace, m_ssrTrace.view, G);
            image(kSsrHistory, m_ssrHistory[prev].view, G, true);
            image(kSsrHistoryOut, m_ssrHistory[own].view, G);
            image(kSsrCurrent, m_ssrHistory[own].view, G);
            image(kHdr, hdr.view, G);
        }
    }
    vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    m_parity = 0;
    m_validFrames = 0;
    LOG_INFO("ssl", "Screen-space lighting targets at {}x{} (SSILVB {}x{}): {:.1f} MiB", m_extent.width, m_extent.height,
             m_halfExtent.width, m_halfExtent.height, static_cast<double>(memoryBytes()) / 1048576.0);
}

void ScreenSpaceLighting::record(VkCommandBuffer cmd, const FrameParams& params, prof::GpuProfiler& profiler) {
    SPZ_ASSERT(params.settings && m_pool);
    const HybridSettings& s = *params.settings;

    // History: continuous frames of these passes with a continuous G-buffer, the same effects on.
    const bool continuous = params.gbufferHistory && m_lastFrame + 1 == params.frameNumber && s.ssilvb == m_lastSsilvb &&
                            s.ssr == m_lastSsr;
    if (!continuous) m_validFrames = 0;
    const bool history = m_validFrames > 0;

    SslUniforms u{};
    u.view = params.view;
    u.invView = glm::inverse(params.view);
    u.proj = params.projection;
    u.invProj = glm::inverse(params.projection);
    u.viewProj = params.projection * params.view;
    u.invViewProj = glm::inverse(u.viewProj);
    u.prevViewProj = params.prevViewProj;
    u.cameraPosition = glm::vec4(params.cameraPosition, 1.0f);
    u.screen = glm::vec4(float(m_extent.width), float(m_extent.height), 1.0f / float(m_extent.width), 1.0f / float(m_extent.height));
    u.halfScreen = glm::vec4(float(m_halfExtent.width), float(m_halfExtent.height), 1.0f / float(m_halfExtent.width),
                             1.0f / float(m_halfExtent.height));
    const uint32_t flags = (history ? kFlagHistory : 0u) | (s.ssilvb ? kFlagSsilvb : 0u) | (s.ssr ? kFlagSsr : 0u) |
                           (s.temporal ? kFlagTemporal : 0u) | (s.denoise ? kFlagDenoise : 0u);
    u.frameInfo = glm::uvec4(static_cast<uint32_t>(params.frameNumber), flags, static_cast<uint32_t>(params.debug),
                             mipLevelCount(m_extent.width, m_extent.height));
    u.gi = glm::vec4(std::max(s.ssilvbRadius, 0.05f), std::max(s.ssilvbThickness, 0.01f),
                     float(std::clamp(s.ssilvbSteps, 1u, 32u)), float(std::clamp(s.ssilvbSlices, 1u, 8u)));
    u.gi2 = glm::vec4(s.ssilvbIntensity, std::max(s.ssilvbMaxLuminance, 0.01f), 0.5f * float(m_extent.height), 0.0f);
    u.ssrParams = glm::vec4(std::clamp(s.ssrRoughnessCutoff, 0.0f, 1.0f), std::max(s.ssrThickness, 0.01f),
                            float(std::clamp(s.ssrMaxIterations, 8u, 256u)), 0.0f);
    const float ratio = history && m_lastPreExposure > 0.0f ? params.preExposure / m_lastPreExposure : 1.0f;
    u.exposure = glm::vec4(params.preExposure, m_lastPreExposure, ratio, 0.0f);

    // Last frame's passes read the uniforms: write-after-read, then the update.
    {
        VkMemoryBarrier2 before{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        before.srcStageMask = kCompute;
        before.srcAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        before.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        before.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &before;
        vkCmdPipelineBarrier2(cmd, &dep);
        vkCmdUpdateBuffer(cmd, m_uniforms.handle, 0, sizeof(u), &u);
        VkMemoryBarrier2 after{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        after.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        after.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        after.dstStageMask = kCompute;
        after.dstAccessMask = VK_ACCESS_2_UNIFORM_READ_BIT;
        dep.pMemoryBarriers = &after;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                 kDepthStages | kCompute, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | kCompute, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    // Last frame's reads of the images written below (write-after-read across frames).
    {
        VkMemoryBarrier2 war{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        war.srcStageMask = kCompute;
        war.srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        war.dstStageMask = kCompute;
        war.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &war;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    const VkDescriptorSet sslSet = m_sets[m_parity][params.gbufferParity & 1u];
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &params.frameSet, 0, nullptr);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 2, 1, &sslSet, 0, nullptr);
    const bool weather = params.weatherSet != VK_NULL_HANDLE && m_resolveWeatherPipeline != VK_NULL_HANDLE;
    if (weather) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 3, 1, &params.weatherSet, 0, nullptr);

    if (s.ssilvb) {
        {
            prof::GpuZone zone(profiler, cmd, "SSILVB Trace", kLabel);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_giTracePipeline);
            vkCmdDispatch(cmd, groups(m_halfExtent.width), groups(m_halfExtent.height), 1);
        }
        computeBarrier(cmd);
        {
            prof::GpuZone zone(profiler, cmd, "SSILVB Temporal", kLabel);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_giTemporalPipeline);
            vkCmdDispatch(cmd, groups(m_halfExtent.width), groups(m_halfExtent.height), 1);
        }
        computeBarrier(cmd);
        {
            prof::GpuZone zone(profiler, cmd, "SSILVB Denoise", kLabel);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_giDenoisePipeline);
            vkCmdDispatch(cmd, groups(m_halfExtent.width), groups(m_halfExtent.height), 1);
        }
    }
    if (s.ssr) {
        {
            prof::GpuZone zone(profiler, cmd, "SSR Trace", kLabel);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_ssrTracePipeline);
            vkCmdDispatch(cmd, groups(m_extent.width), groups(m_extent.height), 1);
        }
        computeBarrier(cmd);
        {
            prof::GpuZone zone(profiler, cmd, "SSR Temporal", kLabel);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_ssrTemporalPipeline);
            vkCmdDispatch(cmd, groups(m_extent.width), groups(m_extent.height), 1);
        }
    }
    computeBarrier(cmd);
    {
        prof::GpuZone zone(profiler, cmd, "Indirect Resolve", kLabel);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, weather ? m_resolveWeatherPipeline : m_resolvePipeline);
        vkCmdDispatch(cmd, groups(m_extent.width), groups(m_extent.height), 1);
    }
    // The transparent pass blends into the HDR target and depth-tests.
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, kDepthStages | kCompute,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);
    // Next frame reads this frame's outputs as history (sampled, after its own barriers).
    computeBarrier(cmd);

    m_parity ^= 1u;
    ++m_validFrames;
    m_lastFrame = params.frameNumber;
    m_lastPreExposure = params.preExposure;
    m_lastSsilvb = s.ssilvb;
    m_lastSsr = s.ssr;
}

uint64_t ScreenSpaceLighting::memoryBytes() const {
    uint64_t total = 0;
    for (const Image* image : {&m_radiance[0], &m_radiance[1], &m_giTraceA, &m_giTraceB, &m_giFilteredA, &m_giFilteredB,
                               &m_giHistoryA[0], &m_giHistoryA[1], &m_giHistoryB[0], &m_giHistoryB[1], &m_ssrTrace,
                               &m_ssrHistory[0], &m_ssrHistory[1]})
        total += image->sizeBytes;
    return total;
}

} // namespace gfx
