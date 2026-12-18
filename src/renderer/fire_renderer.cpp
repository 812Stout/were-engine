#include "renderer/fire_renderer.h"

#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "fire/fire_blackbody.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace gfx {

namespace {

// Mirrors 'FireVolume' and 'FireData' in shaders/fire_common.glsl (std140).
struct FireVolumeUniform {
    glm::mat4 worldToBox;
    glm::mat4 boxToWorld;
    glm::mat4 worldToIndexA;
    glm::mat4 worldToIndexB;
    glm::vec4 extent;
    glm::vec4 aabbMin;
    glm::vec4 aabbMax;
    glm::vec4 temperature;
    glm::vec4 optics;
    glm::vec4 albedo;
    glm::vec4 look;
    glm::vec4 gridSize;
    glm::uvec4 source;
};
struct FireUniforms {
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::mat4 prevViewProj;
    glm::vec4 cameraPosition;
    glm::vec4 sunDirection;
    glm::vec4 sunColor;
    glm::vec4 sky;
    glm::vec4 ambientSky;
    glm::vec4 ambientGround;
    glm::vec4 resolution;
    glm::vec4 rect;
    glm::vec4 prevRect;
    glm::vec4 quality;
    glm::vec4 control;
    glm::uvec4 counts;
    FireVolumeUniform volumes[fire::kMaxFireVolumes];
};
static_assert(sizeof(FireVolumeUniform) == 4 * 64 + 9 * 16);
static_assert(sizeof(FireUniforms) == 3 * 64 + 12 * 16 + fire::kMaxFireVolumes * sizeof(FireVolumeUniform));

// Mirrors 'FireLights' in shaders/fire_common.glsl (std430). The head is read back by the CPU.
constexpr uint32_t kCells = 1024;
struct FireLightHead {
    float volumeCdf[fire::kMaxFireVolumes];
    glm::vec4 volumeCentre[fire::kMaxFireVolumes];
};
static_assert(sizeof(FireLightHead) == 160);
constexpr VkDeviceSize kLightBufferSize = sizeof(FireLightHead) + 2ull * fire::kMaxFireVolumes * kCells * sizeof(float) + 16;

constexpr uint32_t kFlagRasterDepth = 1u, kFlagHistory = 2u, kFlagLightScene = 4u, kFlagSmokeShadows = 8u, kFlagDistortion = 16u,
                   kFlagLightHistory = 32u, kFlagDenoise = 64u;

enum Binding : uint32_t {
    kUniforms = 0,
    kBlackbody = 1,
    kScalars = 2,
    kVelocity = 3,
    kMedium = 4,
    kLight = 6,
    kVdbPool = 8,
    kLights = 9,
    kTlas = 10,
    kWeatherSky = 11,
    kEnvironmentSky = 12,
    kDistance = 13,
    kDepth = 14,
    kRawColorOut = 15,
    kRawInfoOut = 16,
    kRawColor = 17,
    kRawInfo = 18,
    kHistoryColorOut = 19,
    kHistoryInfoOut = 20,
    kHistoryColor = 21,
    kHistoryInfo = 22,
    kFilteredColorOut = 23,
    kFilteredInfoOut = 24,
    kAccumulatedColor = 25,
    kAccumulatedInfo = 26,
    kFilteredColor = 27,
    kFilteredInfo = 28,
    kHdr = 29,
    kHdrCopy = 30,
    kBindingCount = 31,
};

bool bindingUsed(uint32_t b, bool rayTracing) { return b != 5 && b != 7 && (b != kTlas || rayTracing); }
bool perVolume(uint32_t b) { return b == kScalars || b == kVelocity || b == kMedium || b == kLight; }
VkDescriptorType bindingType(uint32_t b) {
    switch (b) {
    case kUniforms: return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    case kBlackbody:
    case kVdbPool:
    case kLights: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    case kTlas: return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    case kDistance:
    case kRawColorOut:
    case kRawInfoOut:
    case kHistoryColorOut:
    case kHistoryInfoOut:
    case kFilteredColorOut:
    case kFilteredInfoOut:
    case kHdr: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    default: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
}

constexpr VkDeviceSize kStagingSize = 48ull << 20; // streamed per frame at most
constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
const glm::vec4 kLabelFire{1.0f, 0.55f, 0.15f, 1.0f};

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                   VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}
void computeToCompute(VkCommandBuffer cmd) {
    memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}
uint32_t groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

float luminance(const glm::vec3& c) { return glm::dot(c, glm::vec3(0.2126f, 0.7152f, 0.0722f)); }

} // namespace

VkPipeline FireRenderer::loadPipeline(const char* file, const char* name) {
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

void FireRenderer::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;

    // --- descriptor set layouts: set 0 (set 5 of the path tracing pipeline), set 1 per volume ------
    VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT;
    if (context.rayTracingEnabled) stages |= VK_SHADER_STAGE_RAYGEN_BIT_KHR;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> flags;
    for (uint32_t b = 0; b < kBindingCount; ++b) {
        if (!bindingUsed(b, context.rayTracingEnabled)) continue;
        bindings.push_back({b, bindingType(b), perVolume(b) ? fire::kMaxFireVolumes : 1u, stages, nullptr});
        flags.push_back(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagInfo.bindingCount = static_cast<uint32_t>(flags.size());
    flagInfo.pBindingFlags = flags.data();
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagInfo;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_setLayout, "Fire Set Layout");

    const VkDescriptorSetLayoutBinding volumeBindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
    layoutInfo = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = volumeBindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_volumeSetLayout));

    uint32_t counts[6]{};
    const VkDescriptorType types[6] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                       VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, VK_DESCRIPTOR_TYPE_MAX_ENUM};
    for (const VkDescriptorSetLayoutBinding& b : bindings)
        for (uint32_t t = 0; t < 5; ++t)
            if (types[t] == b.descriptorType) counts[t] += 2 * b.descriptorCount;
    counts[2] += 2 * fire::kMaxFireVolumes;
    std::vector<VkDescriptorPoolSize> sizes;
    for (uint32_t t = 0; t < 5; ++t)
        if (counts[t]) sizes.push_back({types[t], counts[t]});
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 2 + fire::kMaxFireVolumes;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool));
    std::vector<VkDescriptorSetLayout> layouts = {m_setLayout, m_setLayout};
    layouts.resize(2 + fire::kMaxFireVolumes, m_volumeSetLayout);
    std::vector<VkDescriptorSet> sets(layouts.size());
    VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocate.descriptorPool = m_descriptorPool;
    allocate.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    allocate.pSetLayouts = layouts.data();
    VK_CHECK(vkAllocateDescriptorSets(device, &allocate, sets.data()));
    m_sets = {sets[0], sets[1]};
    m_freeVolumeSets.assign(sets.begin() + 2, sets.end());

    const VkDescriptorSetLayout pipelineSets[2] = {m_setLayout, m_volumeSetLayout};
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineInfo.setLayoutCount = 2;
    pipelineInfo.pSetLayouts = pipelineSets;
    pipelineInfo.pushConstantRangeCount = 1;
    pipelineInfo.pPushConstantRanges = &push;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &m_layout));
    dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_layout, "Fire Pipeline Layout");

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linearClamp));
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_cubeSampler));

    // --- buffers ------------------------------------------------------------------------------
    for (uint32_t i = 0; i < 2; ++i) {
        m_uniforms[i] = createBuffer(context, sizeof(FireUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, BufferMemory::CpuToGpu,
                                     std::format("Fire Uniforms {}", i));
        m_lightReadback[i] = createBuffer(context, sizeof(FireLightHead), VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu,
                                          std::format("Fire Light Readback {}", i));
    }
    const std::vector<glm::vec4> lut = fire::buildBlackbodyLut();
    m_blackbody = createBufferWithData(context, lut.data(), lut.size() * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                       "Fire Blackbody Table");
    m_lightBuffer = createBuffer(context, kLightBufferSize,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 BufferMemory::GpuOnly, "Fire Lights");
    context.immediateSubmit([&](VkCommandBuffer cmd) { vkCmdFillBuffer(cmd, m_lightBuffer.handle, 0, VK_WHOLE_SIZE, 0); });

    // --- pipelines: the engine runs without fire when one cannot be created -------------------------
    try {
        m_mediumPipeline = loadPipeline("fire_medium.comp.spv", "Fire Medium");
        m_cellsPipeline = loadPipeline("fire_cells.comp.spv", "Fire Light Cells");
        m_cdfPipeline = loadPipeline("fire_cdf.comp.spv", "Fire Light Distribution");
        m_lightPipeline = loadPipeline(context.rayTracingEnabled ? "fire_light_rt.comp.spv" : "fire_light.comp.spv", "Fire Light Grid");
        m_marchPipeline = loadPipeline("fire_march.comp.spv", "Fire March");
        m_temporalPipeline = loadPipeline("fire_temporal.comp.spv", "Fire Temporal");
        m_filterPipeline = loadPipeline("fire_filter.comp.spv", "Fire Filter");
        m_compositePipeline = loadPipeline("fire_composite.comp.spv", "Fire Composite");
        m_simulationPipelines.init(context, shaderDirectory);
        m_available = true;
        m_status = std::format("available; OpenVDB / NanoVDB files {}", fire::vdbSupported() ? "supported" : "not supported by this build");
        LOG_INFO("fire", "Volumetric fire {}", m_status);
    } catch (const std::exception& e) {
        m_status = std::format("unavailable: {}", e.what());
        LOG_ERROR("fire", "Volumetric fire {}", m_status);
    }
}

void FireRenderer::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    for (auto& volume : m_volumes) destroyVolume(*volume);
    m_volumes.clear();
    m_shown.clear();
    m_stream.want({});
    m_resident.clear();
    destroySized();
    for (Buffer* buffer : {&m_uniforms[0], &m_uniforms[1], &m_lightReadback[0], &m_lightReadback[1], &m_staging[0], &m_staging[1], &m_blackbody,
                           &m_lightBuffer, &m_pool})
        destroyBuffer(*m_context, *buffer);
    m_simulationPipelines.shutdown(*m_context);
    for (VkPipeline* pipeline : {&m_mediumPipeline, &m_cellsPipeline, &m_cdfPipeline, &m_lightPipeline, &m_marchPipeline, &m_temporalPipeline,
                                 &m_filterPipeline, &m_compositePipeline}) {
        if (*pipeline) vkDestroyPipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
    if (m_linearClamp) vkDestroySampler(device, m_linearClamp, nullptr);
    if (m_cubeSampler) vkDestroySampler(device, m_cubeSampler, nullptr);
    if (m_layout) vkDestroyPipelineLayout(device, m_layout, nullptr);
    if (m_descriptorPool) vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
    if (m_setLayout) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    if (m_volumeSetLayout) vkDestroyDescriptorSetLayout(device, m_volumeSetLayout, nullptr);
    m_linearClamp = m_cubeSampler = VK_NULL_HANDLE;
    m_layout = VK_NULL_HANDLE;
    m_descriptorPool = VK_NULL_HANDLE;
    m_setLayout = m_volumeSetLayout = VK_NULL_HANDLE;
    m_available = false;
    m_context = nullptr;
}

void FireRenderer::resize(VkExtent2D extent, const Image& hdr, const Image& depth) {
    destroySized();
    m_extent = extent;
    m_hdrImage = hdr.handle;
    m_hdrView = hdr.view;
    m_depthImage = depth.handle;
    m_depthView = depth.view;
    m_historyValid = false;
}

void FireRenderer::destroySized() {
    if (!m_context) return;
    for (Image* image : {&m_distance, &m_rawColor, &m_rawInfo, &m_historyColor[0], &m_historyColor[1], &m_historyInfo[0], &m_historyInfo[1],
                         &m_filteredColor, &m_filteredInfo, &m_hdrCopy})
        destroyImage(*m_context, *image);
    m_divisor = 0;
    m_sizedLayoutsReady = false;
}

// Screen-sized images: allocated when the first fire appears, so a scene without one pays nothing.
void FireRenderer::ensureSized(uint32_t divisor) {
    if (m_divisor == divisor) return;
    if (m_divisor != 0) VK_CHECK(vkDeviceWaitIdle(m_context->device));
    destroySized();
    const uint32_t w = groups(m_extent.width, divisor), h = groups(m_extent.height, divisor);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const auto make = [&](Image& image, uint32_t width, uint32_t height, VkFormat format, const char* name) {
        image = createImage2D(*m_context, width, height, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name);
    };
    constexpr VkFormat kColor = VK_FORMAT_R16G16B16A16_SFLOAT;
    make(m_distance, m_extent.width, m_extent.height, VK_FORMAT_R32_SFLOAT, "Fire Scene Distance");
    make(m_rawColor, w, h, kColor, "Fire Raw Colour");
    make(m_rawInfo, w, h, kColor, "Fire Raw Info");
    for (uint32_t i = 0; i < 2; ++i) {
        make(m_historyColor[i], w, h, kColor, "Fire History Colour");
        make(m_historyInfo[i], w, h, kColor, "Fire History Info");
    }
    make(m_filteredColor, w, h, kColor, "Fire Filtered Colour");
    make(m_filteredInfo, w, h, kColor, "Fire Filtered Info");
    make(m_hdrCopy, m_extent.width, m_extent.height, kColor, "Fire Background Copy");
    m_divisor = divisor;
    m_historyValid = false;
}

void FireRenderer::destroyVolume(Volume& volume) {
    volume.simulation.destroy(*m_context);
    destroyImage(*m_context, volume.medium);
    destroyImage(*m_context, volume.light);
    if (volume.set) m_freeVolumeSets.push_back(volume.set);
    volume.set = VK_NULL_HANDLE;
}

FireRenderer::Volume* FireRenderer::findVolume(uint32_t emitterId) {
    for (auto& volume : m_volumes)
        if (volume->emitterId == emitterId) return volume.get();
    return nullptr;
}

uint64_t FireRenderer::freeVideoMemory() const {
    const VkPhysicalDeviceMemoryProperties* properties = nullptr;
    vmaGetMemoryProperties(m_context->allocator, &properties);
    std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
    vmaGetHeapBudgets(m_context->allocator, budgets.data());
    uint64_t best = 0;
    for (uint32_t h = 0; h < properties->memoryHeapCount; ++h)
        if ((properties->memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && budgets[h].budget > budgets[h].usage)
            best = std::max<uint64_t>(best, budgets[h].budget - budgets[h].usage);
    return best;
}

// --- VDB streaming ------------------------------------------------------------------------------

bool FireRenderer::ensurePool(const fire::FireSettings& settings) {
    if (m_pool.handle) return true;
    // Never more than half of what is left: the rest of the engine allocates later too.
    uint64_t size = static_cast<uint64_t>(std::clamp(settings.streamBudgetMiB, 64u, 4000u)) << 20;
    size = std::min<uint64_t>(size, freeVideoMemory() / 2);
    size = std::min<uint64_t>(size, m_context->properties.limits.maxStorageBufferRange);
    size &= ~uint64_t(0xFFFF);
    if (size < (32ull << 20)) return false;
    m_pool = createBuffer(*m_context, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuOnly,
                          "Fire VDB Pool");
    for (uint32_t i = 0; i < 2; ++i)
        m_staging[i] = createBuffer(*m_context, kStagingSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu,
                                    std::format("Fire VDB Staging {}", i));
    LOG_INFO("fire", "VDB streaming pool: {} MiB", size >> 20);
    return true;
}

// First fit between the resident frames; evicts the least recently shown ones that no frame in
// flight can still be reading.
bool FireRenderer::allocate(VkDeviceSize size, VkDeviceSize& offset) {
    for (;;) {
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> used;
        for (const auto& [key, frame] : m_resident) used.emplace_back(frame.offset, frame.size);
        std::sort(used.begin(), used.end());
        VkDeviceSize at = 0;
        for (const auto& [begin, length] : used) {
            if (begin >= at + size) break;
            at = begin + length;
        }
        if (at + size <= m_pool.size) {
            offset = at;
            return true;
        }
        auto oldest = m_resident.end();
        for (auto it = m_resident.begin(); it != m_resident.end(); ++it)
            if (it->second.lastUsed + 2 < m_frame && (oldest == m_resident.end() || it->second.lastUsed < oldest->second.lastUsed)) oldest = it;
        if (oldest == m_resident.end()) return false;
        m_resident.erase(oldest);
    }
}

void FireRenderer::updateSequence(Volume& volume, const fire::FireEmitter& emitter, const fire::FireSettings& settings,
                                  std::vector<fire::VdbStream::Request>& wanted) {
    volume.visible = false;
    if (!fire::vdbSupported()) {
        volume.problem = "this build cannot read VDB files";
        return;
    }
    const uint64_t sequence = fire::vdbSequenceHash(emitter);
    if (sequence != volume.sequence) {
        volume.sequence = sequence;
        volume.files = fire::listVdbFrames(emitter.path);
        volume.playhead = 0.0;
        volume.haveShown = volume.haveBounds = false;
        volume.problem = volume.files.empty() ? "no .vdb or .nvdb files found" : "";
        if (volume.files.empty()) LOG_WARN("fire", "'{}': no .vdb or .nvdb files at {}", emitter.name, emitter.path.string());
        else LOG_INFO("fire", "'{}': VDB sequence of {} frame(s)", emitter.name, volume.files.size());
    }
    if (volume.files.empty()) return;
    if (!ensurePool(settings)) {
        volume.problem = "not enough video memory for the streaming pool";
        return;
    }
    const auto count = static_cast<uint32_t>(volume.files.size());
    if (!settings.paused) volume.playhead += settings.deltaTime * emitter.animationSpeed;
    const double length = count / static_cast<double>(std::max(emitter.framesPerSecond, 1.0f));
    if (emitter.loop && volume.playhead >= length) volume.playhead = std::fmod(volume.playhead, length);
    const double position = std::min(volume.playhead * emitter.framesPerSecond, static_cast<double>(emitter.loop ? count : count - 1));
    const auto at = static_cast<uint32_t>(position);
    const auto frameAt = [&](uint32_t i) { return emitter.loop ? i % count : std::min(i, count - 1); };
    const uint32_t a = frameAt(at), b = frameAt(at + 1);

    // Ask for this frame and the next ones; never more than half the pool could hold of them.
    const uint32_t ahead = std::min(settings.streamAhead + 2u, count);
    for (uint32_t i = 0; i < ahead; ++i) {
        const fire::VdbKey key{sequence, frameAt(at + i)};
        if (m_failed.contains(key)) continue;
        auto it = m_resident.find(key);
        if (it != m_resident.end()) {
            it->second.lastUsed = std::max(it->second.lastUsed, m_frame - 1); // keep what is coming up
            continue;
        }
        wanted.push_back({key, volume.files[key.second], emitter});
        fire::VdbStream::Result result;
        if (!m_stream.take(key, result)) continue;
        wanted.pop_back();
        if (!result.frame) {
            m_failed[key] = result.error;
            volume.problem = result.error;
            LOG_WARN("fire", "'{}': {} not loaded: {}", emitter.name, volume.files[key.second].filename().string(), result.error);
            continue;
        }
        ResidentFrame frame;
        frame.size = (result.frame->bytes() + 255) & ~VkDeviceSize(255);
        if (!allocate(frame.size, frame.offset)) {
            volume.problem = std::format("the streaming budget ({} MiB) is too small for this sequence", m_pool.size >> 20);
            continue;
        }
        frame.lastUsed = m_frame;
        frame.indexToLocal = result.frame->indexToLocal;
        frame.voxelSize = result.frame->voxelSize;
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 index((corner & 1 ? result.frame->indexMax.x + 1 : result.frame->indexMin.x - 1),
                                  (corner & 2 ? result.frame->indexMax.y + 1 : result.frame->indexMin.y - 1),
                                  (corner & 4 ? result.frame->indexMax.z + 1 : result.frame->indexMin.z - 1));
            const glm::vec3 p(frame.indexToLocal * glm::vec4(index, 1.0f));
            frame.localMin = corner ? glm::min(frame.localMin, p) : p;
            frame.localMax = corner ? glm::max(frame.localMax, p) : p;
        }
        frame.data = std::move(result.frame);
        m_resident[key] = std::move(frame);
        volume.problem.clear();
    }

    // Show the newest pair that is resident; hold the last one while loading falls behind.
    const auto ready = [&](uint32_t frame) {
        const auto it = m_resident.find({sequence, frame});
        return it != m_resident.end() && it->second.ready();
    };
    if (ready(a)) {
        volume.shownA = a;
        volume.shownB = ready(b) ? b : a;
        volume.blend = ready(b) && b != a ? static_cast<float>(position - std::floor(position)) : 0.0f;
        volume.haveShown = true;
    } else if (volume.haveShown && !(ready(volume.shownA) && ready(volume.shownB))) {
        volume.haveShown = false;
    }
    if (!volume.haveShown) return;

    ResidentFrame& frameA = m_resident[{sequence, volume.shownA}];
    ResidentFrame& frameB = m_resident[{sequence, volume.shownB}];
    frameA.lastUsed = frameB.lastUsed = m_frame;
    for (const ResidentFrame* frame : {&frameA, &frameB}) {
        volume.localMin = volume.haveBounds ? glm::min(volume.localMin, frame->localMin) : frame->localMin;
        volume.localMax = volume.haveBounds ? glm::max(volume.localMax, frame->localMax) : frame->localMax;
        volume.haveBounds = true;
    }
    volume.voxel = frameA.voxelSize;
    volume.visible = true;
}

void FireRenderer::recordUploads(VkCommandBuffer cmd, uint32_t slot) {
    if (!m_pool.handle) return;
    VkDeviceSize budget = kStagingSize, at = 0;
    bool copied = false;
    for (auto& [key, frame] : m_resident) {
        if (frame.ready() || !frame.data || budget == 0) continue;
        const VkDeviceSize bytes = frame.data->bytes();
        const VkDeviceSize remaining = bytes > frame.uploaded ? bytes - frame.uploaded : 0;
        const VkDeviceSize size = std::min(remaining, budget);
        if (size > 0) {
            std::memcpy(static_cast<uint8_t*>(m_staging[slot].mapped) + at,
                        reinterpret_cast<const uint8_t*>(frame.data->words.data()) + frame.uploaded, static_cast<size_t>(size));
            const VkBufferCopy region{at, frame.offset + frame.uploaded, size};
            vkCmdCopyBuffer(cmd, m_staging[slot].handle, m_pool.handle, 1, &region);
            copied = true;
        }
        at += size;
        budget -= size;
        frame.uploaded += size;
        if (frame.uploaded >= bytes) {
            frame.uploaded = frame.size;
            frame.data.reset();
        }
    }
    if (copied) {
        VK_CHECK(vmaFlushAllocation(m_context->allocator, m_staging[slot].allocation, 0, VK_WHOLE_SIZE));
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
}

uint64_t FireRenderer::vdbResidentBytes() const {
    uint64_t bytes = 0;
    for (const auto& [key, frame] : m_resident) bytes += frame.size;
    return bytes;
}

// --- volumes ------------------------------------------------------------------------------------

void FireRenderer::updateVolumes(VkCommandBuffer cmd, uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view,
                                 prof::GpuProfiler& profiler) {
    m_shown.clear();
    m_shownEmitters.clear();
    std::vector<const fire::FireEmitter*> wantedEmitters;
    if (settings.emitters)
        for (const fire::FireEmitter& e : *settings.emitters)
            if (e.enabled && wantedEmitters.size() < fire::kMaxFireVolumes) wantedEmitters.push_back(&e);

    // Resources whose emitter is gone or now needs different ones. Rare (edits), so waiting is fine.
    const auto emitterOf = [&](uint32_t id) -> const fire::FireEmitter* {
        for (const fire::FireEmitter* e : wantedEmitters)
            if (e->id == id) return e;
        return nullptr;
    };
    bool idle = false;
    const auto waitOnce = [&] {
        if (!idle) VK_CHECK(vkDeviceWaitIdle(m_context->device));
        idle = true;
    };
    for (size_t i = 0; i < m_volumes.size();) {
        if (!emitterOf(m_volumes[i]->emitterId)) {
            waitOnce();
            destroyVolume(*m_volumes[i]);
            m_volumes.erase(m_volumes.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }

    std::vector<fire::VdbStream::Request> requests;
    for (const fire::FireEmitter* emitter : wantedEmitters) {
        Volume* volume = findVolume(emitter->id);
        if (!volume) {
            if (m_freeVolumeSets.empty()) continue;
            m_volumes.push_back(std::make_unique<Volume>());
            volume = m_volumes.back().get();
            volume->emitterId = emitter->id;
            volume->set = m_freeVolumeSets.back();
            m_freeVolumeSets.pop_back();
        }
        volume->name = emitter->name;
        volume->unitsPerMetre = std::max(emitter->scale * view.worldScale, 1e-4f);
        const glm::mat4 placement = glm::rotate(glm::translate(glm::mat4(1.0f), emitter->position), glm::radians(emitter->yaw), glm::vec3(0, 1, 0)) *
                                    glm::scale(glm::mat4(1.0f), glm::vec3(volume->unitsPerMetre));
        glm::vec3 localMin, localMax;
        if (emitter->source == fire::FireSource::Simulation) {
            if (!volume->simulation.valid() || volume->simSize != emitter->size || volume->simResolution != settings.simResolution) {
                if (volume->simulation.valid()) waitOnce();
                volume->simulation.destroy(*m_context);
                volume->simSize = emitter->size;
                volume->simResolution = settings.simResolution;
                // The largest grid that fits, leaving room for the rest of the engine.
                uint32_t resolution = std::clamp(settings.simResolution, 32u, 512u);
                const uint64_t available = freeVideoMemory();
                const uint64_t limit = available > (600ull << 20) ? available - (600ull << 20) : 0;
                while (resolution > 32 && FireSimulation::bytesFor(FireSimulation::gridFor(emitter->size, resolution)) > limit) resolution -= 16;
                if (resolution != settings.simResolution)
                    LOG_WARN("fire", "'{}': simulation resolution reduced from {} to {} to fit video memory", emitter->name, settings.simResolution,
                             resolution);
                volume->problem.clear();
                try {
                    volume->simulation.create(*m_context, m_simulationPipelines, emitter->size, resolution, emitter->name);
                } catch (const std::exception& e) {
                    volume->problem = e.what();
                    LOG_ERROR("fire", "'{}': simulation not created: {}", emitter->name, e.what());
                }
            }
            volume->visible = volume->simulation.valid();
            if (!volume->visible) continue;
            if (volume->resetCounter != settings.resetCounter) {
                volume->simulation.restart();
                volume->resetCounter = settings.resetCounter;
            }
            const glm::vec3 box = volume->simulation.boxSize();
            localMin = glm::vec3(-0.5f * box.x, 0.0f, -0.5f * box.z);
            localMax = localMin + box;
            volume->voxel = volume->simulation.cellSize() * volume->unitsPerMetre;
            volume->simulation.record(cmd, slot, m_simulationPipelines, *emitter, settings, placement * glm::translate(glm::mat4(1.0f), localMin),
                                      view.tlas, view.sceneVersion, *m_context, profiler);
        } else {
            if (volume->simulation.valid()) {
                waitOnce();
                volume->simulation.destroy(*m_context);
            }
            updateSequence(*volume, *emitter, settings, requests);
            if (!volume->visible) continue;
            localMin = volume->localMin;
            localMax = volume->localMax;
            volume->voxel *= volume->unitsPerMetre;
        }
        const glm::vec3 size = glm::max(localMax - localMin, glm::vec3(1e-3f));
        volume->extent = size * volume->unitsPerMetre;
        volume->boxToWorld = placement * glm::translate(glm::mat4(1.0f), localMin) * glm::scale(glm::mat4(1.0f), size);
        m_shown.push_back(volume);
        m_shownEmitters.push_back(*emitter);
    }
    m_stream.want(std::move(requests));
    recordUploads(cmd, slot);
}

// The coarse optical copy and the light grid of a volume, at the size the settings ask for.
void FireRenderer::ensureGrid(VkCommandBuffer cmd, Volume& volume, const fire::FireSettings& settings) {
    const float longest = std::max({volume.extent.x, volume.extent.y, volume.extent.z});
    glm::uvec3 grid;
    for (int i = 0; i < 3; ++i) {
        const float cells = volume.extent[i] / longest * static_cast<float>(std::clamp(settings.lightGrid, 16u, 128u));
        // Coarse steps: a sequence whose bounds grow must not reallocate every frame.
        grid[i] = std::clamp(static_cast<uint32_t>(std::ceil(cells / 8.0f)) * 8u, 8u, 128u);
    }
    if (grid != volume.grid) {
        if (volume.medium.handle) VK_CHECK(vkDeviceWaitIdle(m_context->device));
        destroyImage(*m_context, volume.medium);
        destroyImage(*m_context, volume.light);
        volume.grid = grid;
        volume.medium = createVolumeImage(*m_context, grid, VK_FORMAT_R16G16B16A16_SFLOAT, std::format("Fire '{}' medium", volume.name));
        volume.light = createVolumeImage(*m_context, grid, VK_FORMAT_R16G16B16A16_SFLOAT, std::format("Fire '{}' light", volume.name));
        volume.layoutsReady = false;
        const VkDescriptorImageInfo images[2] = {{VK_NULL_HANDLE, volume.medium.view, VK_IMAGE_LAYOUT_GENERAL},
                                                 {VK_NULL_HANDLE, volume.light.view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
        for (uint32_t i = 0; i < 2; ++i) {
            writes[i].dstSet = volume.set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = &images[i];
        }
        vkUpdateDescriptorSets(m_context->device, 2, writes, 0, nullptr);
    }
    if (!volume.layoutsReady) {
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (Image* image : {&volume.medium, &volume.light}) {
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        volume.layoutsReady = true;
        volume.lightFrames = 0;
    }
}

void FireRenderer::fillUniforms(uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view) {
    FireUniforms u{};
    u.viewProj = view.viewProj;
    u.invViewProj = glm::inverse(view.viewProj);
    u.prevViewProj = m_historyValid ? m_prevViewProj : view.viewProj;
    u.cameraPosition = glm::vec4(view.cameraPosition, view.pixelAngle);
    const float sunLength = glm::length(view.sunDirection);
    u.sunDirection = glm::vec4(sunLength > 1e-6f ? view.sunDirection / sunLength : glm::vec3(0, 1, 0), view.sunAngularRadius);
    u.sunColor = glm::vec4(view.sunIrradiance, 0.0f);
    u.sky = glm::vec4(view.skyIntensity, view.weatherSky ? 2.0f : view.environmentSky ? 1.0f : 0.0f, 0.0f, view.preExposure);
    u.ambientSky = glm::vec4(view.ambientSky, 0.0f);
    u.ambientGround = glm::vec4(view.ambientGround, 0.0f);
    const uint32_t w = groups(m_extent.width, m_divisor), h = groups(m_extent.height, m_divisor);
    u.resolution = glm::vec4(m_extent.width, m_extent.height, w, h);

    // The rectangle of the image the volumes cover.
    glm::vec2 lo(1e9f), hi(-1e9f);
    for (const Volume* volume : m_shown)
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec4 clip = view.viewProj * volume->boxToWorld * glm::vec4(corner & 1, (corner >> 1) & 1, corner >> 2, 1.0f);
            if (clip.w < 1e-3f) { // reaches behind the camera
                lo = glm::vec2(-1.0f);
                hi = glm::vec2(1.0f);
                continue;
            }
            lo = glm::min(lo, glm::vec2(clip) / clip.w);
            hi = glm::max(hi, glm::vec2(clip) / clip.w);
        }
    m_prevRect = m_rect;
    const auto toPixels = [](float ndc, uint32_t size, int pad) {
        return static_cast<int>(std::clamp((std::clamp(ndc, -1.0f, 1.0f) * 0.5f + 0.5f) * static_cast<float>(size) + static_cast<float>(pad), 0.0f,
                                           static_cast<float>(size)));
    };
    m_rect = glm::ivec4(toPixels(lo.x, w, -2), toPixels(lo.y, h, -2), toPixels(hi.x, w, 3), toPixels(hi.y, h, 3));
    if (m_rect.z <= m_rect.x || m_rect.w <= m_rect.y || hi.x < -1.0f || hi.y < -1.0f || lo.x > 1.0f || lo.y > 1.0f) m_rect = glm::ivec4(0);
    u.rect = glm::vec4(m_rect);
    u.prevRect = glm::vec4(m_historyValid ? m_prevRect : glm::ivec4(0));

    u.quality = glm::vec4(static_cast<float>(std::clamp(settings.maxSteps, 16u, 1024u)), std::clamp(settings.stepVoxels, 0.1f, 4.0f),
                          static_cast<float>(std::clamp(settings.lightSteps, 4u, 64u)), static_cast<float>(std::clamp(settings.shadowRaySteps, 4u, 64u)));
    const bool history = m_historyValid && settings.temporal;
    u.control = glm::vec4(history ? std::clamp(settings.historyBlend, 0.0f, 0.98f) : 0.0f, 0.85f,
                          settings.paused ? 0.0f : std::clamp(settings.deltaTime, 0.0f, 1.0f / 30.0f), static_cast<float>(m_divisor));
    bool lightHistory = true;
    for (const Volume* volume : m_shown) lightHistory = lightHistory && volume->lightFrames > 0;
    u.counts = glm::uvec4(static_cast<uint32_t>(m_shown.size()),
                          (view.rasterDepth ? kFlagRasterDepth : 0u) | (history ? kFlagHistory : 0u) | (settings.lightScene ? kFlagLightScene : 0u) |
                              (settings.castSmokeShadows ? kFlagSmokeShadows : 0u) | (settings.distortion ? kFlagDistortion : 0u) |
                              (lightHistory ? kFlagLightHistory : 0u) | (settings.denoise ? kFlagDenoise : 0u),
                          static_cast<uint32_t>(m_frame), 0u);

    for (size_t i = 0; i < m_shown.size(); ++i) {
        const Volume& volume = *m_shown[i];
        const fire::FireEmitter& e = m_shownEmitters[i];
        FireVolumeUniform& v = u.volumes[i];
        v.boxToWorld = volume.boxToWorld;
        v.worldToBox = glm::inverse(volume.boxToWorld);
        v.extent = glm::vec4(volume.extent, volume.voxel);
        glm::vec3 aabbMin(1e30f), aabbMax(-1e30f);
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 p(volume.boxToWorld * glm::vec4(corner & 1, (corner >> 1) & 1, corner >> 2, 1.0f));
            aabbMin = glm::min(aabbMin, p);
            aabbMax = glm::max(aabbMax, p);
        }
        const glm::vec3 cell = volume.extent / glm::vec3(volume.grid);
        v.aabbMin = glm::vec4(aabbMin, std::min({cell.x, cell.y, cell.z}));
        v.aabbMax = glm::vec4(aabbMax, volume.unitsPerMetre);
        v.temperature = glm::vec4(e.temperatureScale, e.temperatureOffset, e.ambientTemperature, 1.0f / std::max(e.burnRate, 0.05f));
        // 1/m -> 1/world unit. The distortion acts on the refractivity itself.
        v.optics = glm::vec4(e.sootAbsorption / volume.unitsPerMetre, e.smokeExtinction / volume.unitsPerMetre, e.densityScale, e.intensity);
        v.albedo = glm::vec4(e.smokeAlbedo, e.anisotropy);
        v.look = glm::vec4(e.multipleScattering, e.distortion, volume.blend, 0.0f);
        v.gridSize = glm::vec4(volume.grid, 0.0f);
        if (e.source == fire::FireSource::VdbSequence) {
            const ResidentFrame& a = m_resident[{volume.sequence, volume.shownA}];
            const ResidentFrame& b = m_resident[{volume.sequence, volume.shownB}];
            const glm::mat4 placement =
                glm::rotate(glm::translate(glm::mat4(1.0f), e.position), glm::radians(e.yaw), glm::vec3(0, 1, 0)) *
                glm::scale(glm::mat4(1.0f), glm::vec3(volume.unitsPerMetre));
            v.worldToIndexA = glm::inverse(placement * a.indexToLocal);
            v.worldToIndexB = glm::inverse(placement * b.indexToLocal);
            v.source = glm::uvec4(1u, static_cast<uint32_t>(a.offset / 4), static_cast<uint32_t>(b.offset / 4), 0u);
        }
    }
    // Edits and movement change the image as much as the animation does.
    uint64_t hash = 1469598103934665603ull;
    const auto* bytes = reinterpret_cast<const uint8_t*>(u.volumes);
    for (size_t i = 0; i < sizeof(u.volumes); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    hash = (hash ^ u.counts.x) * 1099511628211ull;
    if (hash != m_volumesHash) ++m_stateVersion;
    m_volumesHash = hash;
    std::memcpy(m_uniforms[slot].mapped, &u, sizeof(u));
    VK_CHECK(vmaFlushAllocation(m_context->allocator, m_uniforms[slot].allocation, 0, VK_WHOLE_SIZE));
}

void FireRenderer::writeDescriptors(uint32_t slot, const FireViewInputs& view) {
    // This slot's previous frame has completed (its fence was waited for): all of it is rewritten.
    struct Entry {
        uint32_t binding, element;
        VkDescriptorImageInfo image;
        VkDescriptorBufferInfo buffer;
    };
    std::vector<Entry> entries;
    const auto image = [&](uint32_t binding, VkImageView imageView, VkSampler sampler = VK_NULL_HANDLE, uint32_t element = 0,
                           VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
        if (imageView) entries.push_back({binding, element, {sampler, imageView, layout}, {}});
    };
    const auto buffer = [&](uint32_t binding, const Buffer& b) {
        if (b.handle) entries.push_back({binding, 0, {}, {b.handle, 0, VK_WHOLE_SIZE}});
    };
    buffer(kUniforms, m_uniforms[slot]);
    buffer(kBlackbody, m_blackbody);
    buffer(kVdbPool, m_pool);
    buffer(kLights, m_lightBuffer);
    for (uint32_t i = 0; i < m_shown.size(); ++i) {
        const Volume& volume = *m_shown[i];
        if (volume.simulation.valid()) {
            image(kScalars, volume.simulation.scalars().view, m_linearClamp, i);
            image(kVelocity, volume.simulation.velocity().view, m_linearClamp, i);
        }
        image(kMedium, volume.medium.view, m_linearClamp, i);
        image(kLight, volume.light.view, m_linearClamp, i);
    }
    image(kWeatherSky, view.weatherSky ? view.weatherCube : VK_NULL_HANDLE, m_cubeSampler);
    image(kEnvironmentSky, view.environmentCube, m_cubeSampler, 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    image(kDistance, m_distance.view);
    // The path tracer does not read the depth buffer; its descriptor then points at another image.
    if (view.rasterDepth) image(kDepth, m_depthView, m_linearClamp, 0, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL);
    else image(kDepth, m_hdrCopy.view, m_linearClamp);
    image(kRawColorOut, m_rawColor.view);
    image(kRawInfoOut, m_rawInfo.view);
    image(kRawColor, m_rawColor.view, m_linearClamp);
    image(kRawInfo, m_rawInfo.view, m_linearClamp);
    const uint32_t now = m_parity, before = 1 - m_parity;
    image(kHistoryColorOut, m_historyColor[now].view);
    image(kHistoryInfoOut, m_historyInfo[now].view);
    image(kHistoryColor, m_historyColor[before].view, m_linearClamp);
    image(kHistoryInfo, m_historyInfo[before].view, m_linearClamp);
    image(kAccumulatedColor, m_historyColor[now].view, m_linearClamp);
    image(kAccumulatedInfo, m_historyInfo[now].view, m_linearClamp);
    image(kFilteredColorOut, m_filteredColor.view);
    image(kFilteredInfoOut, m_filteredInfo.view);
    image(kFilteredColor, m_filteredColor.view, m_linearClamp);
    image(kFilteredInfo, m_filteredInfo.view, m_linearClamp);
    image(kHdr, m_hdrView);
    image(kHdrCopy, m_hdrCopy.view, m_linearClamp);

    std::vector<VkWriteDescriptorSet> writes;
    for (const Entry& entry : entries) {
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = m_sets[slot];
        write.dstBinding = entry.binding;
        write.dstArrayElement = entry.element;
        write.descriptorCount = 1;
        write.descriptorType = bindingType(entry.binding);
        if (entry.buffer.buffer) write.pBufferInfo = &entry.buffer;
        else write.pImageInfo = &entry.image;
        writes.push_back(write);
    }
    VkWriteDescriptorSetAccelerationStructureKHR accel{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    if (view.tlas && m_context->rayTracingEnabled) {
        accel.accelerationStructureCount = 1;
        accel.pAccelerationStructures = &view.tlas;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.pNext = &accel;
        write.dstSet = m_sets[slot];
        write.dstBinding = kTlas;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        writes.push_back(write);
    }
    vkUpdateDescriptorSets(m_context->device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

// --- frame ----------------------------------------------------------------------------------------

bool FireRenderer::recordPrepare(VkCommandBuffer cmd, uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view,
                                 prof::GpuProfiler& profiler) {
    slot &= 1u;
    ++m_frame;
    // What this slot's last frame measured.
    if (m_readback[slot].pending) {
        m_readback[slot].pending = false;
        VK_CHECK(vmaInvalidateAllocation(m_context->allocator, m_lightReadback[slot].allocation, 0, VK_WHOLE_SIZE));
        FireLightHead head;
        std::memcpy(&head, m_lightReadback[slot].mapped, sizeof(head));
        m_lights.clear();
        for (size_t i = 0; i < m_readback[slot].emitterIds.size(); ++i) {
            const glm::vec4& c = head.volumeCentre[i];
            if (!std::isfinite(c.x + c.y + c.z + c.w)) continue;
            if (Volume* volume = findVolume(m_readback[slot].emitterIds[i])) volume->power = c.w;
            if (c.w > 0.0f) m_lights.push_back({glm::vec3(c), m_readback[slot].colors[i] * c.w});
        }
    }
    const bool wasActive = m_active;
    m_active = false;
    const bool wanted = m_available && settings.enabled && m_extent.width > 0 && settings.emitters &&
                        std::any_of(settings.emitters->begin(), settings.emitters->end(), [](const auto& e) { return e.enabled; });
    if (!wanted && m_volumes.empty()) {
        m_lights.clear();
        if (wasActive) ++m_stateVersion;
        return false;
    }
    const bool rayTraced = view.tlas != VK_NULL_HANDLE || !m_context->rayTracingEnabled;
    prof::GpuZone zone(profiler, cmd, "Fire Prepare", kLabelFire);
    fire::FireSettings effective = settings;
    if (!wanted) effective.emitters = nullptr; // releases the volumes
    updateVolumes(cmd, slot, effective, view, profiler);
    if (m_shown.empty() || !rayTraced) {
        m_lights.clear();
        m_historyValid = false;
        if (wasActive) ++m_stateVersion;
        return false;
    }
    ensureSized(std::clamp(settings.renderDivisor, 1u, 2u));
    if (!m_sizedLayoutsReady) {
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (Image* target : {&m_distance, &m_rawColor, &m_rawInfo, &m_historyColor[0], &m_historyColor[1], &m_historyInfo[0], &m_historyInfo[1],
                              &m_filteredColor, &m_filteredInfo, &m_hdrCopy}) {
            imageBarrier(cmd, target->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, target->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        m_sizedLayoutsReady = true;
    }
    for (Volume* volume : m_shown) ensureGrid(cmd, *volume, settings);
    m_parity ^= 1u;
    fillUniforms(slot, settings, view);
    writeDescriptors(slot, view);

    // Everything of the previous frame that reads or writes these images comes first.
    const VkPipelineStageFlags2 readers = kCompute | (m_context->rayTracingEnabled ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : VkPipelineStageFlags2(0));
    memoryBarrier(cmd, readers, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
    const auto perVolumePass = [&](VkPipeline pipeline, bool cells) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        for (uint32_t i = 0; i < m_shown.size(); ++i) {
            const Volume& volume = *m_shown[i];
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 1, 1, &volume.set, 0, nullptr);
            vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i), &i);
            if (cells) vkCmdDispatch(cmd, 1, 4, 2);
            else vkCmdDispatch(cmd, groups(volume.grid.x, 4), groups(volume.grid.y, 4), groups(volume.grid.z, 4));
        }
        computeToCompute(cmd);
    };
    {
        prof::GpuZone z(profiler, cmd, "Fire Medium", kLabelFire);
        perVolumePass(m_mediumPipeline, false);
    }
    {
        prof::GpuZone z(profiler, cmd, "Fire Lights", kLabelFire);
        perVolumePass(m_cellsPipeline, true);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cdfPipeline);
        vkCmdDispatch(cmd, 1, 1, 1);
        memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute | VK_PIPELINE_STAGE_2_COPY_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
        const VkBufferCopy region{0, 0, sizeof(FireLightHead)};
        vkCmdCopyBuffer(cmd, m_lightBuffer.handle, m_lightReadback[slot].handle, 1, &region);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        Readback& readback = m_readback[slot];
        readback.pending = true;
        readback.emitterIds.clear();
        readback.colors.clear();
        for (size_t i = 0; i < m_shown.size(); ++i) {
            const fire::FireEmitter& e = m_shownEmitters[i];
            readback.emitterIds.push_back(e.id);
            // Colour of the bulk of the flame, at unit luminance.
            const float kelvin = (e.source == fire::FireSource::Simulation ? e.flameTemperature * 0.85f : 1500.0f) * e.temperatureScale + e.temperatureOffset;
            const glm::vec3 color(fire::blackbodyRadiance(std::clamp(kelvin, 800.0f, 4000.0f)));
            readback.colors.push_back(color / std::max(luminance(color), 1e-12f));
        }
    }
    {
        prof::GpuZone z(profiler, cmd, "Fire Light Grid", kLabelFire);
        perVolumePass(m_lightPipeline, false);
    }
    memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, readers,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    for (Volume* volume : m_shown) ++volume->lightFrames;
    if (!settings.paused || !wasActive) ++m_stateVersion;
    m_active = true;
    return true;
}

void FireRenderer::recordComposite(VkCommandBuffer cmd, uint32_t slot, const FireViewInputs& view, prof::GpuProfiler& profiler) {
    slot &= 1u;
    if (!m_active) return;
    const uint32_t w = static_cast<uint32_t>(m_rect.z - m_rect.x), h = static_cast<uint32_t>(m_rect.w - m_rect.y);
    m_prevViewProj = view.viewProj;
    m_historyValid = true;
    if (w == 0 || h == 0) return; // off screen: it still lights the scene

    prof::GpuZone zone(profiler, cmd, "Fire Composite", kLabelFire);
    const VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    if (view.rasterDepth)
        imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
    else
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
    const auto pass = [&](VkPipeline pipeline, const char* name, uint32_t scale) {
        prof::GpuZone z(profiler, cmd, name, kLabelFire);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(cmd, groups(w * scale, 8), groups(h * scale, 8), 1);
    };
    pass(m_marchPipeline, "Fire March", 1);
    computeToCompute(cmd);
    pass(m_temporalPipeline, "Fire Temporal", 1);
    computeToCompute(cmd);
    pass(m_filterPipeline, "Fire Filter", 1);
    computeToCompute(cmd);

    // The background the heat haze refracts: the rectangle and the furthest the haze reaches.
    const int d = static_cast<int>(m_divisor), margin = 26;
    const int x0 = std::max(m_rect.x * d - margin, 0), y0 = std::max(m_rect.y * d - margin, 0);
    const int x1 = std::min(m_rect.z * d + margin, static_cast<int>(m_extent.width)), y1 = std::min(m_rect.w * d + margin, static_cast<int>(m_extent.height));
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.srcOffset = copy.dstOffset = {x0, y0, 0};
    copy.extent = {static_cast<uint32_t>(x1 - x0), static_cast<uint32_t>(y1 - y0), 1};
    vkCmdCopyImage(cmd, m_hdrImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_hdrCopy.handle, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COPY_BIT, 0, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
    pass(m_compositePipeline, "Fire Composite Pass", m_divisor);
    imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    if (view.rasterDepth)
        imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
}

// --- reporting ------------------------------------------------------------------------------------

uint64_t FireRenderer::memoryBytes() const {
    uint64_t bytes = m_pool.size + m_staging[0].size + m_staging[1].size + m_lightBuffer.size;
    for (const Image* image : {&m_distance, &m_rawColor, &m_rawInfo, &m_historyColor[0], &m_historyColor[1], &m_historyInfo[0], &m_historyInfo[1],
                               &m_filteredColor, &m_filteredInfo, &m_hdrCopy})
        bytes += image->sizeBytes;
    for (const auto& volume : m_volumes) bytes += volume->simulation.memoryBytes() + volume->medium.sizeBytes + volume->light.sizeBytes;
    return bytes;
}

std::vector<FireRenderer::VolumeInfo> FireRenderer::volumeInfo() const {
    std::vector<VolumeInfo> result;
    for (const auto& volume : m_volumes) {
        VolumeInfo info;
        info.emitterId = volume->emitterId;
        info.bytes = volume->simulation.memoryBytes() + volume->medium.sizeBytes + volume->light.sizeBytes;
        info.power = volume->power;
        if (!volume->problem.empty()) {
            info.text = volume->problem;
        } else if (volume->simulation.valid()) {
            const glm::uvec3 g = volume->simulation.grid();
            info.text = std::format("{} x {} x {} cells of {:.1f} cm, {:.1f} s simulated", g.x, g.y, g.z, volume->simulation.cellSize() * 100.0f,
                                    volume->simulation.simulatedSeconds());
        } else {
            size_t resident = 0;
            for (const auto& [key, frame] : m_resident)
                if (key.first == volume->sequence && frame.ready()) ++resident;
            info.text = std::format("frame {} of {}, {} resident", volume->shownA + 1, volume->files.size(), resident);
        }
        result.push_back(std::move(info));
    }
    return result;
}

bool FireRenderer::readSimulation(const fire::FireEmitter& emitter, glm::ivec3& dims, float& cellSize, std::vector<glm::vec3>& out) {
    Volume* volume = findVolume(emitter.id);
    if (!volume || !volume->simulation.valid() || volume->simulation.simulatedSeconds() <= 0.0f) return false;
    const glm::uvec3 grid = volume->simulation.grid();
    const size_t cells = static_cast<size_t>(grid.x) * grid.y * grid.z;
    Buffer staging = createBuffer(*m_context, cells * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu, "Fire Export");
    try {
        m_context->immediateSubmit([&](VkCommandBuffer cmd) {
            memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {grid.x, grid.y, grid.z};
            vkCmdCopyImageToBuffer(cmd, volume->simulation.scalars().handle, VK_IMAGE_LAYOUT_GENERAL, staging.handle, 1, &region);
            memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        });
        VK_CHECK(vmaInvalidateAllocation(m_context->allocator, staging.allocation, 0, VK_WHOLE_SIZE));
        out.resize(cells);
        const auto* texels = static_cast<const uint16_t*>(staging.mapped);
        for (size_t i = 0; i < cells; ++i) {
            const auto channel = [&](int c) { return glm::unpackHalf1x16(texels[i * 4 + static_cast<size_t>(c)]); };
            out[i] = glm::vec3(channel(2), emitter.ambientTemperature + channel(0), std::max(channel(3), 0.0f) / std::max(emitter.burnRate, 0.05f));
        }
    } catch (...) {
        destroyBuffer(*m_context, staging);
        throw;
    }
    destroyBuffer(*m_context, staging);
    dims = glm::ivec3(grid);
    cellSize = volume->simulation.cellSize();
    return true;
}

} // namespace gfx
