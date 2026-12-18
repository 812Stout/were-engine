#include "renderer/path_tracer.h"

#include "core/assert.h"
#include "core/hang_watchdog.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vk_common.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <random>
#include <vector>

namespace gfx {

namespace {

// Mirrors 'PathTracePush' in shaders/pt_common.glsl.
struct PathTracePush {
    glm::vec4 clearColor;
    glm::mat4 prevViewProj;
    uint32_t sampleIndex;
    uint32_t samplesPerFrame;
    uint32_t maxBounces;
    uint32_t flags;
    uint32_t seed;
    uint32_t debugMode;
    float radianceClamp;
    float sunThreshold;
    uint32_t emissiveTriangleCount;
    float emissivePower;
    float emissiveSelectProbability;
    uint32_t bounceLimits; // Russian roulette start | environment sampling last bounce << 16
};
static_assert(sizeof(PathTracePush) == 128);

constexpr uint32_t kFlagSunNee = 1u;
constexpr uint32_t kFlagSunMis = 2u;
constexpr uint32_t kFlagRussianRoulette = 4u;
constexpr uint32_t kFlagShowSky = 8u;
constexpr uint32_t kFlagEnvironment = 16u;
constexpr uint32_t kFlagEnvironmentNee = 32u;
constexpr uint32_t kFlagEmissiveNee = 64u;
constexpr uint32_t kFlagPowerLights = 128u;
constexpr uint32_t kFlagReconstruct = 256u;
constexpr uint32_t kFlagJitter = 512u;
constexpr uint32_t kFlagRis = 1024u;
constexpr uint32_t kFlagRrGuides = 2048u;
constexpr uint32_t kFlagSplit = 4096u;
constexpr uint32_t kFlagHalton = 8192u;
constexpr uint32_t kFlagWeather = 16384u; // PT_FLAG_WEATHER
constexpr uint32_t kFlagRrClampColor = 1u << 22; // PT_FLAG_RR_CLAMP_COLOR
constexpr uint32_t kFlagRrSkyNormal = 1u << 23;  // PT_FLAG_RR_SKY_NORMAL

// Diagnostic DLSS-RR input sanitising for isolating the NGX GPU hang (WERE_RR_SANITIZE: bit 1 =
// clamp colour to fp16 max, bit 2 = unit sky normals). Off by default; read once.
uint32_t rrSanitizeFlags() {
    static const uint32_t flags = [] {
        char* value = nullptr;
        size_t length = 0;
        uint32_t bits = 0;
        if (_dupenv_s(&value, &length, "WERE_RR_SANITIZE") == 0 && value) {
            bits = static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
            free(value);
            LOG_WARN("dlss", "WERE_RR_SANITIZE={}: colour clamp {}, unit sky normals {} (diagnostic)", bits,
                     (bits & 1u) ? "on" : "off", (bits & 2u) ? "on" : "off");
        }
        return ((bits & 1u) ? kFlagRrClampColor : 0u) | ((bits & 2u) ? kFlagRrSkyNormal : 0u);
    }();
    return flags;
}
constexpr uint32_t kImageBindings = 16;

// Mirrors the push constants of shaders/pt_accumulate.comp.
struct AccumulatePush {
    uint32_t previousSamples;
    uint32_t newSamples;
    uint32_t mode;
    uint32_t maxSamples;
};

constexpr VkShaderStageFlags kRayStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                                          VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;
constexpr VkFormat kSampleFormat = VK_FORMAT_R32G32B32A32_SFLOAT;

const glm::vec4 kLabelPathTrace{0.95f, 0.45f, 0.75f, 1.0f};

const char* const kCategoryNames[PathTracer::kCategoryCount] = {"camera moved", "lighting changed", "scene or materials changed",
                                                                "path tracing settings changed"};

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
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

} // namespace

uint32_t PathTracer::debugMode(DebugView view) {
    switch (view) {
    case DebugView::Albedo: return 1;
    case DebugView::Normal: return 2;
    case DebugView::GeometryNormal: return 3;
    case DebugView::Roughness: return 4;
    case DebugView::Metallic: return 5;
    case DebugView::Emissive: return 6;
    case DebugView::RayCount: return 7;
    case DebugView::Depth: return 8;
    case DebugView::DirectLighting: return 9;
    case DebugView::IndirectLighting: return 10;
    case DebugView::InstanceId: return 11;
    default: return 0;
    }
}

bool PathTracer::isDebugOutput(DebugView view) {
    // Direct / indirect lighting are radiance: tone mapped like the lit image.
    if (view == DebugView::DirectLighting || view == DebugView::IndirectLighting) return false;
    return debugMode(view) != 0 || view == DebugView::PtSamples || view == DebugView::DenoiseVariance ||
           view == DebugView::DenoiseHistory || view == DebugView::MotionVectors;
}

bool PathTracer::usesRayReconstruction(const PathTracerSettings& settings, DebugView view) const {
    // The custom denoiser's own views (raw, temporal, variance, history, motion) need the custom path.
    return settings.denoiser.backend == DenoiserBackend::DlssRayReconstruction && m_rr.available() &&
           usesReconstruction(settings, view) && view != DebugView::DenoiseRaw && view != DebugView::DenoiseTemporal &&
           view != DebugView::DenoiseVariance && view != DebugView::DenoiseHistory && view != DebugView::MotionVectors &&
           (settings.denoiser.spatial || settings.denoiser.temporal);
}

bool PathTracer::usesReconstruction(const PathTracerSettings& settings, DebugView view) {
    if (debugMode(view) != 0 || view == DebugView::PtSamples) return false; // first-hit and sample views: reference
    switch (view) {
    case DebugView::DenoiseRaw:
    case DebugView::DenoiseTemporal:
    case DebugView::DenoiseVariance:
    case DebugView::DenoiseHistory:
    case DebugView::MotionVectors: return true;
    default: return settings.denoiser.spatial || settings.denoiser.temporal;
    }
}

void PathTracer::init(VulkanContext& context, const std::filesystem::path& shaderDirectory,
                      VkDescriptorSetLayout frameSetLayout, VkDescriptorSetLayout sceneSetLayout,
                      VkDescriptorSetLayout geometrySetLayout, VkDescriptorSetLayout weatherSetLayout,
                      VkDescriptorSetLayout fireSetLayout, const RtGuardOptions& guard) {
    SPZ_ASSERT(context.rayTracingEnabled);
    // Which ray generation shader family to compile: with shader execution reordering when the device
    // offers it, unless this GPU + driver + shader build is known not to compile it (rt_compile_guard.h).
    // Decided before anything is created: when path tracing must stay off, nothing is (m_context stays
    // null, available() is false, the renderer uses the rasterizer).
    m_guard.configure(guard);
    m_ser = context.invocationReorderEnabled;
    m_compatNote.clear();
    if (!m_guard.isProbeChild() && !guard.directory.empty()) {
        core::watchdogStage("startup: checking ray tracing pipeline compilation");
        const RtCompileGuard::Decision decision =
            m_guard.decide(context.properties.vendorID, context.properties.deviceID, context.properties.driverVersion, {},
                           shaderDirectory, context.invocationReorderEnabled);
        m_compatNote = decision.note;
        if (!decision.pathTracing) {
            LOG_ERROR("rt", "Path tracing is unavailable on this driver ({}); the rasterizer is used", decision.note);
            return;
        }
        m_ser = decision.config == RtConfig::Ser;
    }
    m_weatherSetLayout = weatherSetLayout;
    m_fireSetLayout = fireSetLayout;
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;

    // The path tracer's own images: per-frame samples, running mean, HDR output, and the
    // denoiser G-buffer the ray generation shader writes in reconstruction mode. Images are
    // allocated when a mode first needs them, so any of them may be unbound.
    constexpr VkShaderStageFlags kRaygenCompute = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutBinding bindings[kImageBindings] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, kRaygenCompute, nullptr},                 // samples
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},    // reference mean
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},    // HDR target
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr}, // albedo
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr}, // emission
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr}, // normal + depth (current)
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr}, // motion
    };
    // 7-12: DLSS-RR guides (diffuse albedo, specular albedo, normal + roughness, depth, motion, hit distance);
    // 13-15: the custom denoiser's specular signal (samples, albedo + roughness, motion of the reflected point).
    for (uint32_t i = 7; i < kImageBindings; ++i)
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr};
    VkDescriptorBindingFlags bindingFlags[kImageBindings];
    for (VkDescriptorBindingFlags& flags : bindingFlags) flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = kImageBindings;
    flagsInfo.pBindingFlags = bindingFlags;
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.bindingCount = kImageBindings;
    layoutInfo.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_imageSetLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_imageSetLayout, "Path Tracer Image Set Layout");

    const VkDescriptorPoolSize poolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kImageBindings * 2};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
    const VkDescriptorSetLayout setLayouts[2] = {m_imageSetLayout, m_imageSetLayout};
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = m_pool;
    setInfo.descriptorSetCount = 2;
    setInfo.pSetLayouts = setLayouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, m_imageSets.data()));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_imageSets[0], "Path Tracer Image Set (even frames)");
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_imageSets[1], "Path Tracer Image Set (odd frames)");

    const auto start = std::chrono::steady_clock::now();
    createPipelines(frameSetLayout, sceneSetLayout, geometrySetLayout);
    m_denoiser.init(context, shaderDirectory);
    m_rr.init(context, shaderDirectory.parent_path() / "ngx");
    m_pipelineCreateMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    LOG_INFO("rt", "Path tracing pipelines created in {:.1f} ms: raygen{}, 2 miss, 1 hit group (closest hit + any hit), "
             "accumulation, 5 denoiser passes; shader binding table {} bytes (handle size {}, base alignment {})",
             m_pipelineCreateMs, m_ser ? " (shader execution reordering)" : " (no shader execution reordering)",
             m_variants[kVariantDefault].sbt.size,
             context.shaderGroupHandleSize, context.shaderGroupBaseAlignment);
}

void PathTracer::createPipelines(VkDescriptorSetLayout frameSetLayout, VkDescriptorSetLayout sceneSetLayout,
                                 VkDescriptorSetLayout geometrySetLayout) {
    VulkanContext& context = *m_context;
    VkDevice device = context.device;
    {
        // Set 4: the weather set (sky cube, cloud shadow map, hydrology grid; WeatherRenderer).
        // Set 5: the fire set (fire media, light sampling table; FireRenderer).
        const VkDescriptorSetLayout sets[6] = {frameSetLayout, sceneSetLayout, geometrySetLayout, m_imageSetLayout, m_weatherSetLayout,
                                               m_fireSetLayout};
        const VkPushConstantRange push{kRayStages, 0, sizeof(PathTracePush)};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 6;
        info.pSetLayouts = sets;
        info.pushConstantRangeCount = 1;
        info.pPushConstantRanges = &push;
        VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &m_pipelineLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, "Path Tracing Pipeline Layout");
    }
    // --- accumulation (compute) ---------------------------------------------------------------
    {
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(AccumulatePush)};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &m_imageSetLayout;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_accumulateLayout));
        VkShaderModule accumulate = loadShaderModule(context, m_shaderDirectory / "pt_accumulate.comp.spv");
        try {
            m_accumulatePipeline = createComputePipeline(context, accumulate, m_accumulateLayout, "Path Tracer Accumulation");
        } catch (...) {
            vkDestroyShaderModule(device, accumulate, nullptr);
            throw;
        }
        vkDestroyShaderModule(device, accumulate, nullptr);
    }
    createVariant(kVariantDefault);
}

// One ray tracing pipeline (+ its shader binding table) per ray generation shader variant. The
// environment sampling code is only compiled into the variant that uses it: dormant, it cost
// 0.3 ms per frame (register pressure), so the default variant leaves it out.
void PathTracer::createVariant(uint32_t index) {
    VulkanContext& context = *m_context;
    VkDevice device = context.device;
    RtVariant& variant = m_variants[index];
    SPZ_ASSERT(!variant.pipeline);
    const auto start = std::chrono::steady_clock::now();

    enum Stage { kRaygen, kMiss, kShadowMiss, kClosestHit, kAnyHit, kStageCount };
    // With shader execution reordering the ray generation shader sorts threads by what their
    // radiance ray hit before running the hit shaders and the shading that follows.
    const bool ser = m_ser;
    const std::string raygenFile = std::string("pathtrace") + (ser ? "_ser" : "") + ((index & kVariantEnvironment) ? "_env" : "") +
                                   ((index & kVariantTransmission) ? "_glass" : "") + ((index & kVariantRis) ? "_ris" : "") +
                                   ((index & kVariantRrGuides) ? "_rr" : "") + ((index & kVariantSpecularSplit) ? "_split" : "") +
                                   ((index & kVariantWeather) ? "_wx" : "") + ((index & kVariantFire) ? "_fire" : "") + ".rgen.spv";
    const char* raygen = raygenFile.c_str();
    const char* const kFiles[kStageCount] = {raygen, "pathtrace.rmiss.spv", "pathtrace_shadow.rmiss.spv",
                                             "pathtrace.rchit.spv", "pathtrace.rahit.spv"};
    static const VkShaderStageFlagBits kStageBits[kStageCount] = {
        VK_SHADER_STAGE_RAYGEN_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR, VK_SHADER_STAGE_MISS_BIT_KHR,
        VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, VK_SHADER_STAGE_ANY_HIT_BIT_KHR};
    VkShaderModule modules[kStageCount] = {};
    const auto cleanup = [&] {
        for (VkShaderModule module : modules)
            if (module) vkDestroyShaderModule(device, module, nullptr);
    };
    try {
        VkPipelineShaderStageCreateInfo stages[kStageCount]{};
        for (int i = 0; i < kStageCount; ++i) {
            modules[i] = loadShaderModule(context, m_shaderDirectory / kFiles[i]);
            stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[i].stage = kStageBits[i];
            stages[i].module = modules[i];
            stages[i].pName = "main";
        }

        // Shader groups in shader binding table order: raygen | miss, shadow miss | hit group.
        VkRayTracingShaderGroupCreateInfoKHR groups[4]{};
        for (VkRayTracingShaderGroupCreateInfoKHR& group : groups) {
            group.sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR;
            group.type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
            group.generalShader = group.closestHitShader = group.anyHitShader = group.intersectionShader = VK_SHADER_UNUSED_KHR;
        }
        groups[0].generalShader = kRaygen;
        groups[1].generalShader = kMiss;
        groups[2].generalShader = kShadowMiss;
        groups[3].type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR;
        groups[3].closestHitShader = kClosestHit;
        groups[3].anyHitShader = kAnyHit;

        VkRayTracingPipelineCreateInfoKHR info{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
        info.stageCount = kStageCount;
        info.pStages = stages;
        info.groupCount = 4;
        info.pGroups = groups;
        // Every ray is traced from the ray generation shader (the path loop is iterative).
        info.maxPipelineRayRecursionDepth = 1;
        info.layout = m_pipelineLayout;
        // The driver compiles the ray tracing pipeline here (about 1-2 s on a cold driver cache). On
        // driver 621.24 this call crashed the process for the SER pipeline: the compile is announced
        // in the log first and protected by the compile guard's marker (rt_compile_guard.h).
        const RtConfig config = ser ? RtConfig::Ser : RtConfig::Plain;
        LOG_INFO("rt", "Compiling ray tracing pipeline {} ({}, 5 stages, recursion depth 1)", raygenFile,
                 ser ? "shader execution reordering" : "no shader execution reordering");
        core::watchdogStage("path tracer: driver compiling a ray tracing pipeline");
        m_guard.beginCompile(config, raygenFile);
        const auto compileStart = std::chrono::steady_clock::now();
        const VkResult result =
            vkCreateRayTracingPipelinesKHR(device, VK_NULL_HANDLE, VK_NULL_HANDLE, 1, &info, nullptr, &variant.pipeline);
        const double compileMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compileStart).count();
        if (result != VK_SUCCESS) {
            const std::string detail = std::format("vkCreateRayTracingPipelinesKHR({}) returned {}", raygenFile, vkResultToString(result));
            m_guard.endCompile(false, detail, compileMs);
            if (result != VK_ERROR_DEVICE_LOST) m_guard.recordFailure(config, detail);
            variant.pipeline = VK_NULL_HANDLE;
            VK_CHECK(result); // throws (device loss: reports and ends the process)
        }
        m_guard.endCompile(true, {}, compileMs);
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE, variant.pipeline, ("Path Tracing Pipeline " + raygenFile).c_str());
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();

    // --- shader binding table ---------------------------------------------------------------------
    constexpr uint32_t kGroupCount = 4;
    const uint32_t handleSize = context.shaderGroupHandleSize;
    const VkDeviceSize handleStride = alignUp(handleSize, context.shaderGroupHandleAlignment);
    const VkDeviceSize baseAlignment = context.shaderGroupBaseAlignment;
    std::vector<uint8_t> handles(static_cast<size_t>(kGroupCount) * handleSize);
    VK_CHECK(vkGetRayTracingShaderGroupHandlesKHR(device, variant.pipeline, 0, kGroupCount, handles.size(), handles.data()));
    // Regions: [raygen][miss, shadow miss][hit group], each starting at a base-aligned address.
    const VkDeviceSize raygenSize = alignUp(handleStride, baseAlignment);
    const VkDeviceSize missSize = alignUp(2 * handleStride, baseAlignment);
    const VkDeviceSize hitSize = alignUp(handleStride, baseAlignment);
    // The buffer's address is not guaranteed to be base-aligned: over-allocate and align inside.
    variant.sbt = createBuffer(context, raygenSize + missSize + hitSize + baseAlignment,
                               VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                               BufferMemory::CpuToGpu, "Path Tracer Shader Binding Table");
    const VkDeviceAddress bufferAddress = bufferDeviceAddress(context, variant.sbt);
    const VkDeviceAddress base = alignUp(bufferAddress, baseAlignment);
    uint8_t* data = static_cast<uint8_t*>(variant.sbt.mapped) + (base - bufferAddress);
    std::memset(variant.sbt.mapped, 0, static_cast<size_t>(variant.sbt.size));
    std::memcpy(data, handles.data(), handleSize);                                              // raygen
    std::memcpy(data + raygenSize, handles.data() + handleSize, handleSize);                    // miss 0
    std::memcpy(data + raygenSize + handleStride, handles.data() + 2 * handleSize, handleSize); // miss 1 (shadow)
    std::memcpy(data + raygenSize + missSize, handles.data() + 3 * handleSize, handleSize);     // hit group 0
    VK_CHECK(vmaFlushAllocation(context.allocator, variant.sbt.allocation, 0, VK_WHOLE_SIZE));
    variant.raygen = {base, raygenSize, raygenSize}; // for raygen, stride must equal size
    variant.miss = {base + raygenSize, handleStride, missSize};
    variant.hit = {base + raygenSize + missSize, handleStride, hitSize};
    variant.callable = {};
    variant.createMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (index != kVariantDefault)
        LOG_INFO("rt", "Path tracing pipeline variant {} created on first use in {:.1f} ms", raygenFile, variant.createMs);
}

void PathTracer::fallBackWithoutSer(const std::string& reason) {
    VulkanContext& context = *m_context;
    LOG_ERROR("rt", "A shader execution reordering pipeline failed to compile ({}); the path tracer continues without SER "
              "(recorded: the next start compiles without SER on this driver)", reason);
    // In-flight frames may still use the existing pipelines and shader binding tables.
    VK_CHECK(vkDeviceWaitIdle(context.device));
    for (RtVariant& variant : m_variants) {
        destroyBuffer(context, variant.sbt);
        if (variant.pipeline) vkDestroyPipeline(context.device, variant.pipeline, nullptr);
        variant = {};
    }
    m_ser = false;
    m_compatNote = "shader execution reordering is off: a SER pipeline failed to compile (" + reason + ")";
    createVariant(kVariantDefault);
}

void PathTracer::destroyImages() {
    if (!m_context) return;
    destroyImage(*m_context, m_sampleImage);
    destroyImage(*m_context, m_accumulationImage);
    m_denoiser.releaseImages();
    m_rr.releaseResources();
}

uint64_t PathTracer::memoryBytes() const {
    uint64_t bytes = m_sampleImage.sizeBytes + m_accumulationImage.sizeBytes + m_denoiser.memoryBytes() + m_rr.memoryBytes();
    for (const RtVariant& variant : m_variants) bytes += variant.sbt.size;
    return bytes;
}

void PathTracer::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyImages();
    m_denoiser.shutdown();
    m_rr.shutdown();
    for (RtVariant& variant : m_variants) {
        destroyBuffer(*m_context, variant.sbt);
        if (variant.pipeline) vkDestroyPipeline(device, variant.pipeline, nullptr);
        variant = {};
    }
    if (m_accumulatePipeline) vkDestroyPipeline(device, m_accumulatePipeline, nullptr);
    if (m_pipelineLayout) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_accumulateLayout) vkDestroyPipelineLayout(device, m_accumulateLayout, nullptr);
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_imageSetLayout) vkDestroyDescriptorSetLayout(device, m_imageSetLayout, nullptr);
    m_accumulatePipeline = VK_NULL_HANDLE;
    m_pipelineLayout = m_accumulateLayout = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_imageSetLayout = VK_NULL_HANDLE;
    m_imageSets = {};
    m_context = nullptr;
}

void PathTracer::resize(VkExtent2D extent, const Image& hdrTarget) {
    SPZ_ASSERT(available());
    destroyImages();
    m_extent = extent;
    m_renderExtent = extent;
    m_hdrTarget = {};
    m_hdrTarget.handle = hdrTarget.handle;
    m_hdrTarget.view = hdrTarget.view;
    m_hdrTarget.format = hdrTarget.format;
    m_hdrTarget.extent = extent;
    m_framesSinceResize = 0;
    reset("resolution changed");
}

void PathTracer::disableRayReconstruction(const std::string& reason) {
    if (!m_context) return;
    // Frames in flight may still read the guide images / run the NGX feature.
    const VkResult idle = vkDeviceWaitIdle(m_context->device);
    if (idle == VK_ERROR_DEVICE_LOST) exitAfterGpuHang("device lost while recovering from a DLSS Ray Reconstruction failure");
    VK_CHECK(idle);
    m_rr.disable(reason);
    // The image sets keep stale views in the RR bindings; they are partially bound and only the RR
    // raygen variant (never bound again) uses them.
    m_rr.releaseResources();
    m_rrActive = false;
    m_historyValid = false;
    reset("DLSS Ray Reconstruction failed: switched to the custom denoiser");
    LOG_WARN("dlss", "DLSS Ray Reconstruction disabled for this session ({}); the custom SVGF denoiser takes over "
             "with fresh history. The path tracer now holds {:.0f} MiB",
             reason, memoryBytes() / 1048576.0);
}

void PathTracer::reset(const char* reason) {
    m_pendingReset = true;
    m_pendingReason = reason;
}

void PathTracer::writeImageSets() {
    for (uint32_t parity = 0; parity < 2; ++parity) {
        const VkImageView views[kImageBindings] = {m_sampleImage.view,
                                                   m_accumulationImage.view,
                                                   m_hdrTarget.view,
                                                   m_denoiser.albedo().view,
                                                   m_denoiser.emission().view,
                                                   m_denoiser.normalDepth(parity).view,
                                                   m_denoiser.motion().view,
                                                   m_rr.diffuseAlbedo().view,
                                                   m_rr.specularAlbedo().view,
                                                   m_rr.normalRoughness().view,
                                                   m_rr.depth().view,
                                                   m_rr.motion().view,
                                                   m_rr.specularHitDistance().view,
                                                   m_denoiser.specularSamples().view,
                                                   m_denoiser.specularAlbedo().view,
                                                   m_denoiser.specularMotion().view};
        VkDescriptorImageInfo infos[kImageBindings]{};
        VkWriteDescriptorSet writes[kImageBindings]{};
        uint32_t count = 0;
        for (uint32_t binding = 0; binding < kImageBindings; ++binding) {
            if (!views[binding]) continue; // partially bound: not allocated (yet)
            infos[count] = {VK_NULL_HANDLE, views[binding], VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet& write = writes[count];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = m_imageSets[parity];
            write.dstBinding = binding;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            write.pImageInfo = &infos[count];
            ++count;
        }
        vkUpdateDescriptorSets(m_context->device, count, writes, 0, nullptr);
    }
}

// Lazy allocation: the images a mode needs, the first time it needs them.
void PathTracer::ensureImages(VkCommandBuffer cmd, ImageMode mode, uint32_t rrPreset, float rrRenderScale) {
    VulkanContext& context = *m_context;
    // Only DLSS-RR upscales; the reference and the custom denoiser trace at the output resolution.
    const VkExtent2D renderExtent =
        mode == ImageMode::RayReconstruction ? RayReconstruction::renderExtent(m_extent, rrRenderScale) : m_extent;
    if (m_sampleImage.handle &&
        (renderExtent.width != m_renderExtent.width || renderExtent.height != m_renderExtent.height)) {
        // Render resolution changed (scale setting, or switching between DLSS-RR and another
        // mode): everything sized by it is reallocated. Once per change, never per frame.
        VK_CHECK(vkDeviceWaitIdle(context.device));
        destroyImages();
        m_historyValid = false;
    }
    m_renderExtent = renderExtent;
    const bool reconstruction = mode == ImageMode::Custom;
    const bool needSample = !m_sampleImage.handle;
    const bool needAccumulation = mode == ImageMode::Reference && !m_accumulationImage.handle;
    const bool needDenoiser = reconstruction && !m_denoiser.allocated();
    const bool needRr = mode == ImageMode::RayReconstruction && (!m_rr.allocated() || m_rr.activePreset() != rrPreset);
    if (!needSample && !needAccumulation && !needDenoiser && !needRr) return;
    // The image sets are about to change and frames still in flight may be using them. This
    // happens once per mode and size (first use, after a resize), never per frame.
    VK_CHECK(vkDeviceWaitIdle(context.device));
    if (needSample)
        // Sampled: DLSS-RR reads it as its colour input.
        m_sampleImage = createImage2D(context, m_renderExtent.width, m_renderExtent.height, kSampleFormat,
                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                      "Path Tracer Frame Samples");
    if (needAccumulation)
        m_accumulationImage = createImage2D(context, m_extent.width, m_extent.height, kSampleFormat,
                                            VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                            "Path Tracer Accumulation");
    if (needDenoiser || (reconstruction && needSample)) {
        m_denoiser.ensureImages(cmd, m_extent, m_sampleImage, m_hdrTarget);
        m_historyValid = false;
    }
    if (needRr) {
        m_rr.ensureResources(cmd, m_renderExtent, m_extent, rrPreset);
        m_historyValid = false;
    }
    writeImageSets();
    LOG_INFO("rt", "Path tracer images allocated for {} at {}x{}: the path tracer now holds {:.0f} MiB",
             mode == ImageMode::Custom              ? "reconstruction"
             : mode == ImageMode::RayReconstruction ? "DLSS Ray Reconstruction"
                                                    : "reference accumulation",
             m_renderExtent.width, m_renderExtent.height, memoryBytes() / 1048576.0);
}

uint32_t PathTracer::record(VkCommandBuffer cmd, const FrameInputs& inputs, prof::GpuProfiler& profiler) {
    SPZ_ASSERT(available() && m_hdrTarget.handle);
    const PathTracerSettings& settings = inputs.settings;
    const bool reconstruction = usesReconstruction(settings, inputs.debugView);
    const bool rr = reconstruction && usesRayReconstruction(settings, inputs.debugView);

    // --- accumulation / history state -----------------------------------------------------------
    if (m_haveState && reconstruction != m_reconstructing)
        reset(reconstruction ? "switched to reconstruction" : "switched to reference accumulation");
    else if (m_haveState && reconstruction && rr != m_rrActive)
        reset(rr ? "switched to DLSS Ray Reconstruction" : "switched to the custom denoiser");
    m_reconstructing = reconstruction;
    m_rrActive = rr;
    bool cameraMoved = false;
    for (uint32_t i = 0; i < kCategoryCount; ++i) {
        if (!m_haveState || inputs.stateHash[i] == m_stateHash[i]) continue;
        if (i == kCamera) {
            cameraMoved = true;
            // Reconstruction follows the camera by reprojection: no restart.
            if (reconstruction) continue;
        }
        if (m_pendingReset) continue;
        // The application picks up a new aspect ratio a frame or two after the swapchain was
        // recreated; that projection change belongs to the resize, not to a camera move.
        reset(i == kCamera && m_framesSinceResize < 4 ? "resolution changed" : kCategoryNames[i]);
    }
    ++m_framesSinceResize;
    m_stateHash = inputs.stateHash;
    m_haveState = true;
    if (m_pendingReset) {
        m_pendingReset = false;
        m_samples = 0;
        m_staticFrames = 0;
        m_historyValid = false;
        m_resetReason = m_pendingReason;
        ++m_resetCount;
        // Deterministic: the same sample sequence after every reset. Otherwise every
        // accumulation gets its own sequence.
        m_seed = settings.seed;
        if (!settings.deterministic) m_seed ^= std::random_device{}() * 2654435761u + m_resetCount;
        m_frameCounter = 0;
        m_prevViewProj = inputs.viewProj;
    } else {
        m_staticFrames = cameraMoved ? 0 : m_staticFrames + 1;
    }

    uint32_t samples = std::clamp(settings.samplesPerFrame, 1u, 64u);
    if (!reconstruction && settings.maxSamples > 0)
        samples = std::min(samples, settings.maxSamples - std::min(m_samples, settings.maxSamples));
    if (samples == 0) return 0; // converged to the limit: the HDR target already holds the result

    ensureImages(cmd, rr ? ImageMode::RayReconstruction : reconstruction ? ImageMode::Custom : ImageMode::Reference,
                 settings.denoiser.rrPreset, settings.denoiser.rrRenderScale);
    if (rr && !m_rr.available()) {
        m_rrActive = false;
        m_historyValid = false;
        throw RayReconstructionError("availability", "DLSS Ray Reconstruction became unavailable: " + m_rr.status());
    }

    const VkPipelineStageFlags2 rayStage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    const VkPipelineStageFlags2 computeStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const uint32_t parity = m_frameCounter & 1u;

    prof::GpuZone zone(profiler, cmd, "Path Tracing", kLabelPathTrace);

    // --- trace -------------------------------------------------------------------------------
    {
        prof::GpuZone dispatchZone(profiler, cmd, "Ray Dispatch", kLabelPathTrace);
        // Last frame's accumulation / reconstruction passes read the images this dispatch rewrites.
        memoryBarrier(cmd, computeStage | VK_PIPELINE_STAGE_2_COPY_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT, rayStage,
                      VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        imageBarrier(cmd, m_sampleImage.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, computeStage, 0,
                     rayStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (rr) {
            // Last frame's DLSS-RR evaluation left the guides in SHADER_READ_ONLY_OPTIMAL; every
            // pixel is rewritten.
            for (const Image* image : {&m_rr.diffuseAlbedo(), &m_rr.specularAlbedo(), &m_rr.normalRoughness(), &m_rr.depth(),
                                       &m_rr.motion(), &m_rr.specularHitDistance()})
                imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, computeStage, 0, rayStage,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        PathTracePush push{};
        push.clearColor = glm::vec4(inputs.clearColor, 1.0f);
        push.prevViewProj = m_prevViewProj;
        push.sampleIndex = reconstruction ? m_frameCounter : m_samples; // (DLSS-RR: frames, the Halton phase)
        push.samplesPerFrame = samples;
        push.maxBounces = std::min(settings.maxBounces, 64u);
        const bool fire = inputs.fire && inputs.fireSet;
        const bool emissive = settings.emissiveNee && inputs.emissiveTriangleCount > 0 && inputs.emissivePower > 0.0f;
        push.flags = (settings.sunNee ? kFlagSunNee : 0u) | (settings.sunMis ? kFlagSunMis : 0u) |
                     (settings.russianRoulette ? kFlagRussianRoulette : 0u) | (inputs.showSky ? kFlagShowSky : 0u) |
                     (inputs.environmentLoaded ? kFlagEnvironment : 0u) |
                     (settings.environmentNee && inputs.environmentLoaded ? kFlagEnvironmentNee : 0u) |
                     (emissive ? kFlagEmissiveNee : 0u) |
                     (settings.lightSampling == LightSampling::Power ? kFlagPowerLights : 0u) |
                     (reconstruction && !rr ? kFlagReconstruct : 0u) | (rr ? kFlagRrGuides | rrSanitizeFlags() : 0u) |
                     (reconstruction && !rr && settings.denoiser.specularSignal ? kFlagSplit : 0u) |
                     (reconstruction && !rr && settings.denoiser.haltonJitter ? kFlagHalton : 0u) |
                     (!reconstruction || settings.denoiser.jitter ? kFlagJitter : 0u) |
                     (emissive && !fire && settings.risCandidates > 0 ? kFlagRis | (std::min(settings.risCandidates, 32u) << 16) : 0u) |
                     (inputs.weather && inputs.weatherSet ? kFlagWeather : 0u);
        push.seed = m_seed;
        push.debugMode = debugMode(inputs.debugView);
        push.radianceClamp = std::max(settings.radianceClamp, 0.0f);
        push.sunThreshold = inputs.sunThreshold;
        push.emissiveTriangleCount = emissive ? inputs.emissiveTriangleCount : 0u;
        push.emissivePower = inputs.emissivePower;
        push.emissiveSelectProbability = std::clamp(inputs.emissiveSelectProbability, 0.0f, 1.0f);
        push.bounceLimits = std::min(settings.rouletteStartBounce, 0xFFFFu) |
                            (std::min(settings.environmentNeeMaxBounce, 0xFFFFu) << 16);

        // The variant with environment sampling compiled in, created the first time it is needed.
        const uint32_t variantIndex = ((push.flags & kFlagEnvironmentNee) ? kVariantEnvironment : 0u) |
                                      (inputs.transmission ? kVariantTransmission : 0u) | ((push.flags & kFlagRis) ? kVariantRis : 0u) |
                                      ((push.flags & kFlagRrGuides) ? kVariantRrGuides : 0u) |
                                      ((push.flags & kFlagSplit) ? kVariantSpecularSplit : 0u) |
                                      ((push.flags & kFlagWeather) ? kVariantWeather : 0u) | (fire ? kVariantFire : 0u);
        if (!m_variants[variantIndex].pipeline) {
            try {
                createVariant(variantIndex);
            } catch (const std::exception& e) {
                if (!m_ser) throw;
                fallBackWithoutSer(e.what()); // nothing of this frame's ray tracing is recorded yet
                if (!m_variants[variantIndex].pipeline) createVariant(variantIndex);
            }
        }
        const RtVariant& variant = m_variants[variantIndex];
        const VkDescriptorSet sets[6] = {inputs.frameSet, inputs.sceneSet, inputs.geometrySet, m_imageSets[parity], inputs.weatherSet,
                                         inputs.fireSet};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, variant.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pipelineLayout, 0, 6, sets, 0, nullptr);
        vkCmdPushConstants(cmd, m_pipelineLayout, kRayStages, 0, sizeof(push), &push);
        vkCmdTraceRaysKHR(cmd, &variant.raygen, &variant.miss, &variant.hit, &variant.callable, m_renderExtent.width,
                          m_renderExtent.height, 1);
    }

    if (rr) {
        // --- DLSS Ray Reconstruction into the HDR target -----------------------------------------
        RayReconstruction::EvalParams params;
        params.frameNumber = inputs.frameNumber;
        params.color = &m_sampleImage;
        params.output = &m_hdrTarget;
        params.jitter = RayReconstruction::jitter(m_frameCounter);
        params.reset = !m_historyValid;
        params.worldToView = inputs.view;
        // Our projection flips y (Vulkan NDC y down); DLSS expects D3D-style clip space (NDC y up
        // maps to the top of the image).
        params.viewToClip = inputs.projection;
        params.viewToClip[1][1] = -params.viewToClip[1][1];
        m_historyValid = false; // remains false if evaluation throws; counters below only advance on success
        m_rr.record(cmd, params, profiler);
        m_historyValid = true;
        ++m_frameCounter;
        m_prevViewProj = inputs.viewProj;
        m_samples += samples;
        return samples;
    }

    if (reconstruction) {
        // --- spatiotemporal reconstruction into the HDR target -----------------------------------
        memoryBarrier(cmd, rayStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, computeStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        Denoiser::FrameParams params;
        params.settings = settings.denoiser;
        if (inputs.fire && inputs.fireSet && settings.denoiser.temporal && settings.denoiser.spatial) {
            // Flickering light: a short history, and the filtered image throughout. The default's long
            // history would average the flicker away, and its converged image assumes a still scene.
            params.settings.historyCap = std::min(params.settings.historyCap, std::max(params.settings.movingHistoryCap, 32u));
            params.settings.movingHistoryCap = params.settings.historyCap;
        }
        switch (inputs.debugView) {
        case DebugView::DenoiseRaw: params.mode = Denoiser::Mode::Raw; break;
        case DebugView::DenoiseTemporal: params.mode = Denoiser::Mode::Temporal; break;
        case DebugView::DenoiseVariance: params.mode = Denoiser::Mode::Variance; break;
        case DebugView::DenoiseHistory: params.mode = Denoiser::Mode::History; break;
        case DebugView::MotionVectors: params.mode = Denoiser::Mode::Motion; break;
        default: params.mode = Denoiser::Mode::Final; break;
        }
        params.reset = !m_historyValid;
        params.parity = parity;
        // Camera rays through the image corner and their change per pixel, at unit view depth.
        const glm::mat4 invViewProj = glm::inverse(inputs.viewProj);
        const auto farPoint = [&](float x, float y) {
            const glm::vec4 p = invViewProj * glm::vec4(x, y, 1.0f, 1.0f);
            return glm::vec3(p) / p.w - inputs.cameraPosition;
        };
        const glm::vec3 forward = glm::normalize(farPoint(0.0f, 0.0f));
        const auto unitDepth = [&](const glm::vec3& d) { return d / glm::dot(d, forward); };
        const glm::vec3 corner = unitDepth(farPoint(-1.0f, -1.0f));
        params.cameraPosition = inputs.cameraPosition;
        params.rayOrigin = corner;
        params.rayDx = (unitDepth(farPoint(1.0f, -1.0f)) - corner) / static_cast<float>(m_extent.width);
        params.rayDy = (unitDepth(farPoint(-1.0f, 1.0f)) - corner) / static_cast<float>(m_extent.height);
        m_denoiser.record(cmd, params, profiler);
        m_historyValid = true;
        ++m_frameCounter;
        m_prevViewProj = inputs.viewProj;
        m_samples += samples;
        return samples;
    }

    // --- reference: accumulate and resolve into the HDR target -----------------------------------
    {
        prof::GpuZone accumulateZone(profiler, cmd, "Accumulation", kLabelPathTrace);
        imageBarrier(cmd, m_sampleImage.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, rayStage,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, computeStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        // The running mean survives from frame to frame, except right after a reset.
        imageBarrier(cmd, m_accumulationImage.handle, m_samples == 0 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_GENERAL, computeStage,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, computeStage,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        // The previous frame's tone mapping sampled the HDR target; all of it is rewritten.
        imageBarrier(cmd, m_hdrTarget.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                     computeStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        const AccumulatePush push{m_samples, samples, inputs.debugView == DebugView::PtSamples ? 1u : 0u, settings.maxSamples};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_accumulatePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_accumulateLayout, 0, 1, &m_imageSets[0], 0, nullptr);
        vkCmdPushConstants(cmd, m_accumulateLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
        vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);

        imageBarrier(cmd, m_hdrTarget.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, computeStage,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    m_prevViewProj = inputs.viewProj;
    m_samples += samples;
    return samples;
}

} // namespace gfx
