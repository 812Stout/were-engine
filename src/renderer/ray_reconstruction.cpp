#include "renderer/ray_reconstruction.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/gpu_profiler.h"
#include "renderer/vulkan_context.h"

#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <optional>
#include <chrono>
#include <cstdlib>
#include <cstring>

#if WERE_HAS_DLSS
#pragma warning(push, 0)
#include <nvsdk_ngx_helpers.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>
#pragma warning(pop)
#include <windows.h>
#endif

namespace gfx {

namespace {

// Halton radical inverse.
float halton(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float result = 0.0f;
    while (index > 0) {
        f /= static_cast<float>(base);
        result += f * static_cast<float>(index % base);
        index /= base;
    }
    return result;
}

} // namespace

glm::vec2 RayReconstruction::jitter(uint32_t frame) {
    // The camera ray of frame i goes through pixel + halton(i). DLSS takes the opposite sign
    // (measured on the quality benchmark: the other three sign combinations score 0.2-1.1 dB
    // lower and flicker 2-8x more on a still camera).
    const uint32_t i = frame % kJitterPhases + 1u;
    return 0.5f - glm::vec2(halton(i, 2), halton(i, 3));
}

VkExtent2D RayReconstruction::renderExtent(VkExtent2D target, float scale) {
    scale = std::clamp(scale, 1.0f / 3.0f, 1.0f);
    if (scale > 0.999f) return target;
    const auto axis = [scale](uint32_t size) { return std::max(1u, static_cast<uint32_t>(std::lround(size * scale))); };
    return {axis(target.width), axis(target.height)};
}

#if WERE_HAS_DLSS

namespace {

// Project identifier for NGX (engine type CUSTOM: any GUID-like string; generated once for the
// Were Engine and kept constant so driver-side settings stay attached to it).
constexpr const char* kProjectId = "7c1e4b2a-93d5-4f08-b6a1-5e2d8c0f9a37";
constexpr const char* kEngineVersion = "0.6.0";
const glm::vec4 kLabelRr{0.40f, 0.90f, 0.35f, 1.0f};

const char* resultString(NVSDK_NGX_Result result) {
    switch (result) {
    case NVSDK_NGX_Result_Success: return "success";
    case NVSDK_NGX_Result_FAIL_FeatureNotSupported: return "feature not supported";
    case NVSDK_NGX_Result_FAIL_PlatformError: return "platform error";
    case NVSDK_NGX_Result_FAIL_FeatureAlreadyExists: return "feature already exists";
    case NVSDK_NGX_Result_FAIL_FeatureNotFound: return "feature not found";
    case NVSDK_NGX_Result_FAIL_InvalidParameter: return "invalid parameter";
    case NVSDK_NGX_Result_FAIL_ScratchBufferTooSmall: return "scratch buffer too small";
    case NVSDK_NGX_Result_FAIL_NotInitialized: return "not initialized";
    case NVSDK_NGX_Result_FAIL_UnsupportedInputFormat: return "unsupported input format";
    case NVSDK_NGX_Result_FAIL_RWFlagMissing: return "read/write flag missing";
    case NVSDK_NGX_Result_FAIL_MissingInput: return "missing input";
    case NVSDK_NGX_Result_FAIL_UnableToInitializeFeature: return "unable to initialize feature";
    case NVSDK_NGX_Result_FAIL_OutOfDate: return "out of date (driver update needed)";
    case NVSDK_NGX_Result_FAIL_OutOfGPUMemory: return "out of GPU memory";
    case NVSDK_NGX_Result_FAIL_UnsupportedFormat: return "unsupported format";
    case NVSDK_NGX_Result_FAIL_UnableToWriteToAppDataPath: return "cannot write to the application data path";
    case NVSDK_NGX_Result_FAIL_UnsupportedParameter: return "unsupported parameter";
    case NVSDK_NGX_Result_FAIL_Denied: return "denied";
    case NVSDK_NGX_Result_FAIL_NotImplemented: return "not implemented";
    default: return "failure";
    }
}

void NVSDK_CONV ngxLog(const char* message, NVSDK_NGX_Logging_Level, NVSDK_NGX_Feature) {
    std::string text = message ? message : "";
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    LOG_DEBUG("dlss", "NGX: {}", text);
}

std::wstring executableDirectory() {
    wchar_t buffer[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    std::filesystem::path path(std::wstring(buffer, length));
    return path.parent_path().wstring();
}

struct DiscoveryInfo {
    std::wstring dataPath = std::filesystem::temp_directory_path().wstring();
    std::wstring exeDir = executableDirectory();
    wchar_t* paths[1] = {};
    NVSDK_NGX_FeatureCommonInfo common{};
    NVSDK_NGX_FeatureDiscoveryInfo info{};
    DiscoveryInfo() {
        paths[0] = exeDir.data();
        common.PathListInfo.Path = paths;
        common.PathListInfo.Length = 1;
        info.SDKVersion = NVSDK_NGX_Version_API;
        info.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
        info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
        info.Identifier.v.ProjectDesc.ProjectId = kProjectId;
        info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
        info.Identifier.v.ProjectDesc.EngineVersion = kEngineVersion;
        info.ApplicationDataPath = dataPath.c_str();
        info.FeatureInfo = &common;
    }
};

// Fault injection for testing the fallback (WERE_RR_FAULT=init | create | evaluate[:N]; N = the
// evaluation that fails, default 60). Never set in normal use.
struct FaultInjection {
    std::string stage;
    uint64_t evaluation = 60;
    FaultInjection() {
        char* value = nullptr;
        size_t length = 0;
        if (_dupenv_s(&value, &length, "WERE_RR_FAULT") == 0 && value) {
            stage = value;
            free(value);
            const size_t colon = stage.find(':');
            if (colon != std::string::npos) {
                evaluation = std::max<uint64_t>(1, std::strtoull(stage.c_str() + colon + 1, nullptr, 10));
                stage.resize(colon);
            }
            LOG_WARN("dlss", "WERE_RR_FAULT set: DLSS-RR will fail at stage '{}'{}", stage,
                     stage == "evaluate" ? std::format(" (evaluation {})", evaluation) : std::string());
        }
    }
};
const FaultInjection& fault() {
    static const FaultInjection instance;
    return instance;
}

NVSDK_NGX_Resource_VK resource(const Image& image, bool readWrite) {
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return NVSDK_NGX_Create_ImageView_Resource_VK(image.view, image.handle, range, image.format, image.extent.width,
                                                  image.extent.height, readWrite);
}

} // namespace

std::vector<std::string> RayReconstruction::requiredInstanceExtensions() {
    DiscoveryInfo discovery;
    uint32_t count = 0;
    VkExtensionProperties* properties = nullptr;
    const NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&discovery.info, &count, &properties);
    std::vector<std::string> names;
    if (NVSDK_NGX_FAILED(result)) {
        LOG_WARN("dlss", "NGX instance extension query failed: {}", resultString(result));
        return names;
    }
    for (uint32_t i = 0; i < count; ++i) names.emplace_back(properties[i].extensionName);
    return names;
}

std::vector<std::string> RayReconstruction::requiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice) {
    DiscoveryInfo discovery;
    uint32_t count = 0;
    VkExtensionProperties* properties = nullptr;
    const NVSDK_NGX_Result result =
        NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, physicalDevice, &discovery.info, &count, &properties);
    std::vector<std::string> names;
    if (NVSDK_NGX_FAILED(result)) {
        LOG_WARN("dlss", "NGX device extension query failed: {}", resultString(result));
        return names;
    }
    for (uint32_t i = 0; i < count; ++i) names.emplace_back(properties[i].extensionName);
    std::string list;
    for (const std::string& name : names) list += (list.empty() ? "" : ", ") + name;
    LOG_INFO("dlss", "DLSS Ray Reconstruction needs the device extensions: {}", list.empty() ? "(none)" : list);
    return names;
}

void RayReconstruction::init(VulkanContext& context, const std::filesystem::path& logDirectory) {
    m_context = &context;
    if (!context.rayTracingEnabled) {
        m_status = "needs hardware ray tracing (the path tracer)";
        return;
    }
    DiscoveryInfo discovery;
    std::error_code ec;
    std::filesystem::create_directories(logDirectory, ec);
    const std::wstring dataPath = logDirectory.wstring();
    discovery.common.LoggingInfo.LoggingCallback = ngxLog;
    discovery.common.LoggingInfo.MinimumLoggingLevel = NVSDK_NGX_LOGGING_LEVEL_ON;
    discovery.common.LoggingInfo.DisableOtherLoggingSinks = true; // only through the engine log (debug level)

    NVSDK_NGX_Result result = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, kEngineVersion, dataPath.c_str(), context.instance, context.physicalDevice,
        context.device, vkGetInstanceProcAddr, vkGetDeviceProcAddr, &discovery.common, NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(result)) {
        m_status = std::format("NGX initialization failed ({})", resultString(result));
        LOG_WARN("dlss", "DLSS Ray Reconstruction unavailable [stage: init]: {}; the custom denoiser will be used", m_status);
        return;
    }
    m_initialized = true;
    result = NVSDK_NGX_VULKAN_GetCapabilityParameters(&m_parameters);
    if (NVSDK_NGX_FAILED(result) || !m_parameters) {
        m_status = std::format("NGX capability query failed ({})", resultString(result));
        LOG_WARN("dlss", "DLSS Ray Reconstruction unavailable [stage: init]: {}; the custom denoiser will be used", m_status);
        return;
    }
    int supported = 0;
    int needsDriver = 0;
    NVSDK_NGX_Parameter_GetI(m_parameters, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &supported);
    NVSDK_NGX_Parameter_GetI(m_parameters, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needsDriver);
    if (needsDriver) {
        unsigned int major = 0, minor = 0;
        NVSDK_NGX_Parameter_GetUI(m_parameters, NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMajor, &major);
        NVSDK_NGX_Parameter_GetUI(m_parameters, NVSDK_NGX_Parameter_SuperSamplingDenoising_MinDriverVersionMinor, &minor);
        m_status = std::format("needs NVIDIA driver {}.{} or newer", major, minor);
        LOG_WARN("dlss", "DLSS Ray Reconstruction unavailable [stage: init]: {}; the custom denoiser will be used", m_status);
        return;
    }
    if (!supported) {
        int initResult = 0;
        NVSDK_NGX_Parameter_GetI(m_parameters, NVSDK_NGX_Parameter_SuperSamplingDenoising_FeatureInitResult, &initResult);
        m_status = std::format("not supported on this system ({}; is nvngx_dlssd.dll next to the executable?)",
                               resultString(static_cast<NVSDK_NGX_Result>(initResult)));
        LOG_WARN("dlss", "DLSS Ray Reconstruction unavailable [stage: init]: {}; the custom denoiser will be used", m_status);
        return;
    }
    if (fault().stage == "init") {
        m_status = "unavailable (WERE_RR_FAULT=init fault injection)";
        LOG_WARN("dlss", "DLSS Ray Reconstruction unavailable [stage: init]: {}; the custom denoiser will be used", m_status);
        return;
    }
    m_available = true;
    m_status = "available";
    LOG_INFO("dlss", "DLSS Ray Reconstruction available (NGX initialized, logs in '{}')", logDirectory.string());
}

void RayReconstruction::destroyFeature() {
    if (m_feature) NVSDK_NGX_VULKAN_ReleaseFeature(m_feature);
    m_feature = nullptr;
    m_featureBytes = 0;
}

void RayReconstruction::releaseResources() {
    if (!m_context) return;
    destroyFeature();
    for (Image* image : {&m_diffuseAlbedo, &m_specularAlbedo, &m_normalRoughness, &m_depth, &m_motion, &m_specularHitDistance})
        destroyImage(*m_context, *image);
    m_extent = {};
    m_targetExtent = {};
}

void RayReconstruction::shutdown() {
    if (!m_context) return;
    releaseResources();
    if (m_parameters) NVSDK_NGX_VULKAN_DestroyParameters(m_parameters);
    m_parameters = nullptr;
    if (m_initialized) NVSDK_NGX_VULKAN_Shutdown1(m_context->device);
    m_initialized = false;
    m_available = false;
    m_context = nullptr;
}

bool RayReconstruction::ensureResources(VkCommandBuffer cmd, VkExtent2D extent, VkExtent2D targetExtent, uint32_t preset) {
    SPZ_ASSERT(m_available);
    bool recreated = false;
    if (!allocated() || extent.width != m_extent.width || extent.height != m_extent.height ||
        targetExtent.width != m_targetExtent.width || targetExtent.height != m_targetExtent.height) {
        releaseResources();
        VulkanContext& context = *m_context;
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        const auto make = [&](VkFormat format, const char* name) {
            return createImage2D(context, extent.width, extent.height, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, name);
        };
        m_diffuseAlbedo = make(VK_FORMAT_R8G8B8A8_UNORM, "DLSS-RR Diffuse Albedo");
        m_specularAlbedo = make(VK_FORMAT_R8G8B8A8_UNORM, "DLSS-RR Specular Albedo");
        m_normalRoughness = make(VK_FORMAT_R16G16B16A16_SFLOAT, "DLSS-RR Normal Roughness");
        m_depth = make(VK_FORMAT_R32_SFLOAT, "DLSS-RR Linear Depth");
        m_motion = make(VK_FORMAT_R16G16_SFLOAT, "DLSS-RR Motion Vectors");
        m_specularHitDistance = make(VK_FORMAT_R16_SFLOAT, "DLSS-RR Specular Hit Distance");
        m_extent = extent;
        m_targetExtent = targetExtent;
        recreated = true;
    }
    if (m_feature && preset != m_preset) {
        destroyFeature(); // the caller has waited for the device to be idle
        recreated = true;
    }
    if (!m_feature) {
        const unsigned int presetValue = preset;
        for (const char* name : {NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance,
                                 NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraQuality})
            NVSDK_NGX_Parameter_SetUI(m_parameters, name, presetValue);
        NVSDK_NGX_DLSSD_Create_Params create{};
        create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
        create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_Linear;
        create.InWidth = extent.width;
        create.InHeight = extent.height;
        create.InTargetWidth = targetExtent.width;
        create.InTargetHeight = targetExtent.height;
        // The quality mode only selects which preset hint applies (all are set to the same value);
        // the actual ratio comes from InWidth / InTargetWidth.
        const float ratio = static_cast<float>(extent.width) / static_cast<float>(std::max(targetExtent.width, 1u));
        create.InPerfQualityValue = ratio > 0.99f   ? NVSDK_NGX_PerfQuality_Value_DLAA
                                    : ratio > 0.62f ? NVSDK_NGX_PerfQuality_Value_MaxQuality
                                    : ratio > 0.54f ? NVSDK_NGX_PerfQuality_Value_Balanced
                                    : ratio > 0.42f ? NVSDK_NGX_PerfQuality_Value_MaxPerf
                                                    : NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        // HDR input, motion vectors at render resolution, not jittered, depth not inverted.
        create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
        create.InEnableOutputSubrects = false;
        const auto createBegin = std::chrono::steady_clock::now();
        NVSDK_NGX_Result result =
            fault().stage == "create" ? NVSDK_NGX_Result_FAIL_UnableToInitializeFeature
                                      : NGX_VULKAN_CREATE_DLSSD_EXT1(m_context->device, cmd, 1, 1, &m_feature, m_parameters, &create);
        if (NVSDK_NGX_FAILED(result) || !m_feature) {
            if (NVSDK_NGX_SUCCEED(result)) result = NVSDK_NGX_Result_Fail; // success without a handle
            // A handle returned with a failure code is not trusted; release it (the device is idle).
            destroyFeature();
            m_status = std::format("feature creation failed ({}; NGX code 0x{:x}; {}x{}, preset {})", resultString(result),
                                   static_cast<unsigned int>(result), extent.width, extent.height, preset);
            LOG_ERROR("dlss", "DLSS Ray Reconstruction [stage: feature creation]: {}", m_status);
            throw RayReconstructionError("feature creation", "DLSS Ray Reconstruction " + m_status);
        }
        m_preset = preset;
        m_statsPending = true;
        LOG_INFO("dlss", "DLSS Ray Reconstruction feature created at {}x{} -> {}x{} ({}, preset {}; NGX code 0x{:x}; {:.1f} ms CPU; "
                 "guides {:.1f} MiB: diffuse/specular RGBA8, normal+roughness RGBA16F, depth R32F, motion RG16F, hit distance R16F)",
                 extent.width, extent.height, targetExtent.width, targetExtent.height,
                 extent.width == targetExtent.width ? "DLAA" : "upscaling",
                 preset == 0 ? std::string("driver default") : std::string(1, char('A' + preset - 1)),
                 static_cast<unsigned int>(result),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - createBegin).count(),
                 memoryBytes() / 1048576.0);
        recreated = true;
    }
    return recreated;
}

void RayReconstruction::record(VkCommandBuffer cmd, const EvalParams& params, prof::GpuProfiler& profiler) {
    if (!m_available || !m_feature)
        throw RayReconstructionError("evaluation precheck", "DLSS evaluation requested without an available feature");
    SPZ_ASSERT(params.color && params.output);
    // --- health monitor: GPU time of the last completed evaluation, 10 s summaries ------------
    {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (m_monitor.windowStart < 0.0) m_monitor.windowStart = now;
        for (const prof::GpuScopeResult& r : profiler.results()) {
            if (std::strcmp(r.name, "DLSS Ray Reconstruction") != 0 || r.ms <= 0.0f) continue;
            ++m_monitor.gpuSamples;
            m_monitor.gpuSumMs += r.ms;
            m_monitor.gpuMaxMs = std::max(m_monitor.gpuMaxMs, r.ms);
            // A slow evaluation is the only warning a GPU timeout inside NGX can give in advance.
            if (r.ms > 50.0f && now - m_monitor.lastSlowWarning > 5.0) {
                m_monitor.lastSlowWarning = now;
                LOG_WARN("dlss", "DLSS Ray Reconstruction took {:.1f} ms on the GPU (frame {}, {}x{}, preset {})", r.ms,
                         params.frameNumber, m_extent.width, m_extent.height, m_preset);
            }
            break;
        }
        if (now - m_monitor.windowStart >= 10.0) {
            LOG_INFO("dlss", "RR health: {} evaluations in {:.0f} s, GPU avg {:.2f} ms max {:.2f} ms ({} timed), NGX record CPU max "
                     "{:.2f} ms, {}x{} DLAA preset {}, feature {:.1f} MiB + guides {:.1f} MiB",
                     m_monitor.evaluations, now - m_monitor.windowStart,
                     m_monitor.gpuSamples ? m_monitor.gpuSumMs / m_monitor.gpuSamples : 0.0, m_monitor.gpuMaxMs,
                     m_monitor.gpuSamples, m_monitor.cpuMaxMs, m_extent.width, m_extent.height, m_preset,
                     m_featureBytes / 1048576.0, (memoryBytes() - m_featureBytes) / 1048576.0);
            m_monitor = Monitor{now, 0, 0.0, 0.0f, 0.0, 0, m_monitor.lastSlowWarning};
        }
    }
    prof::GpuZone zone(profiler, cmd, "DLSS Ray Reconstruction", kLabelRr);
    const VkPipelineStageFlags2 rayStage = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
    const VkPipelineStageFlags2 computeStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    std::optional<prof::GpuZone> diagnosticZone;
    if (m_context->gpuDiagnostics)
        diagnosticZone.emplace(profiler, cmd, "RR Input Transitions", kLabelRr);
    for (const Image* image : std::initializer_list<const Image*>{params.color, &m_diffuseAlbedo, &m_specularAlbedo, &m_normalRoughness, &m_depth, &m_motion,
                               &m_specularHitDistance})
        imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, rayStage,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, computeStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    // The output is rewritten entirely (DLSS-RR keeps its own history).
    imageBarrier(cmd, params.output->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, computeStage,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    diagnosticZone.reset(); // completed marker covers pre-NGX transitions and preceding work
    NVSDK_NGX_Resource_VK color = resource(*params.color, false);
    NVSDK_NGX_Resource_VK output = resource(*params.output, true);
    NVSDK_NGX_Resource_VK diffuse = resource(m_diffuseAlbedo, false);
    NVSDK_NGX_Resource_VK specular = resource(m_specularAlbedo, false);
    NVSDK_NGX_Resource_VK normals = resource(m_normalRoughness, false);
    NVSDK_NGX_Resource_VK depth = resource(m_depth, false);
    NVSDK_NGX_Resource_VK motion = resource(m_motion, false);
    NVSDK_NGX_Resource_VK hitDistance = resource(m_specularHitDistance, false);
    glm::mat4 worldToView = params.worldToView;
    glm::mat4 viewToClip = params.viewToClip;

    NVSDK_NGX_VK_DLSSD_Eval_Params eval{};
    eval.pInDiffuseAlbedo = &diffuse;
    eval.pInSpecularAlbedo = &specular;
    eval.pInNormals = &normals;
    eval.pInRoughness = &normals; // packed into the normals' alpha (InRoughnessMode = Packed)
    eval.pInColor = &color;
    eval.pInOutput = &output;
    eval.pInDepth = &depth;
    eval.pInMotionVectors = &motion;
    eval.InJitterOffsetX = params.jitter.x;
    eval.InJitterOffsetY = params.jitter.y;
    eval.InRenderSubrectDimensions = {m_extent.width, m_extent.height};
    eval.InReset = params.reset ? 1 : 0;
    eval.InMVScaleX = 1.0f;
    eval.InMVScaleY = 1.0f;
    eval.pInSpecularHitDistance = &hitDistance;
    // Row-major with row vectors = glm's column-major storage of the column-vector matrices.
    eval.pInWorldToViewMatrix = glm::value_ptr(worldToView);
    eval.pInViewToClipMatrix = glm::value_ptr(viewToClip);
    if (m_context->gpuDiagnostics) {
        LOG_INFO("gpu-diag", "CPU frame {} NGX evaluate enter cmd {} feature {} extent {}x{} preset {} reset {} jitter ({}, {}) MVscale (1,1) linearDepth packedRoughness DLAA",
                 params.frameNumber, reinterpret_cast<const void*>(cmd), reinterpret_cast<const void*>(m_feature),
                 m_extent.width, m_extent.height, m_preset, params.reset, params.jitter.x, params.jitter.y);
        for (const Image* image : std::initializer_list<const Image*>{params.color, params.output, &m_diffuseAlbedo, &m_specularAlbedo, &m_normalRoughness, &m_depth, &m_motion, &m_specularHitDistance})
            LOG_INFO("gpu-diag", "  resource image {} view {} format {} extent {}x{}",
                     reinterpret_cast<const void*>(image->handle), reinterpret_cast<const void*>(image->view),
                     static_cast<int>(image->format), image->extent.width, image->extent.height);
        core::logCommit();
        diagnosticZone.emplace(profiler, cmd, "RR NGX Commands", kLabelRr);
    }
    const auto evalBegin = std::chrono::steady_clock::now();
    ++m_evaluations;
    const NVSDK_NGX_Result result = fault().stage == "evaluate" && m_evaluations == fault().evaluation
                                        ? NVSDK_NGX_Result_FAIL_InvalidParameter
                                        : NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, m_feature, m_parameters, &eval);
    if (m_context->gpuDiagnostics) {
        diagnosticZone.reset();
        LOG_INFO("gpu-diag", "CPU frame {} NGX evaluate returned 0x{:x} ({}) in {:.3f} ms; commands recorded, GPU not completed",
                 params.frameNumber, static_cast<unsigned int>(result), resultString(result),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evalBegin).count());
        core::logCommit();
    }
    ++m_monitor.evaluations;
    m_monitor.cpuMaxMs =
        std::max(m_monitor.cpuMaxMs, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - evalBegin).count());
    if (m_statsPending && NVSDK_NGX_SUCCEED(result)) {
        // NGX reports the feature's memory once it has evaluated.
        unsigned long long bytes = 0;
        if (NVSDK_NGX_SUCCEED(NGX_DLSS_GET_STATS(m_parameters, &bytes)) && bytes > 0) {
            m_featureBytes = bytes;
            m_statsPending = false;
            LOG_INFO("dlss", "DLSS Ray Reconstruction: NGX reports {:.1f} MiB for the feature", bytes / 1048576.0);
        }
    }
    if (NVSDK_NGX_FAILED(result)) {
        m_status = std::format("evaluation failed ({}; NGX code 0x{:x}; evaluation {}, frame {})", resultString(result),
                               static_cast<unsigned int>(result), m_evaluations, params.frameNumber);
        LOG_ERROR("dlss", "DLSS Ray Reconstruction [stage: evaluation]: {}", m_status);
        // NGX may have recorded part of its dispatch: the renderer discards this command buffer
        // (never submitted) and re-records the frame with the custom denoiser.
        throw RayReconstructionError("evaluation", "DLSS Ray Reconstruction " + m_status);
    }
    if (m_context->gpuDiagnostics)
        diagnosticZone.emplace(profiler, cmd, "RR Output Transition", kLabelRr);
    imageBarrier(cmd, params.output->handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, computeStage,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

#else // !WERE_HAS_DLSS

std::vector<std::string> RayReconstruction::requiredInstanceExtensions() { return {}; }
std::vector<std::string> RayReconstruction::requiredDeviceExtensions(VkInstance, VkPhysicalDevice) { return {}; }
void RayReconstruction::init(VulkanContext& context, const std::filesystem::path&) {
    m_context = &context;
    m_status = "built without the NVIDIA DLSS SDK";
}
void RayReconstruction::destroyFeature() {}
void RayReconstruction::releaseResources() {}
void RayReconstruction::shutdown() { m_context = nullptr; }
bool RayReconstruction::ensureResources(VkCommandBuffer, VkExtent2D, VkExtent2D, uint32_t) { return false; }
void RayReconstruction::record(VkCommandBuffer, const EvalParams&, prof::GpuProfiler&) {
    throw std::runtime_error("DLSS evaluation requested in a build without the NVIDIA DLSS SDK");
}

#endif

void RayReconstruction::disable(const std::string& reason) {
    m_available = false;
    m_failed = true;
    m_status = "disabled after a failure: " + reason;
}

uint64_t RayReconstruction::memoryBytes() const {
    uint64_t bytes = m_featureBytes;
    for (const Image* image : {&m_diffuseAlbedo, &m_specularAlbedo, &m_normalRoughness, &m_depth, &m_motion, &m_specularHitDistance})
        bytes += image->sizeBytes;
    return bytes;
}

} // namespace gfx
