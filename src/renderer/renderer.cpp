#include "renderer/renderer.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/hang_watchdog.h"
#include "core/window.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_draw.h"
#include "debug/debug_markers.h"
#include "renderer/light_sampling.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"
#include "scene/scene.h"
#include "weather/weather_system.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

#include <glm/gtc/packing.hpp>

namespace gfx {

namespace {

// Mirrors 'FrameData' in shaders/common.glsl (std140).
struct FrameUniforms {
    glm::mat4 view;
    glm::mat4 proj;
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::vec4 cameraPosition;
    glm::vec4 sunDirection;
    glm::vec4 sunColor;
    glm::vec4 ambientSky;
    glm::vec4 ambientGround;
    uint32_t debugView;
    uint32_t lightCount;
    uint32_t flags;
    float exposure;
    glm::mat4 cascadeViewProj[kMaxShadowCascades];
    glm::vec4 cascadeSplits;
    glm::vec4 cascadeTexelWorld;
    glm::vec4 shadowParams;
    glm::vec4 environmentParams;
    glm::vec4 rtParams;
    glm::vec4 pomParams;
    glm::vec4 pomParams2;
    glm::vec4 secondLightDirection; // weather: the non-key celestial light (unshadowed), rgb irradiance in secondLightColor
    glm::vec4 secondLightColor;
    glm::mat4 prevViewProj; // motion vectors: last frame's viewProj (this frame's after a history reset)
    struct {
        glm::vec4 positionRange;
        glm::vec4 color;
    } lights[kMaxPointLights];
};
static_assert(sizeof(FrameUniforms) == 4 * 64 + 5 * 16 + 16 + kMaxShadowCascades * 64 + 9 * 16 + 64 + kMaxPointLights * 32);

constexpr uint32_t kFrameFlagVertexColors = 1u;
constexpr uint32_t kFrameFlagShadows = 2u;
constexpr uint32_t kFrameFlagEnvironmentLighting = 4u;
constexpr uint32_t kFrameFlagRtShadows = 8u;
constexpr uint32_t kFrameFlagShadowCompare = 16u;
constexpr uint32_t kFrameFlagPom = 32u;
constexpr uint32_t kFrameFlagPomSelfShadow = 64u;
constexpr uint32_t kFrameFlagDeferredAmbient = 128u; // FRAME_FLAG_DEFERRED_AMBIENT
constexpr uint32_t kSceneDrawDeferAmbient = 1u;      // SCENE_DRAW_DEFER_AMBIENT

constexpr uint32_t kGeometrySetBindings = 6;

constexpr VkShaderStageFlags kRayStages = VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                                          VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR;

// Push constants of the scene pipeline layout (mirrors 'PushConstants' in common.glsl).
struct ScenePush {
    uint32_t drawIndex;
    uint32_t cascadeIndex;
};
constexpr VkShaderStageFlags kScenePushStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

const glm::vec4 kLabelFrame{0.55f, 0.55f, 0.55f, 1.0f};
const glm::vec4 kLabelScene{0.25f, 0.65f, 0.95f, 1.0f};
const glm::vec4 kLabelTransparent{0.55f, 0.45f, 0.95f, 1.0f};
const glm::vec4 kLabelSky{0.45f, 0.75f, 0.95f, 1.0f};
const glm::vec4 kLabelPost{0.35f, 0.85f, 0.55f, 1.0f};
const glm::vec4 kLabelUtility{0.95f, 0.75f, 0.25f, 1.0f};

VkFormat pickDepthFormat(VulkanContext& context) {
    for (const VkFormat format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32}) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(context.physicalDevice, format, &props);
        if (props.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) return format;
    }
    SPZ_FATAL("No supported depth attachment format");
}

// How the tone mapping pass treats the rasterizer's HDR target for a given debug view.
uint32_t tonemapMode(DebugView view) {
    switch (view) {
    case DebugView::Lit:
    case DebugView::Lighting:
    case DebugView::PtSamples: // path tracer only: the rasterizer renders lit
    case DebugView::DirectLighting:
    case DebugView::IndirectLighting:
    case DebugView::InstanceId:
    case DebugView::DenoiseRaw:
    case DebugView::DenoiseTemporal:
    case DebugView::DenoiseVariance:
    case DebugView::DenoiseHistory:
    case DebugView::SsilvbIndirect: // stage 2 radiance views (tone mapped)
    case DebugView::SsrReflection:
    case DebugView::IndirectDiffuse:
    case DebugView::IndirectSpecular: return 0;
    case DebugView::Overdraw: return 2;
    default: return 1;
    }
}

// FNV-1a over raw bytes: cheap change detection for the path tracer's accumulation.
struct StateHash {
    uint64_t value = 14695981039346656037ull;
    template <typename T>
    StateHash& add(const T& item) {
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&item);
        for (size_t i = 0; i < sizeof(T); ++i) value = (value ^ bytes[i]) * 1099511628211ull;
        return *this;
    }
};

} // namespace

const char* debugViewName(DebugView view) {
    switch (view) {
    case DebugView::Lit: return "lit";
    case DebugView::Albedo: return "albedo";
    case DebugView::Normal: return "normal (mapped)";
    case DebugView::GeometryNormal: return "normal (geometry)";
    case DebugView::Roughness: return "roughness";
    case DebugView::Metallic: return "metallic";
    case DebugView::UV: return "uv";
    case DebugView::Lighting: return "lighting only";
    case DebugView::Occlusion: return "occlusion";
    case DebugView::Emissive: return "emissive";
    case DebugView::ShadowCascades: return "shadow cascades";
    case DebugView::ShadowFactor: return "sun visibility";
    case DebugView::MipLevel: return "texture mip level";
    case DebugView::LightCount: return "point light influence";
    case DebugView::Overdraw: return "overdraw";
    case DebugView::RtShadow: return "ray-traced sun visibility";
    case DebugView::ShadowDifference: return "shadow map vs ray traced";
    case DebugView::RayCount: return "ray count";
    case DebugView::PtSamples: return "path tracer sample count";
    case DebugView::PomHeight: return "parallax height";
    case DebugView::PomDisplacement: return "parallax UV displacement";
    case DebugView::DenoiseRaw: return "path tracer raw samples";
    case DebugView::DenoiseTemporal: return "path tracer temporal accumulation";
    case DebugView::DenoiseVariance: return "denoiser variance";
    case DebugView::DenoiseHistory: return "denoiser history length";
    case DebugView::MotionVectors: return "motion vectors";
    case DebugView::Depth: return "depth";
    case DebugView::DirectLighting: return "direct lighting";
    case DebugView::IndirectLighting: return "indirect lighting";
    case DebugView::InstanceId: return "acceleration structure instances";
    case DebugView::GBufferNormal: return "G-buffer: normal";
    case DebugView::GBufferRoughness: return "G-buffer: roughness";
    case DebugView::GBufferBaseColor: return "G-buffer: base colour";
    case DebugView::GBufferMetallic: return "G-buffer: metallic";
    case DebugView::GBufferOcclusion: return "G-buffer: occlusion";
    case DebugView::HiZMin: return "Hi-Z: nearest depth";
    case DebugView::HiZMax: return "Hi-Z: farthest depth";
    case DebugView::HiZPrevious: return "Hi-Z: previous frame";
    case DebugView::SsilvbIndirect: return "SSILVB: near-field indirect diffuse";
    case DebugView::SsilvbVisibility: return "SSILVB: sky visibility (directional AO)";
    case DebugView::SsilvbBentNormal: return "SSILVB: bent normal";
    case DebugView::SsrReflection: return "SSR: reflections";
    case DebugView::SsrConfidence: return "SSR: confidence";
    case DebugView::IndirectDiffuse: return "indirect diffuse (resolved)";
    case DebugView::IndirectSpecular: return "indirect specular (resolved)";
    default: return "?";
    }
}

bool debugViewSupported(DebugView view, bool pathTraced) {
    switch (view) {
    // Both renderers.
    case DebugView::Lit:
    case DebugView::Albedo:
    case DebugView::Normal:
    case DebugView::GeometryNormal:
    case DebugView::Roughness:
    case DebugView::Metallic:
    case DebugView::Emissive:
    case DebugView::RayCount:
    case DebugView::MotionVectors: // rasterizer: from the G-buffer
    case DebugView::Depth: return true;
    // Path tracer only.
    case DebugView::PtSamples:
    case DebugView::DenoiseRaw:
    case DebugView::DenoiseTemporal:
    case DebugView::DenoiseVariance:
    case DebugView::DenoiseHistory:
    case DebugView::DirectLighting:
    case DebugView::IndirectLighting:
    case DebugView::InstanceId: return pathTraced;
    // Rasterizer only (shadow maps, parallax mapping, texture sampling and shading internals).
    default: return !pathTraced;
    }
}

const char* lightSamplingName(LightSampling strategy) {
    switch (strategy) {
    case LightSampling::Uniform: return "uniform";
    case LightSampling::Power: return "power-weighted";
    default: return "?";
    }
}

const char* denoiserQualityName(DenoiserQuality quality) {
    switch (quality) {
    case DenoiserQuality::Low: return "Low";
    case DenoiserQuality::Medium: return "Medium";
    case DenoiserQuality::High: return "High";
    case DenoiserQuality::Custom: return "Custom";
    default: return "?";
    }
}

const char* denoiserBackendName(DenoiserBackend backend) {
    switch (backend) {
    case DenoiserBackend::Custom: return "Custom (SVGF-style, all GPUs)";
    case DenoiserBackend::DlssRayReconstruction: return "DLSS Ray Reconstruction (NVIDIA RTX)";
    default: return "?";
    }
}

void applyDenoiserQuality(DenoiserSettings& settings, DenoiserQuality quality) {
    settings.quality = quality;
    switch (quality) {
    case DenoiserQuality::Low: settings.iterations = 3; settings.wideKernel = false; break;    // taps up to 4 px apart
    case DenoiserQuality::Medium: settings.iterations = 5; settings.wideKernel = false; break; // up to 16 px
    case DenoiserQuality::High: settings.iterations = 5; settings.wideKernel = true; break;   // 5x5, up to 16 px
    default: break;
    }
}

const char* renderModeName(RenderMode mode) {
    switch (mode) {
    case RenderMode::PathTraced: return "path tracing";
    case RenderMode::Hybrid: return "hybrid (in development)";
    default: return "rasterization";
    }
}

// Which G-buffer debug pass a debug view needs in the rasterizer (none for the forward views).
static RasterGBuffer::DebugMode gbufferDebugMode(DebugView view) {
    using M = RasterGBuffer::DebugMode;
    switch (view) {
    case DebugView::GBufferNormal: return M::Normal;
    case DebugView::GBufferRoughness: return M::Roughness;
    case DebugView::GBufferBaseColor: return M::BaseColor;
    case DebugView::GBufferMetallic: return M::Metallic;
    case DebugView::GBufferOcclusion: return M::Occlusion;
    case DebugView::MotionVectors: return M::Motion;
    case DebugView::HiZMin: return M::HiZMin;
    case DebugView::HiZMax: return M::HiZMax;
    case DebugView::HiZPrevious: return M::HiZPrevious;
    default: return M::None;
    }
}

// Which stage 2 debug output a debug view needs (hybrid mode only).
static ScreenSpaceLighting::DebugMode sslDebugMode(DebugView view) {
    using M = ScreenSpaceLighting::DebugMode;
    switch (view) {
    case DebugView::SsilvbIndirect: return M::Gi;
    case DebugView::SsilvbVisibility: return M::Visibility;
    case DebugView::SsilvbBentNormal: return M::BentNormal;
    case DebugView::SsrReflection: return M::Ssr;
    case DebugView::SsrConfidence: return M::SsrConfidence;
    case DebugView::IndirectDiffuse: return M::Diffuse;
    case DebugView::IndirectSpecular: return M::Specular;
    default: return M::None;
    }
}

const char* shadowTechniqueName(ShadowTechnique technique) {
    switch (technique) {
    case ShadowTechnique::ShadowMaps: return "cascaded shadow maps";
    case ShadowTechnique::RayTraced: return "ray traced";
    case ShadowTechnique::Compare: return "split-screen comparison";
    default: return "?";
    }
}

const char* parallaxPresetName(ParallaxPreset preset) {
    switch (preset) {
    case ParallaxPreset::Low: return "Low";
    case ParallaxPreset::Medium: return "Medium";
    case ParallaxPreset::High: return "High";
    case ParallaxPreset::Ultra: return "Ultra";
    case ParallaxPreset::Custom: return "Custom";
    default: return "?";
    }
}

void applyParallaxPreset(ParallaxSettings& settings, ParallaxPreset preset) {
    settings.preset = preset;
    switch (preset) {
    case ParallaxPreset::Low: settings.minLayers = 4; settings.maxLayers = 16; break;
    case ParallaxPreset::Medium: settings.minLayers = 8; settings.maxLayers = 32; break;
    case ParallaxPreset::High: settings.minLayers = 16; settings.maxLayers = 64; break;
    case ParallaxPreset::Ultra: settings.minLayers = 32; settings.maxLayers = 128; break;
    default: break;
    }
}

const char* tonemapperName(Tonemapper tonemapper) {
    switch (tonemapper) {
    case Tonemapper::Aces: return "ACES (fitted)";
    case Tonemapper::Reinhard: return "Reinhard";
    case Tonemapper::Clamp: return "clamp (none)";
    case Tonemapper::AcesHill: return "ACES (Hill, filmic highlights)";
    case Tonemapper::Agx: return "AgX (film-like)";
    default: return "?";
    }
}

Renderer::Renderer(VulkanContext& context, core::Window& window, const std::filesystem::path& shaderDirectory,
                   const dbg::DebugFont& debugFont, bool vsync, const RtGuardOptions& rtGuard)
    : m_context(context), m_window(window), m_shaderDirectory(shaderDirectory), m_vsync(vsync) {
    try {
        m_depthFormat = pickDepthFormat(context);
        // Weather first: its descriptor set layout is set 4 of the path tracing pipeline and set 3 of
        // the rasterizer's weather shading pipelines.
        m_weather.init(context, shaderDirectory);
        // Fire too: its set is set 5 of the path tracing pipeline.
        m_fire.init(context, shaderDirectory);
        createDescriptors();
        // Optional: without it the image goes to the tone mapper as it is.
        try {
            m_optics.init(context, shaderDirectory, m_frameSetLayout, m_sceneSetLayout, m_geometrySetLayout);
        } catch (const std::exception& e) {
            LOG_ERROR("renderer", "Camera optics (bloom, lens flare) unavailable: {}", e.what());
        }
        try {
            m_volumetrics.init(context, shaderDirectory, m_frameSetLayout, m_sceneSetLayout, m_geometrySetLayout, m_weather.setLayout());
        } catch (const std::exception& e) {
            LOG_ERROR("renderer", "Volumetric lighting unavailable: {}", e.what());
        }
        createFrames();
        createPipelines();
        m_gpuProfiler.init(context, kFramesInFlight);
        m_breadcrumbs.init(context, kFramesInFlight);
        if (m_breadcrumbs.enabled()) {
            m_gpuProfiler.setBreadcrumbs(&m_breadcrumbs);
            setGpuHangDiagnostics([this] { return m_breadcrumbs.report(); });
        }
        m_shadows.init(context, shaderDirectory, m_pipelineLayout, ShadowSettings{}.resolution);
        m_environment.init(context, shaderDirectory);
        // The path tracing pipeline layout has six descriptor sets (Vulkan guarantees only four).
        if (context.rayTracingEnabled && context.properties.limits.maxBoundDescriptorSets < 6)
            LOG_ERROR("renderer", "Path tracing disabled: the device binds only {} descriptor sets (6 needed)",
                      context.properties.limits.maxBoundDescriptorSets);
        else if (context.rayTracingEnabled) {
            // Path tracing is optional: a failure to create it (a pipeline the driver rejects) leaves
            // the engine running with the rasterizer and ray-query shadows, and says so. A driver
            // compile that crashes the process is handled by the compile guard (rt_compile_guard.h).
            core::watchdogStage("startup: path tracer");
            try {
                m_pathTracer.init(context, shaderDirectory, m_frameSetLayout, m_sceneSetLayout, m_geometrySetLayout,
                                  m_weather.setLayout(), m_fire.setLayout(), rtGuard);
            } catch (const std::exception& e) {
                LOG_ERROR("renderer", "Path tracing unavailable: {}. Continuing with the rasterizer.", e.what());
                VK_CHECK(vkDeviceWaitIdle(context.device));
                m_pathTracer.shutdown();
            }
        }
        m_gbuffer.init(context, shaderDirectory);
        // Stage 2 is optional: without it Hybrid renders like Raster (forward ambient).
        try {
            m_ssl.init(context, shaderDirectory, m_frameSetLayout, m_weather.setLayout());
        } catch (const std::exception& e) {
            LOG_ERROR("renderer", "Screen-space lighting unavailable: {}", e.what());
            VK_CHECK(vkDeviceWaitIdle(context.device));
            m_ssl.shutdown();
        }
        core::watchdogStage("startup: swapchain");
        createSwapchainResources();
        if (m_pathTracer.available()) m_pathTracer.resize(m_swapchain.extent, m_hdr);
        m_post.init(context, shaderDirectory, m_swapchain.format, m_depthFormat);
        m_post.setInputs(m_hdr.view, m_ldr.view, m_shadows.arrayView(), m_shadows.depthSampler());
        if (m_optics.available()) m_post.setOpticsInput(m_optics.outputView());
        m_debugRenderer.init(context, shaderDirectory, m_swapchain.format, m_depthFormat, debugFont, kFramesInFlight);
        writeFrameDescriptors();
        LOG_INFO("renderer", "Shading models: legacy Blinn-Phong, PBR (pbr_brdf.glsl) {}",
                 kPbrAvailable ? "available" : "disabled - PBR_BRDF_IMPLEMENTED is 0 in shaders/pbr_brdf.glsl");
        if (!context.rayTracingEnabled)
            LOG_INFO("renderer", "Ray-traced shadows and path tracing: unavailable ({})", context.rayTracingStatus);
        else
            LOG_INFO("renderer", "Ray-traced shadows: available; path tracing: {}{}",
                     m_pathTracer.available() ? (m_pathTracer.shaderExecutionReordering() ? "available (with SER)" : "available (without SER)")
                                              : "UNAVAILABLE",
                     m_pathTracer.compatNote().empty() ? "" : " - " + m_pathTracer.compatNote());
    } catch (...) {
        destroy();
        throw;
    }
}

Renderer::~Renderer() { destroy(); }

void Renderer::destroyScenePipelines() {
    const auto destroy = [&](VkPipeline& pipeline) {
        if (pipeline) vkDestroyPipeline(m_context.device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    };
    for (MeshPipelines& mesh : m_meshPipelines) {
        destroy(mesh.opaque);
        destroy(mesh.blend);
        destroy(mesh.wireframe);
        destroy(mesh.pbrOpaque);
        destroy(mesh.pbrBlend);
        destroy(mesh.pbrOpaqueWx);
        destroy(mesh.pbrBlendWx);
    }
    destroy(m_skyPipeline);
    destroy(m_overdrawPipeline);
}

void Renderer::destroy() {
    VkDevice device = m_context.device;
    if (!device) return;
    waitIdleForShutdown(device, "vkDeviceWaitIdle (renderer shutdown)");

    m_debugRenderer.shutdown();
    m_post.shutdown();
    m_volumetrics.shutdown();
    m_optics.shutdown();
    m_pathTracer.shutdown();
    m_ssl.shutdown();
    m_gbuffer.shutdown();
    m_fire.shutdown();
    m_weather.shutdown();
    m_accel.destroy(m_context);
    destroyBuffer(m_context, m_emissiveTriangleBuffer);
    destroyBuffer(m_context, m_emissiveAliasBuffer);
    m_environment.shutdown();
    m_shadows.shutdown();
    setGpuHangDiagnostics({});
    m_gpuProfiler.setBreadcrumbs(nullptr);
    m_breadcrumbs.shutdown();
    m_gpuProfiler.shutdown();
    m_scene.destroy(m_context);
    destroyBuffer(m_context, m_screenshotBuffer);
    destroyBuffer(m_context, m_hdrReadbackBuffer);

    destroyScenePipelines();
    if (m_pipelineLayout) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_weatherPipelineLayout) vkDestroyPipelineLayout(device, m_weatherPipelineLayout, nullptr);
    if (m_emptySetLayout) vkDestroyDescriptorSetLayout(device, m_emptySetLayout, nullptr);
    m_weatherPipelineLayout = VK_NULL_HANDLE;
    m_emptySetLayout = VK_NULL_HANDLE;
    if (m_descriptorPool) vkDestroyDescriptorPool(device, m_descriptorPool, nullptr);
    if (m_frameSetLayout) vkDestroyDescriptorSetLayout(device, m_frameSetLayout, nullptr);
    if (m_sceneSetLayout) vkDestroyDescriptorSetLayout(device, m_sceneSetLayout, nullptr);
    if (m_geometrySetLayout) vkDestroyDescriptorSetLayout(device, m_geometrySetLayout, nullptr);
    m_geometrySetLayout = VK_NULL_HANDLE;
    m_geometrySet = VK_NULL_HANDLE;
    m_pipelineLayout = VK_NULL_HANDLE;
    m_descriptorPool = VK_NULL_HANDLE;
    m_frameSetLayout = VK_NULL_HANDLE;
    m_sceneSetLayout = VK_NULL_HANDLE;
    m_sceneSet = VK_NULL_HANDLE;

    for (Frame& frame : m_frames) {
        destroyBuffer(m_context, frame.uniforms);
        if (frame.imageAvailable) vkDestroySemaphore(device, frame.imageAvailable, nullptr);
        if (frame.inFlight) vkDestroyFence(device, frame.inFlight, nullptr);
        if (frame.commandPool) vkDestroyCommandPool(device, frame.commandPool, nullptr);
        frame = {};
    }

    destroySwapchainResources();
    m_swapchain.destroy(m_context);
}

// ---------------------------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------------------------

void Renderer::createSwapchainResources() {
    const glm::ivec2 size = m_window.framebufferSize();
    m_swapchain.create(m_context, static_cast<uint32_t>(size.x), static_cast<uint32_t>(size.y), m_vsync);
    const uint32_t width = m_swapchain.extent.width;
    const uint32_t height = m_swapchain.extent.height;

    // Sampled: the weather composite reads it in raster mode (aerial perspective, rain occlusion).
    m_depth = createImage2D(m_context, width, height, m_depthFormat,
                            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, 1,
                            "Depth Buffer");
    // Compute writes the HDR target: the path tracer's accumulation pass, the denoiser's TAA copy
    // and the weather composite (both renderers).
    m_hdr = createImage2D(m_context, width, height, kHdrFormat,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, 1, "HDR Scene Colour");
    m_ldr = createImage2D(m_context, width, height, PostProcess::kLdrFormat,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                          "Tonemapped Colour (FXAA input)");
    // Post passes sample these; start them out in a sampleable layout.
    m_context.immediateSubmit([&](VkCommandBuffer cmd) {
        for (const Image* image : {&m_hdr, &m_ldr})
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });

    m_weather.resize(m_swapchain.extent, m_hdr, m_depth);
    m_fire.resize(m_swapchain.extent, m_hdr, m_depth);
    m_optics.resize(m_swapchain.extent, m_hdr, m_depth);
    m_volumetrics.resize(m_swapchain.extent, m_hdr, m_depth);
    m_gbuffer.resize(m_swapchain.extent, m_depth, m_hdr);
    if (m_ssl.ready()) m_ssl.resize(m_swapchain.extent, m_depth, m_hdr, m_gbuffer);

    m_renderFinished.resize(m_swapchain.images.size(), VK_NULL_HANDLE);
    for (size_t i = 0; i < m_renderFinished.size(); ++i) {
        VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(m_context.device, &info, nullptr, &m_renderFinished[i]));
        dbg::setObjectName(VK_OBJECT_TYPE_SEMAPHORE, m_renderFinished[i], std::format("Render Finished {}", i));
    }
}

void Renderer::destroySwapchainResources() {
    destroyImage(m_context, m_depth);
    destroyImage(m_context, m_hdr);
    destroyImage(m_context, m_ldr);
    for (VkSemaphore semaphore : m_renderFinished)
        if (semaphore) vkDestroySemaphore(m_context.device, semaphore, nullptr);
    m_renderFinished.clear();
}

void Renderer::recreateSwapchain() {
    VK_CHECK(vkDeviceWaitIdle(m_context.device));
    const VkFormat oldFormat = m_swapchain.format;
    destroySwapchainResources();
    createSwapchainResources();
    m_post.setInputs(m_hdr.view, m_ldr.view, m_shadows.arrayView(), m_shadows.depthSampler());
    if (m_optics.available()) m_post.setOpticsInput(m_optics.outputView());
    // New accumulation images for the new size; accumulation restarts.
    if (m_pathTracer.available()) m_pathTracer.resize(m_swapchain.extent, m_hdr);
    m_swapchainDirty = false;

    if (m_swapchain.format != oldFormat) {
        // Only the passes that write the swapchain bake in its format.
        m_post.recreatePipelines(m_swapchain.format);
        m_debugRenderer.recreatePipelines(m_swapchain.format, m_depthFormat);
    }
}

void Renderer::setVsync(bool vsync) {
    if (vsync == m_vsync) return;
    m_vsync = vsync;
    m_swapchainDirty = true;
}

void Renderer::createDescriptors() {
    VkDevice device = m_context.device;
    const VkPhysicalDeviceLimits& limits = m_context.properties.limits;
    const uint32_t maxTextures = std::min({kMaxBindlessTextures, limits.maxPerStageDescriptorSamplers,
                                           limits.maxPerStageDescriptorSampledImages,
                                           limits.maxDescriptorSetSampledImages, limits.maxDescriptorSetSamplers});

    // The path tracing pipeline shares these sets, so with ray tracing every binding is also
    // visible to the ray tracing stages.
    const bool rayTracing = m_context.rayTracingEnabled;
    const VkShaderStageFlags rayStages = rayTracing ? kRayStages : VkShaderStageFlags(0);

    // Set 0: per-frame data - uniforms, shadow map, environment lighting, and (with ray tracing)
    // the scene's top-level acceleration structure.
    {
        VkDescriptorSetLayoutBinding bindings[7]{};
        VkDescriptorBindingFlags bindingFlags[7]{};
        // Compute: the hybrid indirect resolve (screen_space_lighting.cpp) reads the frame uniforms
        // and the environment maps.
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rayStages,
                       nullptr};
        for (uint32_t i = 1; i < 6; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rayStages, nullptr};
        bindings[6] = {6, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
                       VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr};
        // No acceleration structure exists until a scene is set.
        bindingFlags[6] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
        VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        flagsInfo.bindingCount = rayTracing ? 7u : 6u;
        flagsInfo.pBindingFlags = bindingFlags;
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.pNext = &flagsInfo;
        info.bindingCount = rayTracing ? 7u : 6u;
        info.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_frameSetLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_frameSetLayout, "Frame Set Layout");
    }

    // Set 1: scene data - materials, per-draw data and the bindless texture array.
    {
        VkDescriptorSetLayoutBinding bindings[3]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[0].descriptorCount = 1;
        // Compute: the lens flare's sun test alpha-tests what its rays hit (camera_optics.h).
        bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rayStages;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | rayStages;
        bindings[2].binding = 2;
        bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[2].descriptorCount = maxTextures;
        bindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rayStages;

        const VkDescriptorBindingFlags flags[3] = {
            0, 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT};
        VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        flagsInfo.bindingCount = 3;
        flagsInfo.pBindingFlags = flags;

        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.pNext = &flagsInfo;
        info.bindingCount = 3;
        info.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_sceneSetLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_sceneSetLayout, "Scene Set Layout");
    }

    // Set 2 (ray tracing only): the geometry ray queries and hit shaders read - vertex buffer,
    // index buffer and the geometry table (see shaders/rt_scene.glsl) - and the path tracer's
    // light sampling tables: emissive triangles, their alias table, the environment's alias
    // table (shaders/pt_lights.glsl).
    if (rayTracing) {
        VkDescriptorSetLayoutBinding bindings[kGeometrySetBindings]{};
        for (uint32_t i = 0; i < 3; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT | rayStages, nullptr};
        for (uint32_t i = 3; i < kGeometrySetBindings; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR, nullptr};
        VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        info.bindingCount = kGeometrySetBindings;
        info.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &info, nullptr, &m_geometrySetLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_geometrySetLayout, "RT Geometry Set Layout");
    }

    const VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFramesInFlight},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 + kGeometrySetBindings},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, maxTextures + 5 * kFramesInFlight},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, kFramesInFlight}, // only with ray tracing
    };
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = kFramesInFlight + 2;
    poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes)) - (rayTracing ? 0u : 1u);
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_descriptorPool));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_POOL, m_descriptorPool, "Renderer Descriptor Pool");

    const VkDescriptorSetLayout layouts[3] = {m_frameSetLayout, m_sceneSetLayout, m_geometrySetLayout};
    VkPushConstantRange pushRange{kScenePushStages, 0, sizeof(ScenePush)};
    VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layoutInfo.setLayoutCount = rayTracing ? 3u : 2u;
    layoutInfo.pSetLayouts = layouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_pipelineLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, "Scene Pipeline Layout");

    // Weather shading of the rasterizer (mesh_pbr*_wx.frag): the scene layout plus the weather set
    // as set 3. Sets 0-2 are identical to the scene layout (and the push constants), so sets bound
    // with either layout stay valid for both. Without ray tracing set 2 is an empty placeholder.
    if (m_weather.setLayout()) {
        if (!rayTracing) {
            VkDescriptorSetLayoutCreateInfo emptyInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            VK_CHECK(vkCreateDescriptorSetLayout(device, &emptyInfo, nullptr, &m_emptySetLayout));
        }
        const VkDescriptorSetLayout weatherLayouts[4] = {m_frameSetLayout, m_sceneSetLayout,
                                                         rayTracing ? m_geometrySetLayout : m_emptySetLayout, m_weather.setLayout()};
        layoutInfo.setLayoutCount = 4;
        layoutInfo.pSetLayouts = weatherLayouts;
        VK_CHECK(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &m_weatherPipelineLayout));
        dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_weatherPipelineLayout, "Scene Pipeline Layout (weather)");
    }
}

void Renderer::createFrames() {
    VkDevice device = m_context.device;
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        Frame& frame = m_frames[i];

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = m_context.graphicsQueueFamily;
        VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &frame.commandPool));

        VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocInfo.commandPool = frame.commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &frame.commandBuffer));

        VkSemaphoreCreateInfo semaphoreInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VK_CHECK(vkCreateSemaphore(device, &semaphoreInfo, nullptr, &frame.imageAvailable));

        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT; // the first wait must not block
        VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &frame.inFlight));

        frame.uniforms = createBuffer(m_context, sizeof(FrameUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      BufferMemory::CpuToGpu, std::format("Frame Uniforms {}", i));

        VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        setInfo.descriptorPool = m_descriptorPool;
        setInfo.descriptorSetCount = 1;
        setInfo.pSetLayouts = &m_frameSetLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, &frame.frameSet));

        const VkDescriptorBufferInfo bufferInfo{frame.uniforms.handle, 0, sizeof(FrameUniforms)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = frame.frameSet;
        write.dstBinding = 0;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        write.pBufferInfo = &bufferInfo;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        dbg::setObjectName(VK_OBJECT_TYPE_COMMAND_POOL, frame.commandPool, std::format("Frame {} Command Pool", i));
        dbg::setObjectName(VK_OBJECT_TYPE_COMMAND_BUFFER, frame.commandBuffer, std::format("Frame {} Commands", i));
        dbg::setObjectName(VK_OBJECT_TYPE_SEMAPHORE, frame.imageAvailable, std::format("Frame {} Image Available", i));
        dbg::setObjectName(VK_OBJECT_TYPE_FENCE, frame.inFlight, std::format("Frame {} In Flight", i));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, frame.frameSet, std::format("Frame {} Set", i));
    }
}

// Shadow map, environment and acceleration structure bindings of every frame set. The device
// must be idle.
void Renderer::writeFrameDescriptors() {
    const VkDescriptorImageInfo images[5] = {
        {m_shadows.compareSampler(), m_shadows.arrayView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {m_environment.cubeSampler(), m_environment.irradianceView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {m_environment.cubeSampler(), m_environment.prefilteredView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {m_environment.lutSampler(), m_environment.brdfLutView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {m_environment.cubeSampler(), m_environment.environmentView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
    };
    const VkAccelerationStructureKHR tlas = m_accel.tlas();
    VkWriteDescriptorSetAccelerationStructureKHR tlasInfo{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    tlasInfo.accelerationStructureCount = 1;
    tlasInfo.pAccelerationStructures = &tlas;

    std::vector<VkWriteDescriptorSet> writes;
    for (const Frame& frame : m_frames) {
        if (m_accel.valid()) {
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.pNext = &tlasInfo;
            write.dstSet = frame.frameSet;
            write.dstBinding = 6;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writes.push_back(write);
        }
        for (uint32_t i = 0; i < 5; ++i) {
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstSet = frame.frameSet;
            write.dstBinding = i + 1;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            write.pImageInfo = &images[i];
            writes.push_back(write);
        }
    }
    vkUpdateDescriptorSets(m_context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void Renderer::createPipelines() {
    std::vector<VkShaderModule> modules;
    const auto load = [&](const char* name) {
        modules.push_back(loadShaderModule(m_context, m_shaderDirectory / name));
        return modules.back();
    };
    const auto cleanup = [&] {
        for (VkShaderModule shader : modules) vkDestroyShaderModule(m_context.device, shader, nullptr);
    };
    try {
        const VkShaderModule meshVert = load("mesh.vert.spv");
        const VkShaderModule skyVert = load("sky.vert.spv");
        const VkShaderModule skyFrag = load("sky.frag.spv");
        const VkShaderModule overdrawFrag = load("overdraw.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexShader = meshVert;
        desc.layout = m_pipelineLayout;
        desc.vertexBindings = {{0, sizeof(scene::Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
        desc.vertexAttributes = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, position)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, normal)},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(scene::Vertex, tangent)},
            {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(scene::Vertex, uv)},
            {4, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(scene::Vertex, color)},
        };
        desc.dynamicCullAndFrontFace = true;
        desc.colorFormat = kHdrFormat;
        desc.depthFormat = m_depthFormat;
        // Every pipeline drawn in the scene pass declares the G-buffer attachments; only the opaque
        // PBR pipelines write them (writeExtraColor).
        desc.extraColorFormats = RasterGBuffer::attachmentFormats();

        // One set of scene pipelines per fragment shader variant (see MeshVariant).
        struct VariantShaders {
            const char* legacy;
            const char* pbr;
            const char* pbrWeather;
            const char* label;
        };
        static constexpr VariantShaders kVariants[kMeshVariantCount] = {
            {"mesh.frag.spv", "mesh_pbr.frag.spv", "mesh_pbr_wx.frag.spv", ""},
            {"mesh_rt.frag.spv", "mesh_pbr_rt.frag.spv", "mesh_pbr_rt_wx.frag.spv", ", ray queries"},
            {"mesh_pom.frag.spv", "mesh_pbr_pom.frag.spv", "mesh_pbr_pom_wx.frag.spv", ", parallax"},
            {"mesh_rt_pom.frag.spv", "mesh_pbr_rt_pom.frag.spv", "mesh_pbr_rt_pom_wx.frag.spv", ", ray queries + parallax"},
        };
        for (uint32_t variant = 0; variant < kMeshVariantCount; ++variant) {
            if ((variant & kMeshVariantRayQueries) != 0 && !m_context.rayTracingEnabled) continue;
            const VariantShaders& shaders = kVariants[variant];
            const VkShaderModule meshFrag = load(shaders.legacy);
            const VkShaderModule pbrFrag = load(shaders.pbr);
            MeshPipelines& mesh = m_meshPipelines[variant];

            GraphicsPipelineDesc variantDesc = desc;
            variantDesc.fragmentShader = meshFrag;
            variantDesc.name = std::format("Mesh Opaque Pipeline (legacy{})", shaders.label);
            mesh.opaque = createGraphicsPipeline(m_context, variantDesc);
            variantDesc.fragmentShader = pbrFrag;
            variantDesc.name = std::format("Mesh Opaque Pipeline (PBR{})", shaders.label);
            variantDesc.writeExtraColor = true;
            mesh.pbrOpaque = createGraphicsPipeline(m_context, variantDesc);
            variantDesc.writeExtraColor = false;

            variantDesc.alphaBlend = true;
            variantDesc.depthWrite = false;
            variantDesc.name = std::format("Mesh Blend Pipeline (PBR{})", shaders.label);
            mesh.pbrBlend = createGraphicsPipeline(m_context, variantDesc);

            if (m_weatherPipelineLayout) {
                GraphicsPipelineDesc weatherDesc = variantDesc;
                weatherDesc.layout = m_weatherPipelineLayout;
                weatherDesc.fragmentShader = load(shaders.pbrWeather);
                weatherDesc.alphaBlend = false;
                weatherDesc.depthWrite = true;
                weatherDesc.name = std::format("Mesh Opaque Pipeline (PBR, weather{})", shaders.label);
                weatherDesc.writeExtraColor = true;
                mesh.pbrOpaqueWx = createGraphicsPipeline(m_context, weatherDesc);
                weatherDesc.writeExtraColor = false;
                weatherDesc.alphaBlend = true;
                weatherDesc.depthWrite = false;
                weatherDesc.name = std::format("Mesh Blend Pipeline (PBR, weather{})", shaders.label);
                mesh.pbrBlendWx = createGraphicsPipeline(m_context, weatherDesc);
            }
            variantDesc.fragmentShader = meshFrag;
            variantDesc.name = std::format("Mesh Blend Pipeline (legacy{})", shaders.label);
            mesh.blend = createGraphicsPipeline(m_context, variantDesc);

            if (m_context.wireframeSupported) {
                variantDesc.alphaBlend = false;
                variantDesc.depthWrite = true;
                variantDesc.polygonMode = VK_POLYGON_MODE_LINE;
                variantDesc.name = std::format("Mesh Wireframe Pipeline{}", shaders.label);
                mesh.wireframe = createGraphicsPipeline(m_context, variantDesc);
            }
        }

        // Overdraw: every fragment that passes the depth test adds one to the HDR target.
        desc.name = "Overdraw Pipeline";
        desc.fragmentShader = overdrawFrag;
        desc.polygonMode = VK_POLYGON_MODE_FILL;
        desc.alphaBlend = false;
        desc.additiveBlend = true;
        desc.depthWrite = true;
        m_overdrawPipeline = createGraphicsPipeline(m_context, desc);

        GraphicsPipelineDesc sky;
        sky.name = "Sky Pipeline";
        sky.vertexShader = skyVert;
        sky.fragmentShader = skyFrag;
        sky.layout = m_pipelineLayout;
        sky.depthTest = true;
        sky.depthWrite = false;
        sky.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        sky.colorFormat = kHdrFormat;
        sky.depthFormat = m_depthFormat;
        sky.extraColorFormats = RasterGBuffer::attachmentFormats(); // drawn in the scene pass, writes none of them
        m_skyPipeline = createGraphicsPipeline(m_context, sky);
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

void Renderer::setScene(const scene::Scene& scene) {
    VkDevice device = m_context.device;
    m_gbuffer.invalidateHistory("scene changed");
    if (m_scene.valid()) {
        VK_CHECK(vkDeviceWaitIdle(device));
        m_accel.destroy(m_context);
        m_scene.destroy(m_context);
        if (m_sceneSet) vkFreeDescriptorSets(device, m_descriptorPool, 1, &m_sceneSet);
        if (m_geometrySet) vkFreeDescriptorSets(device, m_descriptorPool, 1, &m_geometrySet);
        m_sceneSet = VK_NULL_HANDLE;
        m_geometrySet = VK_NULL_HANDLE;
    }

    m_scene.create(m_context, scene);
    m_sceneBounds = scene.bounds;
    m_sceneTransmission = std::any_of(scene.materials.begin(), scene.materials.end(),
                                      [](const scene::Material& m) { return m.transmission > 0.0f; });
    ++m_sceneVersion;

    // Lights: the first directional light drives the sun, point/spot lights become point lights.
    m_pointLights.clear();
    m_haveSceneSun = false;
    uint32_t dropped = 0;
    for (const scene::Light& light : scene.lights) {
        if (light.type == scene::LightType::Directional) {
            const glm::vec3 towardsSun = -light.direction;
            if (!m_haveSceneSun && towardsSun.y > 0.05f) {
                m_haveSceneSun = true;
                m_sceneSunDirection = glm::normalize(towardsSun);
            }
        } else if (m_pointLights.size() < kMaxPointLights) {
            m_pointLights.push_back({light.position, light.color, light.intensity, light.range});
        } else {
            ++dropped;
        }
    }
    if (dropped) LOG_WARN("renderer", "{} lights dropped (limit is {})", dropped, kMaxPointLights);
    {
        // Emissive materials (light fixture audit): emission is radiance in renderer units, 1 = 5333 cd/m^2.
        std::string list;
        int count = 0;
        for (const scene::Material& m : scene.materials) {
            if (m.emissiveFactor.r + m.emissiveFactor.g + m.emissiveFactor.b <= 0.0f) continue;
            ++count;
            if (list.size() < 1500)
                list += std::format("{}{} ({:.2f} {:.2f} {:.2f}{})", list.empty() ? "" : ", ", m.name, m.emissiveFactor.r, m.emissiveFactor.g,
                                    m.emissiveFactor.b, m.emissiveTexture >= 0 ? ", textured" : "");
        }
        LOG_INFO("renderer", "Emissive materials: {}{}{}", count, count ? ": " : "", list);
    }
    LOG_INFO("renderer", "Lighting: {} point lights, sun direction from {} ({:.2f}, {:.2f}, {:.2f})",
             m_pointLights.size(), m_haveSceneSun ? "the scene's directional light" : "renderer defaults",
             m_sceneSunDirection.x, m_sceneSunDirection.y, m_sceneSunDirection.z);

    if (m_context.rayTracingEnabled) {
        // Path tracer light data: per-light fixtures (built into the BLASes as non-opaque
        // geometry) and the emissive triangles with their sampling table.
        std::vector<float> emission(scene.materials.size(), 0.0f);
        for (size_t m = 0; m < scene.materials.size(); ++m) {
            const glm::vec3 e = scene.materials[m].emissiveFactor * scene.materials[m].emissiveStrength;
            emission[m] = 0.2126f * e.r + 0.7152f * e.g + 0.0722f * e.b;
        }
        std::vector<glm::vec3> lightPositions;
        for (const PointLight& light : m_pointLights) lightPositions.push_back(light.position);
        const FixtureAssignment fixtures = findLightFixtures(scene, lightPositions, emission);
        m_fixtureLights = fixtures.fixtureLights;
        m_fixturePrimitives = fixtures.fixturePrimitives;
        LOG_INFO("rt", "Light fixtures: {} of {} point lights enclosed by fixture geometry ({} primitives: glass and "
                 "emissive parts of the enclosing lamp); shadow rays to a light pass through its own fixture only{}",
                 fixtures.fixtureLights, m_pointLights.size(), fixtures.fixturePrimitives,
                 fixtures.conflicts ? std::format(" ({} shared primitives left opaque)", fixtures.conflicts) : std::string());
        for (const std::string& line : fixtures.log) LOG_DEBUG("rt", "  {}", line);

        // Acceleration structures over the same vertex/index buffers the rasterizer draws from.
        m_accel.build(m_context, scene, m_scene, fixtures.primitiveLight);

        destroyBuffer(m_context, m_emissiveTriangleBuffer);
        destroyBuffer(m_context, m_emissiveAliasBuffer);
        const EmissiveTriangles emissive = collectEmissiveTriangles(scene, emission);
        m_emissiveTriangleCount = static_cast<uint32_t>(emissive.triangles.size());
        m_emissivePower = static_cast<float>(emissive.power);
        const GpuEmissiveTriangle dummyTriangle{};
        const GpuAliasEntry dummyAlias{1.0f, 0u, 1.0f, 0.0f};
        m_emissiveTriangleBuffer = createBufferWithData(
            m_context, emissive.triangles.empty() ? &dummyTriangle : emissive.triangles.data(),
            std::max<size_t>(emissive.triangles.size(), 1) * sizeof(GpuEmissiveTriangle), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            "Emissive Triangles");
        m_emissiveAliasBuffer = createBufferWithData(m_context, emissive.alias.empty() ? &dummyAlias : emissive.alias.data(),
                                                     std::max<size_t>(emissive.alias.size(), 1) * sizeof(GpuAliasEntry),
                                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "Emissive Triangle Alias Table");
        LOG_INFO("rt", "Emissive geometry: {} triangles of {} materials, {:.3f} m^2, power {:.3f} (luminance x area)",
                 m_emissiveTriangleCount, emissive.materials, emissive.totalArea, emissive.power);
    }

    const uint32_t textureCount = static_cast<uint32_t>(m_scene.textureDescriptors.size());
    const uint32_t maxTextures = std::min({kMaxBindlessTextures, m_context.properties.limits.maxPerStageDescriptorSamplers,
                                           m_context.properties.limits.maxPerStageDescriptorSampledImages,
                                           m_context.properties.limits.maxDescriptorSetSampledImages,
                                           m_context.properties.limits.maxDescriptorSetSamplers});
    if (textureCount > maxTextures)
        SPZ_FATAL("The scene uses {} textures but the renderer supports at most {}", textureCount, maxTextures);

    // Room for textures assigned later (height maps, test materials) without reallocating the set.
    m_sceneTextureCapacity = std::min(textureCount + kTextureSlotHeadroom, maxTextures);
    VkDescriptorSetVariableDescriptorCountAllocateInfo countInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO};
    countInfo.descriptorSetCount = 1;
    countInfo.pDescriptorCounts = &m_sceneTextureCapacity;
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.pNext = &countInfo;
    setInfo.descriptorPool = m_descriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &m_sceneSetLayout;
    VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, &m_sceneSet));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_sceneSet, "Scene Set");

    if (m_accel.valid()) {
        VkDescriptorSetAllocateInfo geometryInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        geometryInfo.descriptorPool = m_descriptorPool;
        geometryInfo.descriptorSetCount = 1;
        geometryInfo.pSetLayouts = &m_geometrySetLayout;
        VK_CHECK(vkAllocateDescriptorSets(device, &geometryInfo, &m_geometrySet));
        dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_geometrySet, "RT Geometry Set");
    }

    writeSceneDescriptors();
    // The frame sets reference the new TLAS (nothing is in flight: the builds above waited).
    if (m_accel.valid()) writeFrameDescriptors();
    if (m_pathTracer.available()) m_pathTracer.reset("scene changed");
}

void Renderer::writeSceneDescriptors() {
    const uint32_t textureCount = static_cast<uint32_t>(m_scene.textureDescriptors.size());
    const VkDescriptorBufferInfo materialInfo{m_scene.materialBuffer.handle, 0, VK_WHOLE_SIZE};
    const VkDescriptorBufferInfo drawInfo{m_scene.drawBuffer.handle, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[3]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = m_sceneSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &materialInfo;
    writes[1] = writes[0];
    writes[1].dstBinding = 1;
    writes[1].pBufferInfo = &drawInfo;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = m_sceneSet;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = textureCount;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[2].pImageInfo = m_scene.textureDescriptors.data();
    vkUpdateDescriptorSets(m_context.device, 3, writes, 0, nullptr);

    if (m_geometrySet) {
        const VkDescriptorBufferInfo buffers[kGeometrySetBindings] = {
            {m_scene.vertexBuffer.handle, 0, VK_WHOLE_SIZE},
            {m_scene.indexBuffer.handle, 0, VK_WHOLE_SIZE},
            {m_accel.geometryTable().handle, 0, VK_WHOLE_SIZE},
            {m_emissiveTriangleBuffer.handle, 0, VK_WHOLE_SIZE},
            {m_emissiveAliasBuffer.handle, 0, VK_WHOLE_SIZE},
            {m_environment.samplingBuffer().handle, 0, VK_WHOLE_SIZE}};
        VkWriteDescriptorSet geometryWrites[kGeometrySetBindings]{};
        for (uint32_t i = 0; i < kGeometrySetBindings; ++i) {
            geometryWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            geometryWrites[i].dstSet = m_geometrySet;
            geometryWrites[i].dstBinding = i;
            geometryWrites[i].descriptorCount = 1;
            geometryWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            geometryWrites[i].pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(m_context.device, kGeometrySetBindings, geometryWrites, 0, nullptr);
    }
}

void Renderer::reloadSceneTextures(const scene::Scene& scene) {
    if (!m_scene.valid()) return;
    // Nothing may still be sampling the old images.
    VK_CHECK(vkDeviceWaitIdle(m_context.device));
    m_scene.recreateTextures(m_context, scene);
    if (m_scene.textureDescriptors.size() > m_sceneTextureCapacity)
        SPZ_FATAL("{} textures exceed the scene descriptor set's capacity of {}", m_scene.textureDescriptors.size(),
                  m_sceneTextureCapacity);
    writeSceneDescriptors();
    // Materials and textures changed: anything accumulated from them is stale.
    ++m_sceneVersion;
}

void Renderer::updateMaterial(uint32_t index, const scene::Material& src) {
    if (!m_scene.valid() || index + 1 >= m_scene.gpuMaterials.size()) return;
    GpuMaterial& dst = m_scene.gpuMaterials[index + 1];
    dst.baseColorFactor = src.baseColorFactor;
    dst.emissiveFactor = src.emissiveFactor * src.emissiveStrength;
    dst.alphaCutoff = src.alphaCutoff;
    dst.metallicFactor = src.metallicFactor;
    dst.roughnessFactor = src.roughnessFactor;
    dst.normalScale = src.normalScale;
    dst.transmission = glm::vec4(src.transmission, src.ior, src.thinWalled ? 0.0f : std::max(src.thickness, 1e-3f), src.attenuationDistance);
    dst.attenuation = glm::vec4(src.attenuationColor, 0.0f);
    // The transmissive / thin flags follow; the BLAS opacity was decided at build time (a material
    // that was opaque when the scene loaded stays opaque for shadow rays).
    if (src.transmission > 0.0f) m_sceneTransmission = true;
    dst.flags = (dst.flags & ~(kMaterialTransmissive | kMaterialThinWalled)) | (src.transmission > 0.0f ? kMaterialTransmissive : 0u) |
                (src.thinWalled ? kMaterialThinWalled : 0u);
    VK_CHECK(vkDeviceWaitIdle(m_context.device)); // the buffer is read by in-flight frames
    const VkDeviceSize offset = static_cast<VkDeviceSize>(index + 1) * sizeof(GpuMaterial);
    const GpuMaterial entry = dst;
    m_context.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdUpdateBuffer(cmd, m_scene.materialBuffer.handle, offset, sizeof(GpuMaterial), &entry);
    });
    ++m_sceneVersion; // accumulated light depended on the old material
}

bool Renderer::loadEnvironment(const std::filesystem::path& path) {
    VK_CHECK(vkDeviceWaitIdle(m_context.device));
    const bool ok = m_environment.load(path);
    // The environment replaced its images (or kept the placeholders): repoint the frame sets.
    VK_CHECK(vkDeviceWaitIdle(m_context.device));
    writeFrameDescriptors();
    if (m_geometrySet) writeSceneDescriptors(); // the environment's sampling table
    ++m_environmentVersion;
    return ok;
}

uint64_t Renderer::weatherLightingHash(const RenderSettings& settings) const {
    if (!weatherActive(settings)) return 0;
    const weather::WeatherFrame& f = *settings.weatherFrame;
    StateHash hash;
    hash.add(settings.weather.surfaces).add(settings.weather.cubeSteps);
    // Reference accumulation needs a still image: every change of the simulated state restarts
    // it (freeze the weather for converged references). The reconstruction denoisers follow
    // gradual change (moving cloud shadows, drying, ripples) through their history; only jumps
    // (preset switch, a big edit) restart them.
    if (!PathTracer::usesReconstruction(settings.pathTracer, settings.debugView)) {
        for (size_t i = 0; i < weather::WeatherParams::kFieldCount; ++i) hash.add(f.params.fields()[i]);
        hash.add(f.time).add(f.cloudOffset).add(f.sunDirection);
    } else {
        hash.add(std::round(f.params.cloudCoverage * 10.0f)).add(std::round(f.params.cloudType * 4.0f))
            .add(std::round(f.sunElevation)).add(std::round(f.params.sunAzimuth / 5.0f))
            .add(std::round(f.params.rainIntensity > 0.0f ? 1.0f : 0.0f)).add(std::round(f.params.snowIntensity * 4.0f));
    }
    return hash.value;
}

GpuMemoryBreakdown Renderer::memoryBreakdown() const {
    GpuMemoryBreakdown memory;
    memory.textures = m_scene.textureBytes;
    memory.geometry = m_scene.geometryBytes;
    memory.shadowMaps = m_shadows.memoryBytes();
    memory.environment = m_environment.memoryBytes() + m_weather.memoryBytes(); // HDR maps + weather sky / clouds / water
    memory.renderTargets = m_hdr.sizeBytes + m_ldr.sizeBytes + m_depth.sizeBytes + m_gbuffer.memoryBytes() +
                            m_ssl.memoryBytes() + m_optics.memoryBytes() + m_volumetrics.memoryBytes();
    memory.accelerationStructures = m_accel.valid() ? m_accel.stats().residentBytes() : 0;
    memory.pathTracer = m_pathTracer.available() ? m_pathTracer.memoryBytes() : 0;
    memory.fire = m_fire.memoryBytes();
    return memory;
}

// Waits for a frame fence with a watchdog: a GPU that stops finishing work (a hang, a driver
// reset after a timeout detection) is reported and ends the run instead of freezing the
// application forever in an infinite wait.
static void waitForFrameFence(VkDevice device, VkFence fence, const char* what, const GpuBreadcrumbs* breadcrumbs) {
    constexpr uint64_t kSliceNs = 2'000'000'000ull; // 2 s
    for (int slice = 0; slice < 10; ++slice) {
        const VkResult result = vkWaitForFences(device, 1, &fence, VK_TRUE, kSliceNs);
        if (result == VK_SUCCESS) return;
        if (result == VK_TIMEOUT) {
            LOG_WARN("renderer", "GPU has not finished '{}' after {} s", what, 2 * (slice + 1));
            // The GPU is still inside the stuck pass now (Windows resets it at about 2 s): what it
            // started and finished, read from host memory before the reset can change anything.
            if (slice == 0 && breadcrumbs && breadcrumbs->enabled()) {
                LOG_ERROR("renderer", "GPU breadcrumbs at the {} s timeout: {}", 2 * (slice + 1), breadcrumbs->report());
                core::logCommit();
            }
            continue;
        }
        if (result == VK_ERROR_DEVICE_LOST)
            LOG_ERROR("renderer", "Device lost while waiting for '{}' (GPU hang or driver reset)", what);
        VK_CHECK(result);
    }
    LOG_ERROR("renderer", "GPU did not finish '{}' within 20 s: treating it as hung", what);
    // Not a throw: unwinding would tear the renderer down through vkDeviceWaitIdle (no timeout)
    // on the hung queue and freeze the process for good.
    exitAfterGpuHang(what);
}

// Intensity of scene lights without an authored one: an isotropic lamp of RenderSettings::lampLumens
// (photometric; the same with and without weather - a lamp does not get weaker in daylight, it is the
// daylight that is brighter).
float Renderer::defaultLightIntensity(const RenderSettings& settings) const { return lampIntensityUnits(settings.lampLumens); }

float Renderer::exposureEv(const RenderSettings& settings) const {
    return settings.exposureEv + (weatherActive(settings) ? settings.weatherFrame->exposureEv : 0.0f);
}

bool Renderer::weatherActive(const RenderSettings& settings) const {
    return settings.weather.enabled && settings.weatherFrame && m_weather.available();
}

glm::vec3 Renderer::sunDirection(const RenderSettings& settings) const {
    if (weatherActive(settings)) return settings.weatherFrame->keyLightDirection; // Sun by day, Moon by night
    const glm::vec3 direction = settings.useSceneSunDirection && m_haveSceneSun ? m_sceneSunDirection : settings.sunDirection;
    const float length = glm::length(direction);
    return length > 1e-6f ? direction / length : glm::vec3(0.0f, 1.0f, 0.0f);
}

glm::vec3 Renderer::sunIrradiance(const RenderSettings& settings) const {
    // Weather: sunlight after its path through the air (and ground fog); clouds are applied per
    // point by the path tracer's cloud shadow lookup.
    if (weatherActive(settings)) return settings.weatherFrame->keyLightIrradiance;
    if (settings.sunFromEnvironment && m_environment.loaded()) {
        const glm::vec3 measured = m_environment.info().sunIrradiance;
        if (measured.r + measured.g + measured.b > 0.0f) return measured * settings.environmentIntensity;
    }
    return settings.sunColor * settings.sunIntensity;
}

// Settings that require GPU resources to be recreated.
void Renderer::applySettingChanges(const RenderSettings& settings) {
    m_volumetrics.configure(settings.volumetrics);
    if (settings.shadows.resolution != m_shadows.resolution()) {
        CPU_PROFILE_SCOPE("Recreate Shadow Maps");
        VK_CHECK(vkDeviceWaitIdle(m_context.device));
        if (m_shadows.setResolution(settings.shadows.resolution)) {
            writeFrameDescriptors();
            m_post.setInputs(m_hdr.view, m_ldr.view, m_shadows.arrayView(), m_shadows.depthSampler());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Per frame
// ---------------------------------------------------------------------------------------------

void Renderer::updateUniforms(Frame& frame, const RenderView& view, const RenderSettings& settings) {
    FrameUniforms u{};
    u.view = view.view;
    u.proj = view.projection;
    u.viewProj = view.projection * view.view;
    u.invViewProj = glm::inverse(u.viewProj);
    // Motion vectors: the last rasterized frame's view-projection, unless the history is broken
    // (first frame, resize, scene change, a path-traced frame in between, a camera cut); then this
    // frame's, so motion is zero and the readers start their history over.
    u.prevViewProj = u.viewProj;
    if (!m_plan.pathTraced) {
        bool continuous = m_lastRasterFrame + 1 == m_frameNumber;
        const float sceneSize = glm::length(m_sceneBounds.max - m_sceneBounds.min);
        if (!continuous) {
            m_gbuffer.invalidateHistory("raster frames not consecutive");
        } else if (sceneSize > 0.0f && glm::length(view.position - m_prevCameraPosition) > 0.1f * sceneSize) {
            m_gbuffer.invalidateHistory("camera cut");
            continuous = false;
        }
        if (continuous && m_gbuffer.framesSinceInvalidation() > 0) u.prevViewProj = m_prevViewProj;
        else ++m_motionResets;
        m_prevViewProj = u.viewProj;
        m_prevCameraPosition = view.position;
        m_lastRasterFrame = m_frameNumber;
    }
    m_frameMotionPrevViewProj = u.prevViewProj;
    u.cameraPosition = glm::vec4(view.position, 1.0f);
    u.sunDirection = glm::vec4(sunDirection(settings), 0.0f);
    u.sunColor = glm::vec4(sunIrradiance(settings), 1.0f);
    if (weatherActive(settings)) {
        u.secondLightDirection = glm::vec4(settings.weatherFrame->secondLightDirection, 0.0f);
        u.secondLightColor = glm::vec4(settings.weatherFrame->secondLightIrradiance, 0.0f);
    }
    u.ambientSky = glm::vec4(settings.ambientSky, 1.0f);
    u.ambientGround = glm::vec4(settings.ambientGround, 1.0f);
    u.debugView = static_cast<uint32_t>(settings.debugView);
    u.lightCount = static_cast<uint32_t>(m_pointLights.size());
    // Weather replaces the sky light only where its cube is used: in the path tracer. The
    // rasterizer keeps the HDR environment's ambient maps (and the weather's sun).
    const bool weather = weatherActive(settings) && m_plan.pathTraced;
    u.flags = (settings.useVertexColors ? kFrameFlagVertexColors : 0u) | (m_plan.shadowMaps ? kFrameFlagShadows : 0u) |
              (weather || (settings.environmentLighting && m_environment.loaded()) ? kFrameFlagEnvironmentLighting : 0u) |
              (m_plan.rayShadows ? kFrameFlagRtShadows : 0u) | (m_plan.compare ? kFrameFlagShadowCompare : 0u) |
              (m_plan.parallax ? kFrameFlagPom : 0u) |
              (m_plan.parallax && settings.parallax.selfShadow ? kFrameFlagPomSelfShadow : 0u) |
              (m_plan.screenSpaceLighting ? kFrameFlagDeferredAmbient : 0u);
    u.exposure = std::exp2(exposureEv(settings));

    const auto& cascades = m_shadows.cascades();
    for (uint32_t i = 0; i < kMaxShadowCascades; ++i) {
        const bool active = i < m_shadows.cascadeCount();
        u.cascadeViewProj[i] = cascades[i].viewProj;
        u.cascadeSplits[static_cast<int>(i)] = active ? cascades[i].splitFar : 1e30f;
        u.cascadeTexelWorld[static_cast<int>(i)] = cascades[i].texelWorld;
    }
    u.shadowParams = glm::vec4(1.0f / static_cast<float>(m_shadows.resolution()), settings.shadows.normalOffset,
                               static_cast<float>(std::min(settings.shadows.pcfRadius, 3u)),
                               static_cast<float>(std::max(m_shadows.cascadeCount(), 1u)));
    // Weather: the procedural sky is in physical units (intensity 1).
    const float environmentIntensity = weather ? 1.0f : settings.environmentIntensity;
    // w: pre-exposure of the HDR target (preExposureScale).
    u.environmentParams = glm::vec4(environmentIntensity, m_environment.prefilteredMaxMip(), environmentIntensity,
                                    preExposureScale(exposureEv(settings), m_plan.pathTraced || !weatherActive(settings)));

    // Ray tracing: the sun's disc is shared by the path tracer and soft ray-traced shadows.
    const float sunRadius = glm::radians(std::clamp(settings.sunAngularRadius, 0.0f, 10.0f));
    const float softRays = settings.shadows.rtSoft && sunRadius > 0.0f
                               ? static_cast<float>(std::clamp(settings.shadows.rtSoftRays, 1u, 16u))
                               : 0.0f;
    u.rtParams = glm::vec4(std::max(settings.shadows.rtNormalBias, 0.0f),
                           std::clamp(settings.shadows.compareSplit, 0.0f, 1.0f) * static_cast<float>(m_swapchain.extent.width),
                           sunRadius, softRays);

    // Parallax occlusion mapping.
    const ParallaxSettings& pom = settings.parallax;
    const float minLayers = static_cast<float>(std::clamp(pom.minLayers, 1u, 256u));
    const float maxLayers = std::max(static_cast<float>(std::clamp(pom.maxLayers, 1u, 256u)), minLayers);
    u.pomParams = glm::vec4(std::max(pom.heightScale, 0.0f), minLayers, maxLayers, std::clamp(pom.selfShadowStrength, 0.0f, 4.0f));
    u.pomParams2 = glm::vec4(std::max(pom.fadeStart, 0.0f), std::max(pom.fadeEnd, pom.fadeStart + 0.01f),
                             std::clamp(maxLayers * 0.5f, 4.0f, 32.0f), 0.0f);

    for (size_t i = 0; i < m_pointLights.size(); ++i) {
        const PointLight& light = m_pointLights[i];
        const float intensity = light.intensity > 0.0f ? light.intensity : defaultLightIntensity(settings);
        const float range = light.range > 0.0f ? light.range : physicalLightRange(intensity, settings.lightCutoffLux);
        u.lights[i].positionRange = glm::vec4(light.position, range);
        u.lights[i].color = glm::vec4(light.color * intensity, 1.0f);
    }
    // The rasterizer lights the scene with one unshadowed point light per fire, from the power the
    // GPU measured a few frames ago (the path tracer samples the fires themselves).
    if (!m_plan.pathTraced && settings.fire.enabled && settings.fire.lightScene) {
        for (const FireLightEstimate& fire : m_fire.lights()) {
            if (u.lightCount >= kMaxPointLights) break;
            const float strength = std::max({fire.intensity.x, fire.intensity.y, fire.intensity.z});
            u.lights[u.lightCount].positionRange = glm::vec4(fire.position, physicalLightRange(strength, settings.lightCutoffLux));
            u.lights[u.lightCount].color = glm::vec4(fire.intensity, 1.0f);
            ++u.lightCount;
        }
    }
    std::memcpy(frame.uniforms.mapped, &u, sizeof(u));
}

FireViewInputs Renderer::fireView(const RenderView& view, const RenderSettings& settings, bool weather) const {
    FireViewInputs inputs;
    inputs.viewProj = view.projection * view.view;
    inputs.cameraPosition = view.position;
    inputs.extent = m_swapchain.extent;
    inputs.pixelAngle = view.fovY / static_cast<float>(std::max(m_swapchain.extent.height, 1u));
    inputs.sunDirection = sunDirection(settings);
    inputs.sunIrradiance = sunIrradiance(settings);
    // Clouds over the smoke: the GPU's measurement of their shadow near the camera.
    if (weather && m_weather.lightingFeedback().valid) inputs.sunIrradiance *= m_weather.lightingFeedback().localSunVisibility;
    inputs.sunAngularRadius = glm::radians(std::clamp(settings.sunAngularRadius, 0.0f, 10.0f));
    inputs.ambientSky = settings.ambientSky;
    inputs.ambientGround = settings.ambientGround;
    inputs.weatherSky = weather;
    inputs.environmentSky = !weather && settings.environmentLighting && m_environment.loaded();
    inputs.skyIntensity = weather ? 1.0f : settings.environmentIntensity;
    inputs.weatherCube = m_weather.skyCubeView();
    inputs.environmentCube = m_environment.loaded() ? m_environment.environmentView() : VK_NULL_HANDLE;
    inputs.preExposure = preExposureScale(exposureEv(settings), m_plan.pathTraced || !weatherActive(settings));
    inputs.rasterDepth = !m_plan.pathTraced;
    inputs.tlas = m_accel.valid() ? m_accel.tlas() : VK_NULL_HANDLE;
    inputs.sceneVersion = m_sceneVersion;
    inputs.worldScale = settings.worldScale;
    return inputs;
}

void Renderer::drawItems(VkCommandBuffer cmd, const std::vector<const DrawItem*>& items, uint32_t drawFlags) {
    int currentState = -1;
    for (const DrawItem* item : items) {
        const int state = (item->doubleSided ? 2 : 0) + (item->flipWinding ? 1 : 0);
        if (state != currentState) {
            vkCmdSetCullMode(cmd, item->doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);
            vkCmdSetFrontFace(cmd, item->flipWinding ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
            currentState = state;
        }
        const ScenePush push{item->drawIndex, drawFlags};
        vkCmdPushConstants(cmd, m_pipelineLayout, kScenePushStages, 0, sizeof(push), &push);
        vkCmdDrawIndexed(cmd, item->indexCount, 1, item->firstIndex, item->vertexOffset, 0);
        ++m_stats.drawCalls;
        m_stats.triangles += item->indexCount / 3;
    }
}

void Renderer::drawScene(VkCommandBuffer cmd, const RenderView& view, const RenderSettings& settings, ScenePart part) {
    m_stats.totalDraws = static_cast<uint32_t>(m_scene.opaqueDraws.size() + m_scene.blendDraws.size());
    if (!m_scene.valid() || m_stats.totalDraws == 0) return;

    // --- visibility (once per frame: the transparent part reuses the lists) ------------------
    if (part != ScenePart::Transparent) {
        CPU_PROFILE_SCOPE("Frustum Cull");
        const glm::mat4 viewProj = view.projection * view.view;
        const core::Frustum frustum = core::Frustum::fromViewProjection(
            settings.cullingViewProjection ? *settings.cullingViewProjection : viewProj);
        m_visibleOpaque.clear();
        m_visibleBlend.clear();
        for (const DrawItem& item : m_scene.opaqueDraws)
            if (!settings.frustumCulling || frustum.intersects(item.bounds)) m_visibleOpaque.push_back(&item);
        for (const DrawItem& item : m_scene.blendDraws)
            if (!settings.frustumCulling || frustum.intersects(item.bounds)) m_visibleBlend.push_back(&item);
        // Blended surfaces are drawn back to front.
        const glm::vec3 eye = view.position;
        std::sort(m_visibleBlend.begin(), m_visibleBlend.end(), [&eye](const DrawItem* a, const DrawItem* b) {
            const glm::vec3 da = a->bounds.center() - eye;
            const glm::vec3 db = b->bounds.center() - eye;
            return glm::dot(da, da) > glm::dot(db, db);
        });
        m_stats.visibleDraws = static_cast<uint32_t>(m_visibleOpaque.size() + m_visibleBlend.size());
    }
    CPU_PROFILE_SCOPE("Record Scene Draws");

    // --- draw -------------------------------------------------------------------------------
    const Frame& frame = m_frames[m_frameIndex];
    const VkDescriptorSet sets[3] = {frame.frameSet, m_sceneSet, m_geometrySet};
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, m_geometrySet ? 3u : 2u, sets, 0,
                            nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &m_scene.vertexBuffer.handle, &offset);
    vkCmdBindIndexBuffer(cmd, m_scene.indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);

    const bool overdraw = settings.debugView == DebugView::Overdraw;
    // The leanest shader variant that covers this frame: ray queries only when shadow rays are
    // traced, the parallax march only when a material uses it. Frames that need neither render
    // exactly as they would without hardware ray tracing and parallax mapping.
    const uint32_t variant = (m_plan.rayShadows && m_context.rayTracingEnabled ? kMeshVariantRayQueries : 0u) |
                             (m_plan.parallax ? kMeshVariantParallax : 0u);
    const MeshPipelines& mesh = m_meshPipelines[variant];
    const bool wireframe = settings.wireframe && mesh.wireframe && !overdraw;
    const bool pbr = kPbrAvailable && settings.shadingModel == ShadingModel::Pbr;
    // Weather: the PBR shading takes its sun (cloud shadowed), sky light, reflections and wet
    // surfaces from the weather set (set 3), prepared earlier in this frame.
    const bool weatherShading = pbr && m_weatherPreparedThisFrame && mesh.pbrOpaqueWx && mesh.pbrBlendWx;
    if (weatherShading) {
        const VkDescriptorSet weatherSet = m_weather.descriptorSet(m_frameIndex);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_weatherPipelineLayout, 3, 1, &weatherSet, 0, nullptr);
    }
    m_sceneWeatherShading = weatherShading;
    const VkPipeline pbrOpaque = weatherShading ? mesh.pbrOpaqueWx : mesh.pbrOpaque;
    const VkPipeline pbrBlend = weatherShading ? mesh.pbrBlendWx : mesh.pbrBlend;
    const VkPipeline opaque = overdraw ? m_overdrawPipeline : wireframe ? mesh.wireframe : pbr ? pbrOpaque : mesh.opaque;
    const VkPipeline blend = overdraw ? m_overdrawPipeline : wireframe ? mesh.wireframe : pbr ? pbrBlend : mesh.blend;
    // Hybrid stage 2: PBR opaque surfaces leave their ambient term to the indirect resolve.
    const uint32_t opaqueFlags = m_plan.screenSpaceLighting && pbr && !wireframe && !overdraw ? kSceneDrawDeferAmbient : 0u;
    if (part != ScenePart::Transparent) {
        prof::GpuZone zone(m_gpuProfiler, cmd, "Scene Opaque", kLabelScene);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaque);
        drawItems(cmd, m_visibleOpaque, opaqueFlags);
    }
    // The sky fills whatever the opaque geometry left uncovered (depth still at the far plane).
    const bool sky = settings.showSky && m_environment.loaded() && tonemapMode(settings.debugView) == 0 && !wireframe &&
                     part != ScenePart::Transparent;
    if (sky) {
        prof::GpuZone zone(m_gpuProfiler, cmd, "Sky", kLabelSky);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_skyPipeline);
        vkCmdDraw(cmd, 3, 1, 0, 0);
    }
    // The stage 2 debug views show the screen-space signals alone (no glass drawn over them).
    const bool sslDebug = sslDebugMode(settings.debugView) != ScreenSpaceLighting::DebugMode::None;
    if (!m_visibleBlend.empty() && settings.drawTransparent && part != ScenePart::OpaqueAndSky && !sslDebug) {
        prof::GpuZone zone(m_gpuProfiler, cmd, "Scene Transparent", kLabelTransparent);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blend);
        drawItems(cmd, m_visibleBlend);
    }
}

// Path tracing replaces the rasterized scene pass: ray dispatch and accumulation leave the
// progressive result in the HDR target. 'clearDepth': the debug pass that follows depth-tests
// against the scene depth buffer, which the path tracer does not produce - clear it so debug
// geometry is simply drawn on top.
void Renderer::recordPathTracing(VkCommandBuffer cmd, Frame& frame, const RenderView& view,
                                 const RenderSettings& settings, bool clearDepth) {
    CPU_PROFILE_SCOPE("Record Path Tracing");
    const bool environment = m_environment.loaded();

    PathTracer::FrameInputs inputs;
    inputs.frameNumber = m_frameNumber;
    inputs.frameSet = frame.frameSet;
    inputs.sceneSet = m_sceneSet;
    inputs.geometrySet = m_geometrySet;
    inputs.settings = settings.pathTracer;
    inputs.debugView = settings.debugView;
    inputs.showSky = settings.showSky;
    inputs.environmentLoaded = environment;
    inputs.clearColor = settings.clearColor;
    inputs.sunThreshold = environment && m_environment.info().sunThreshold > 0.0f ? m_environment.info().sunThreshold : 1e30f;
    const bool weather = weatherActive(settings);
    inputs.weatherSet = m_weather.descriptorSet(m_frameIndex);
    inputs.weather = weather;
    inputs.fireSet = m_fire.descriptorSet(m_frameIndex);
    inputs.fire = m_fire.active();
    if (weather) {
        // The procedural sky cube replaces the HDR image: no sun disc in it (the analytic sun
        // carries the sun), no importance-sampling table for it (BSDF rays find the sky).
        inputs.environmentLoaded = true;
        inputs.sunThreshold = 1e30f;
        inputs.settings.environmentNee = false;
    }
    inputs.viewProj = view.projection * view.view;
    inputs.view = view.view;
    inputs.projection = view.projection;
    inputs.cameraPosition = view.position;
    // Emissive triangles compete with the point lights for each vertex's local shadow ray in
    // proportion to emitted power: a point light of intensity I emits 4 pi I, a two-sided
    // emitter of radiance L and area A emits 2 pi L A. (Any probability in (0, 1) is unbiased;
    // a floor would waste shadow rays on weak emitters - Sponza's bulbs, behind lantern glass,
    // get about 1 %.)
    inputs.emissiveTriangleCount = m_emissiveTriangleCount;
    inputs.transmission = m_sceneTransmission;
    inputs.emissivePower = m_emissivePower;
    if (m_emissiveTriangleCount > 0 && !m_pointLights.empty()) {
        double pointPower = 0.0;
        for (const PointLight& light : m_pointLights) {
            const float intensity = light.intensity > 0.0f ? light.intensity : defaultLightIntensity(settings);
            pointPower += 4.0 * glm::pi<double>() * intensity *
                          (0.2126 * light.color.r + 0.7152 * light.color.g + 0.0722 * light.color.b);
        }
        const double emissivePower = 2.0 * glm::pi<double>() * m_emissivePower;
        inputs.emissiveSelectProbability = static_cast<float>(std::clamp(emissivePower / (emissivePower + pointPower), 0.001, 0.999));
    } else {
        inputs.emissiveSelectProbability = m_emissiveTriangleCount > 0 ? 1.0f : 0.0f;
    }

    // Everything the image depends on, by category. Anything else (UI, overlays, profiling,
    // exposure and tone mapping, which act on the accumulated image) leaves the accumulation alone.
    const glm::vec3 sunDir = sunDirection(settings);
    const glm::vec3 sunLight = sunIrradiance(settings);
    const bool environmentLighting = settings.environmentLighting && environment;
    inputs.stateHash[PathTracer::kCamera] =
        StateHash().add(view.view).add(view.projection).add(view.position).add(m_swapchain.extent).value;
    inputs.stateHash[PathTracer::kLighting] = StateHash()
                                                  .add(sunDir)
                                                  .add(sunLight)
                                                  .add(settings.sunAngularRadius)
                                                  .add(environmentLighting)
                                                  .add(settings.environmentIntensity)
                                                  .add(settings.ambientSky)
                                                  .add(settings.ambientGround)
                                                  .add(defaultLightIntensity(settings))
                                                  .add(settings.lightCutoffLux)
                                                  .add(settings.showSky)
                                                  .add(settings.clearColor)
                                                  .add(m_environmentVersion)
                                                  .add(weatherLightingHash(settings))
                                                  // A converging still needs still flames; the real-time
                                                  // reconstruction follows them instead of restarting.
                                                  .add(PathTracer::usesReconstruction(settings.pathTracer, settings.debugView)
                                                           ? uint64_t(0)
                                                           : m_fire.stateVersion())
                                                  .value;
    inputs.stateHash[PathTracer::kScene] = StateHash().add(m_sceneVersion).add(settings.useVertexColors).value;
    const PathTracerSettings& pt = settings.pathTracer;
    // The sample limit is not part of this: raising it continues the same accumulation.
    inputs.stateHash[PathTracer::kSettings] = StateHash()
                                                  .add(pt.samplesPerFrame)
                                                  .add(pt.maxBounces)
                                                  .add(pt.sunNee)
                                                  .add(pt.sunMis)
                                                  .add(pt.russianRoulette)
                                                  .add(pt.radianceClamp)
                                                  .add(pt.deterministic)
                                                  .add(pt.seed)
                                                  .add(pt.lightSampling)
                                                  .add(pt.environmentNee)
                                                  .add(pt.environmentNeeMaxBounce)
                                                  .add(pt.emissiveNee)
                                                  .add(pt.rouletteStartBounce)
                                                  .add(pt.risCandidates)
                                                  .add(PathTracer::debugMode(settings.debugView))
                                                  .add(settings.debugView == DebugView::PtSamples)
                                                  .value;

    m_stats.pathTracerFrameSamples = m_pathTracer.record(cmd, inputs, m_gpuProfiler);
    m_stats.pathTracerSamples = m_pathTracer.accumulatedSamples();

    if (clearDepth) {
        const VkPipelineStageFlags2 depthStages =
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        imageBarrier(cmd, m_depth.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = m_depth.view;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = {{0, 0}, m_swapchain.extent};
        rendering.layerCount = 1;
        rendering.pDepthAttachment = &depth;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdEndRendering(cmd);
    }
}

void Renderer::recordScreenshotCopy(VkCommandBuffer cmd, VkImage image) {
    const VkExtent2D extent = m_swapchain.extent;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(extent.width) * extent.height * 4;
    if (m_screenshotBuffer.size != bytes) {
        destroyBuffer(m_context, m_screenshotBuffer);
        m_screenshotBuffer = createBuffer(m_context, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu,
                                          "Screenshot Readback");
    }

    prof::GpuZone zone(m_gpuProfiler, cmd, "Screenshot Readback", kLabelUtility);
    imageBarrier(cmd, image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {extent.width, extent.height, 1};
    vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_screenshotBuffer.handle, 1, &region);

    m_screenshotExtent = extent;
    m_screenshotRecorded = true;
}

void Renderer::writeScreenshot() {
    const uint32_t width = m_screenshotExtent.width;
    const uint32_t height = m_screenshotExtent.height;
    VK_CHECK(vmaInvalidateAllocation(m_context.allocator, m_screenshotBuffer.allocation, 0, VK_WHOLE_SIZE));

    std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * 4);
    std::memcpy(pixels.data(), m_screenshotBuffer.mapped, pixels.size());
    const bool bgra = m_swapchain.format == VK_FORMAT_B8G8R8A8_SRGB || m_swapchain.format == VK_FORMAT_B8G8R8A8_UNORM;
    for (size_t i = 0; i < pixels.size(); i += 4) {
        if (bgra) std::swap(pixels[i], pixels[i + 2]);
        pixels[i + 3] = 255;
    }

    std::error_code ec;
    if (m_screenshotPath.has_parent_path()) std::filesystem::create_directories(m_screenshotPath.parent_path(), ec);
    // .jpg: compact frame sequences (quality benchmark captures); anything else PNG.
    const std::string extension = m_screenshotPath.extension().string();
    const int ok = extension == ".jpg" || extension == ".jpeg"
                       ? stbi_write_jpg(m_screenshotPath.string().c_str(), static_cast<int>(width), static_cast<int>(height), 4,
                                        pixels.data(), 92)
                       : stbi_write_png(m_screenshotPath.string().c_str(), static_cast<int>(width), static_cast<int>(height), 4,
                                        pixels.data(), static_cast<int>(width * 4));
    if (ok)
        LOG_INFO("renderer", "Screenshot written: '{}' ({}x{})", m_screenshotPath.string(), width, height);
    else
        LOG_ERROR("renderer", "Failed to write screenshot '{}'", m_screenshotPath.string());

    m_screenshotPath.clear();
    m_screenshotRecorded = false;
}

void Renderer::requestScreenshot(const std::filesystem::path& path) {
    if (!m_swapchain.supportsTransferSrc) {
        LOG_ERROR("renderer", "Screenshots are unavailable: the swapchain does not support TRANSFER_SRC");
        return;
    }
    m_screenshotPath = path;
}

void Renderer::recordFrame(Frame& frame, uint32_t imageIndex, const RenderView& view, const RenderSettings& settings,
                           bool drawDebug, const UiRecorder& ui) {
    CPU_PROFILE_SCOPE("Record Commands");
    VkCommandBuffer cmd = frame.commandBuffer;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(cmd, &begin));

    // Queries must be reset before they are written again, outside of a render pass.
    m_gpuProfiler.resetQueries(cmd);

    const VkImage swapchainImage = m_swapchain.images[imageIndex];
    const VkImageView swapchainView = m_swapchain.views[imageIndex];
    const VkExtent2D extent = m_swapchain.extent;
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(extent.width), static_cast<float>(extent.height), 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, extent};
    const VkPipelineStageFlags2 depthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

    // A colour-only (or colour + scene depth) rendering pass over the whole target.
    const auto beginPass = [&](VkImageView target, VkAttachmentLoadOp load, bool withDepth) {
        VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = target;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = load;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = m_depth.view;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = scissor;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        rendering.pDepthAttachment = withDepth ? &depth : nullptr;
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
    };

    {
        prof::GpuZone frameZone(m_gpuProfiler, cmd, "Frame", kLabelFrame);
        const VkDescriptorSet sets[2] = {frame.frameSet, m_sceneSet};

        // --- weather: transmittance, weather map, cloud shadows, sky cube ----------------------
        WeatherViewInputs weatherView;
        weatherView.viewProj = view.projection * view.view;
        weatherView.cameraPosition = view.position;
        weatherView.extent = extent;
        weatherView.sunAngularRadius = glm::radians(std::clamp(settings.sunAngularRadius, 0.05f, 10.0f));
        weatherView.rasterDepth = !m_plan.pathTraced;
        // Path tracer: the depth buffer only holds something (a clear) when debug lines follow.
        weatherView.depthContentValid = !m_plan.pathTraced || drawDebug;
        // Light shafts: the weather composite leaves the sunlit air near the camera to them.
        const bool volumetricRays = m_accel.valid() && m_geometrySet;
        const bool volumetrics = settings.debugView == DebugView::Lit && m_scene.valid() && (volumetricRays || !m_plan.pathTraced) &&
                                 m_volumetrics.active(settings.volumetrics, volumetricRays, m_plan.shadowMaps);
        if (volumetrics && settings.volumetrics.weatherAir && settings.weather.debugView == WeatherDebugView::None && settings.volumetrics.airSamples > 0)
            weatherView.airHandoverMetres = volumetricRays ? std::clamp(settings.volumetrics.range, 1.0f, 1000.0f)
                                                           : std::min(settings.volumetrics.range, 0.9f * settings.shadows.maxDistance);
        const bool weather = weatherActive(settings) &&
                             m_weather.recordPrepare(cmd, m_frameIndex, settings, weatherView, m_gpuProfiler);
        m_weatherPreparedThisFrame = weather;

        // --- shadow maps --------------------------------------------------------------------
        const bool shadows = m_plan.shadowMaps;
        if (shadows) {
            m_gpuProfiler.beginStatistics(cmd, prof::StatsScope::Shadows);
            m_shadows.record(cmd, m_scene, sets, settings.shadows, m_gpuProfiler, m_stats.shadowDrawCalls,
                             m_stats.shadowTriangles);
            m_gpuProfiler.endStatistics(cmd, prof::StatsScope::Shadows);
        }

        // --- volumetric fire: simulation, streaming, lighting -----------------------------------
        const FireViewInputs fireInputs = fireView(view, settings, weather);
        const bool fire = m_fire.recordPrepare(cmd, m_frameIndex, settings.fire, fireInputs, m_gpuProfiler);

        if (m_plan.pathTraced) {
            // --- path tracing into the HDR target -------------------------------------------
            recordPathTracing(cmd, frame, view, settings, drawDebug);
        } else {
        // --- scene pass into the HDR target -------------------------------------------------
        // The previous frame's tone mapping sampled the HDR image: write-after-read.
        imageBarrier(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, m_depth.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
        {
            const uint32_t mode = tonemapMode(settings.debugView);
            const glm::vec3 clear = mode == 0 ? settings.clearColor : glm::vec3(mode == 1 ? 0.02f : 0.0f);

            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = m_hdr.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            color.clearValue.color = {{clear.r, clear.g, clear.b, 1.0f}};
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            depth.imageView = m_depth.view;
            depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE; // debug geometry is depth-tested against it
            depth.clearValue.depthStencil = {1.0f, 0};
            // Colour attachments 1..3: the raster G-buffer (raster_gbuffer.h), cleared every frame.
            const auto gbuffer = m_gbuffer.beginScenePass(cmd);
            const VkRenderingAttachmentInfo colors[1 + RasterGBuffer::kAttachmentCount] = {color, gbuffer[0], gbuffer[1], gbuffer[2]};
            VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendering.renderArea = scissor;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1 + RasterGBuffer::kAttachmentCount;
            rendering.pColorAttachments = colors;
            rendering.pDepthAttachment = &depth;

            m_gpuProfiler.beginStatistics(cmd, prof::StatsScope::Scene);
            {
                prof::GpuZone zone(m_gpuProfiler, cmd, "Scene Pass", kLabelScene);
                vkCmdBeginRendering(cmd, &rendering);
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);
                drawScene(cmd, view, settings, m_plan.screenSpaceLighting ? ScenePart::OpaqueAndSky : ScenePart::All);
                vkCmdEndRendering(cmd);
            }
            m_gpuProfiler.endStatistics(cmd, prof::StatsScope::Scene);
        }
        const bool ssl = m_plan.screenSpaceLighting;
        imageBarrier(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        // --- G-buffer: Hi-Z pyramid, optional G-buffer debug view -----------------------------
        {
            RasterGBuffer::PostSceneParams post;
            post.debug = gbufferDebugMode(settings.debugView);
            post.hizLevel = settings.hybrid.hizDebugLevel;
            post.invViewProj = glm::inverse(view.projection * view.view);
            post.cameraPosition = view.position;
            m_gbuffer.recordPostScene(cmd, post, m_gpuProfiler);
        }
        // --- hybrid stage 2: screen-space indirect light and reflections, then the transparent
        //     surfaces over the resolved opaque image -----------------------------------------
        if (ssl) {
            ScreenSpaceLighting::FrameParams params;
            params.settings = &settings.hybrid;
            params.debug = sslDebugMode(settings.debugView);
            params.view = view.view;
            params.projection = view.projection;
            params.prevViewProj = m_frameMotionPrevViewProj;
            params.cameraPosition = view.position;
            params.preExposure = preExposureScale(exposureEv(settings), !weatherActive(settings));
            params.frameNumber = m_frameNumber;
            params.gbufferHistory = m_gbuffer.historyValid();
            params.gbufferParity = m_gbuffer.parity();
            params.frameSet = frame.frameSet;
            params.weatherSet = m_sceneWeatherShading ? m_weather.descriptorSet(m_frameIndex) : VK_NULL_HANDLE;
            {
                prof::GpuZone zone(m_gpuProfiler, cmd, "Screen-Space Lighting", kLabelScene);
                m_ssl.record(cmd, params, m_gpuProfiler);
            }
            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = m_hdr.view;
            color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            depth.imageView = m_depth.view;
            depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            // The pipelines declare the G-buffer attachments; transparent draws do not write them.
            const auto late = m_gbuffer.beginLateScenePass(cmd);
            const VkRenderingAttachmentInfo colors[1 + RasterGBuffer::kAttachmentCount] = {color, late[0], late[1], late[2]};
            VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendering.renderArea = scissor;
            rendering.layerCount = 1;
            rendering.colorAttachmentCount = 1 + RasterGBuffer::kAttachmentCount;
            rendering.pColorAttachments = colors;
            rendering.pDepthAttachment = &depth;
            {
                prof::GpuZone zone(m_gpuProfiler, cmd, "Transparent Pass", kLabelScene);
                vkCmdBeginRendering(cmd, &rendering);
                vkCmdSetViewport(cmd, 0, 1, &viewport);
                vkCmdSetScissor(cmd, 0, 1, &scissor);
                drawScene(cmd, view, settings, ScenePart::Transparent);
                vkCmdEndRendering(cmd);
            }
            imageBarrier(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        } // rasterized scene pass

        // --- weather composite: sky, aerial perspective, precipitation ----------------------
        // Not over debug views, and not over a converged reference image (it would apply twice).
        if (weather && settings.debugView == DebugView::Lit && (!m_plan.pathTraced || m_stats.pathTracerFrameSamples > 0))
            m_weather.recordComposite(cmd, m_frameIndex, settings, weatherView, m_gpuProfiler);
        // --- light shafts in dust, haze and the weather's air ------------------------------------
        if (volumetrics && (!m_plan.pathTraced || m_stats.pathTracerFrameSamples > 0)) {
            VolumetricInputs in;
            in.viewProj = view.projection * view.view;
            in.cameraPosition = view.position;
            in.exposureEv = exposureEv(settings);
            in.preExposure = fireInputs.preExposure;
            in.worldScale = settings.worldScale;
            static const auto start = std::chrono::steady_clock::now();
            in.time = std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
            in.airRangeMetres = weatherView.airHandoverMetres;
            in.frameNumber = m_frameNumber;
            in.sceneVersion = m_sceneVersion;
            in.rasterDepth = !m_plan.pathTraced;
            in.rayTraced = volumetricRays;
            in.shadowMaps = m_plan.shadowMaps;
            in.weather = weather;
            in.environment = m_environment.loaded();
            in.frameSet = frame.frameSet;
            in.sceneSet = m_sceneSet;
            in.geometrySet = m_geometrySet;
            in.weatherSet = m_weather.descriptorSet(m_frameIndex);
            in.lightDirection = glm::normalize(sunDirection(settings));
            m_volumetrics.record(cmd, m_frameIndex, settings.volumetrics, in, m_gpuProfiler);
        }
        // --- fire, smoke and heat haze over it ------------------------------------------------
        if (fire && settings.debugView == DebugView::Lit && (!m_plan.pathTraced || m_stats.pathTracerFrameSamples > 0))
            m_fire.recordComposite(cmd, m_frameIndex, fireInputs, m_gpuProfiler);

        // --- optional HDR readback (automated image comparisons) ----------------------------
        if (m_hdrReadbackRequested) {
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(extent.width) * extent.height * 8;
            if (m_hdrReadbackBuffer.size != bytes) {
                destroyBuffer(m_context, m_hdrReadbackBuffer);
                m_hdrReadbackBuffer = createBuffer(m_context, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu,
                                                   "HDR Readback");
            }
            imageBarrier(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
                         VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyImageToBuffer(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_hdrReadbackBuffer.handle, 1, &region);
            imageBarrier(cmd, m_hdr.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            m_hdrReadbackRecorded = true;
            m_hdrReadback.width = extent.width;
            m_hdrReadback.height = extent.height;
        }

        // --- the camera's lens: bloom, flare, vignette (its own image; the HDR target stays) -----
        const bool optics = settings.optics.enabled && m_optics.available() && settings.debugView == DebugView::Lit;
        if (optics) {
            CameraOpticsInputs in;
            in.viewProj = view.projection * view.view;
            in.cameraPosition = view.position;
            in.sunDirection = fireInputs.sunDirection;
            in.sunIrradiance = sunIrradiance(settings);
            if (weather && m_weather.lightingFeedback().valid) in.cloudTransmittance = m_weather.lightingFeedback().localSunVisibility;
            in.sunAngularRadius = glm::radians(std::clamp(settings.sunAngularRadius, 0.05f, 10.0f));
            in.tanHalfFovY = std::tan(0.5f * view.fovY);
            in.aspect = view.aspect;
            in.preExposure = fireInputs.preExposure;
            in.rayTraced = m_accel.valid() && m_geometrySet;
            in.depthValid = !m_plan.pathTraced;
            in.frameSet = frame.frameSet;
            in.sceneSet = m_sceneSet;
            in.geometrySet = m_geometrySet;
            if (fire) {
                in.fireView = m_fire.filteredView();
                in.fireRect = m_fire.filteredRect();
                in.fireSize = m_fire.filteredSize();
            }
            m_optics.record(cmd, m_frameIndex, settings.optics, in, m_gpuProfiler);
        }

        // --- post processing into the swapchain image ---------------------------------------
        // The source stage matches the acquire semaphore's wait stage, so the transition
        // happens after the image has actually been acquired.
        imageBarrier(cmd, swapchainImage, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        TonemapParams tonemap;
        tonemap.opticsInput = optics;
        tonemap.exposure = std::exp2(exposureEv(settings)) / preExposureScale(exposureEv(settings), m_plan.pathTraced || !weatherActive(settings));
        tonemap.nightVisionCdPerUnit = weatherActive(settings) && settings.weather.nightVision ? kLuxPerRendererUnit : 0.0f;
        tonemap.tonemapper = static_cast<uint32_t>(settings.tonemapper);
        tonemap.mode = m_plan.pathTraced ? (PathTracer::isDebugOutput(settings.debugView) ? 1u : 0u)
                                         : tonemapMode(settings.debugView);
        // FXAA is a filter for rasterized edges. The path tracer anti-aliases by accumulating
        // jittered samples, and FXAA would only smear its noise - it is never applied there.
        if (settings.fxaa && !m_plan.pathTraced) {
            imageBarrier(cmd, m_ldr.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            {
                prof::GpuZone zone(m_gpuProfiler, cmd, "Tonemap", kLabelPost);
                beginPass(m_ldr.view, VK_ATTACHMENT_LOAD_OP_DONT_CARE, false);
                m_post.recordTonemap(cmd, tonemap, true);
                vkCmdEndRendering(cmd);
            }
            imageBarrier(cmd, m_ldr.handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            {
                prof::GpuZone zone(m_gpuProfiler, cmd, "FXAA", kLabelPost);
                beginPass(swapchainView, VK_ATTACHMENT_LOAD_OP_DONT_CARE, false);
                m_post.recordFxaa(cmd, extent);
                vkCmdEndRendering(cmd);
            }
        } else {
            prof::GpuZone zone(m_gpuProfiler, cmd, "Tonemap", kLabelPost);
            beginPass(swapchainView, VK_ATTACHMENT_LOAD_OP_DONT_CARE, false);
            m_post.recordTonemap(cmd, tonemap, false);
            vkCmdEndRendering(cmd);
        }

        // --- debug pass: lines, text, overlay and shadow map previews ------------------------
        // Skipped entirely (no pass, no draws) when there is nothing to show.
        const bool preview = settings.shadowMapPreview && shadows;
        if (drawDebug || preview) {
            CPU_PROFILE_SCOPE("Record Debug Draws");
            prof::GpuZone zone(m_gpuProfiler, cmd, "Debug Draw", kLabelUtility);
            beginPass(swapchainView, VK_ATTACHMENT_LOAD_OP_LOAD, true);
            if (preview) m_post.recordShadowPreview(cmd, extent, m_shadows.cascadeCount());
            if (drawDebug) m_debugRenderer.draw(cmd, m_frameIndex, view.projection * view.view, extent);
            vkCmdEndRendering(cmd);
        }

        // --- developer UI -------------------------------------------------------------------
        if (ui) {
            CPU_PROFILE_SCOPE("Record Developer UI");
            prof::GpuZone zone(m_gpuProfiler, cmd, "Developer UI", kLabelUtility);
            beginPass(swapchainView, VK_ATTACHMENT_LOAD_OP_LOAD, false);
            ui(cmd);
            vkCmdEndRendering(cmd);
        }

        // --- present / readback -------------------------------------------------------------
        VkImageLayout finalOldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkPipelineStageFlags2 finalSrcStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkAccessFlags2 finalSrcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        if (!m_screenshotPath.empty()) {
            recordScreenshotCopy(cmd, swapchainImage);
            finalOldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            finalSrcStage = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            finalSrcAccess = VK_ACCESS_2_TRANSFER_READ_BIT;
        }
        imageBarrier(cmd, swapchainImage, finalOldLayout, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, finalSrcStage, finalSrcAccess,
                     VK_PIPELINE_STAGE_2_NONE, 0);
    }
    VK_CHECK(vkEndCommandBuffer(cmd));
    m_gpuProfiler.endFrame();
}

// Swapchain out-of-date / suboptimal results (window resized, minimized, display changes): logged,
// at most once per second so a repeating result cannot flood the log.
void Renderer::noteSwapchainResult(const char* call, VkResult result) {
    ++m_swapchainResults;
    const double now = core::logSeconds();
    if (now - m_lastSwapchainNote < 1.0) return;
    m_lastSwapchainNote = now;
    LOG_INFO("swapchain", "{} returned {} (swapchain recreated next frame; {} such results so far)", call, vkResultToString(result),
             m_swapchainResults);
}

bool Renderer::renderFrame(const RenderView& view, const RenderSettings& settings, const dbg::DebugDraw* debugDraw,
                           const UiRecorder& ui) {
    CPU_PROFILE_SCOPE("Render");
    if (m_window.minimized()) return false;
    if (m_window.consumeResized()) m_swapchainDirty = true;
    if (m_swapchainDirty) {
        CPU_PROFILE_SCOPE("Recreate Swapchain");
        recreateSwapchain();
    }
    applySettingChanges(settings);

    VkDevice device = m_context.device;
    Frame& frame = m_frames[m_frameIndex];

    if (m_context.gpuDiagnostics)
        LOG_INFO("gpu-diag", "CPU frame {} slot {} waiting for previous slot fence (not GPU execution)", m_frameNumber, m_frameIndex);

    // Wait until the GPU has finished the previous use of this frame slot.
    {
        CPU_PROFILE_IDLE_SCOPE("Wait For GPU");
        core::watchdogStage("renderer: wait for the frame fence (GPU)");
        waitForFrameFence(device, frame.inFlight, "frame", &m_breadcrumbs);
    }
    if (m_context.gpuDiagnostics) {
        LOG_INFO("gpu-diag", "CPU frame {} slot {} previous fence completed; markers before reuse: {}",
                 m_frameNumber, m_frameIndex, m_breadcrumbs.report());
    }

    uint32_t imageIndex = 0;
    {
        CPU_PROFILE_IDLE_SCOPE("Acquire Image");
        core::watchdogStage("renderer: vkAcquireNextImageKHR");
        // Bounded like the fence wait: a hung GPU or compositor must not freeze the program in an
        // infinite wait (5 s slices, 20 s in total).
        VkResult acquire = VK_TIMEOUT;
        for (int slice = 0; slice < 4 && (acquire == VK_TIMEOUT || acquire == VK_NOT_READY); ++slice) {
            acquire = vkAcquireNextImageKHR(device, m_swapchain.handle, 5'000'000'000ull, frame.imageAvailable, VK_NULL_HANDLE,
                                            &imageIndex);
            if (acquire == VK_TIMEOUT || acquire == VK_NOT_READY)
                LOG_WARN("renderer", "No swapchain image after {} s", 5 * (slice + 1));
        }
        if (acquire == VK_TIMEOUT || acquire == VK_NOT_READY) {
            LOG_ERROR("renderer", "No swapchain image within 20 s: treating the GPU as hung");
            exitAfterGpuHang("acquire swapchain image");
        }
        if (acquire == VK_ERROR_OUT_OF_DATE_KHR) {
            noteSwapchainResult("vkAcquireNextImageKHR", acquire);
            m_swapchainDirty = true;
            return false;
        }
        if (acquire == VK_SUBOPTIMAL_KHR) {
            noteSwapchainResult("vkAcquireNextImageKHR", acquire);
            m_swapchainDirty = true; // still presentable; recreate at the start of the next frame
        }
        else
            VK_CHECK(acquire);
    }

    core::watchdogStage("renderer: record command buffer");
    // Only reset the fence once we are certain to submit work that signals it again.
    VK_CHECK(vkResetFences(device, 1, &frame.inFlight));
    VK_CHECK(vkResetCommandPool(device, frame.commandPool, 0));

    // The slot's previous submission has finished: its GPU timings can be read without
    // waiting, and its debug vertex buffers can be overwritten.
    m_gpuProfiler.beginFrame(m_frameIndex);
    if (m_context.gpuDiagnostics) {
        LOG_INFO("gpu-diag", "CPU frame {} collecting previous use of slot {}; following timings are completed work only",
                 m_frameNumber, m_frameIndex);
        m_gpuProfiler.dumpToLog("completed slot timestamps; unavailable scopes omitted; never the hung frame");
    }
    m_breadcrumbs.beginFrame(m_frameIndex, m_frameNumber);
    bool drawDebug = false;
    if (debugDraw && !debugDraw->empty()) {
        CPU_PROFILE_SCOPE("Upload Debug Geometry");
        drawDebug = m_debugRenderer.upload(m_frameIndex, *debugDraw);
    }

    m_stats = {};

    // --- what this frame does -------------------------------------------------------------------
    {
        const bool rayTracing = m_accel.valid();
        const DebugView debugView = settings.debugView;
        m_plan = {};
        m_plan.pathTraced = settings.renderMode == RenderMode::PathTraced && rayTracing && m_pathTracer.available() &&
                            m_scene.valid();
        // Weather: no shadow pass while the key light delivers nothing on the ground (a moonless night:
        // the key light is the Sun far below the horizon) - the cascades would be rendered from below the
        // ground for a light of zero irradiance (measured 9-12 ms instead of ~1 ms on the roof view).
        bool keyLightLit = true;
        if (weatherActive(settings)) {
            const weather::WeatherFrame& wf = *settings.weatherFrame;
            const glm::vec3 e = wf.keyLightIrradiance;
            keyLightLit = (0.2126f * e.x + 0.7152f * e.y + 0.0722f * e.z) * std::max(wf.keyLightDirection.y, 0.0f) > 1e-10f;
        }
        const bool shadowsOn = settings.shadows.enabled && m_scene.valid() && !m_plan.pathTraced && keyLightLit;
        const ShadowTechnique technique = rayTracing ? settings.shadows.technique : ShadowTechnique::ShadowMaps;
        // Debug views can ask for a technique the settings do not use (and for both at once).
        m_plan.rayShadows = shadowsOn && rayTracing && debugView != DebugView::ShadowCascades &&
                            (technique != ShadowTechnique::ShadowMaps || debugView == DebugView::ShadowDifference ||
                             debugView == DebugView::RtShadow);
        m_plan.shadowMaps = shadowsOn && debugView != DebugView::RtShadow &&
                            (technique != ShadowTechnique::RayTraced || debugView == DebugView::ShadowDifference ||
                             debugView == DebugView::ShadowCascades);
        m_plan.compare = m_plan.rayShadows && m_plan.shadowMaps && technique == ShadowTechnique::Compare &&
                         debugView != DebugView::ShadowDifference;
        m_plan.parallax = settings.parallax.enabled && m_scene.heightMappedMaterialCount > 0 && !m_plan.pathTraced;
        // Hybrid stage 2 (screen-space indirect lighting and reflections): PBR shading, the lit
        // view or one of its own debug views.
        m_plan.screenSpaceLighting = settings.renderMode == RenderMode::Hybrid && !m_plan.pathTraced && m_scene.valid() &&
                                     m_ssl.ready() && kPbrAvailable && settings.shadingModel == ShadingModel::Pbr &&
                                     !settings.wireframe &&
                                     (debugView == DebugView::Lit || sslDebugMode(debugView) != ScreenSpaceLighting::DebugMode::None);

        if (m_plan.pathTraced && !m_wasPathTraced) m_pathTracer.reset("switched to path tracing");
        m_wasPathTraced = m_plan.pathTraced;
        m_stats.pathTraced = m_plan.pathTraced;
        m_stats.shadowMapsRendered = m_plan.shadowMaps;
        m_stats.rayTracedShadows = m_plan.rayShadows;
        m_stats.parallaxMapping = m_plan.parallax;
    }

    if (m_plan.shadowMaps) {
        CPU_PROFILE_SCOPE("Fit Shadow Cascades");
        ShadowCameraInfo camera{view.view, view.fovY, view.aspect, view.nearZ, view.farZ};
        m_shadows.update(camera, settings.shadows, sunDirection(settings), m_sceneBounds);
    }
    updateUniforms(frame, view, settings);
    try {
        recordFrame(frame, imageIndex, view, settings, drawDebug, ui);
    } catch (const RayReconstructionError& e) {
        // The command buffer may contain partial NGX work and is still recording: discard it
        // (never submitted; the fence stays unsignalled until the submit below), disable DLSS-RR
        // and record the same frame again with the custom denoiser. Only work recorded before the
        // path tracer (weather prepare) runs twice; nothing after it was recorded.
        LOG_ERROR("dlss", "DLSS Ray Reconstruction failed in frame {} [stage: {}]: {}. Discarding the unsubmitted command "
                  "buffer and re-recording the frame with the custom denoiser.",
                  m_frameNumber, e.stage(), e.what());
        core::logCommit();
        VK_CHECK(vkResetCommandPool(device, frame.commandPool, 0));
        m_pathTracer.disableRayReconstruction(std::string(e.stage()) + ": " + e.what());
        m_gpuProfiler.beginFrame(m_frameIndex);
        m_breadcrumbs.beginFrame(m_frameIndex, m_frameNumber);
        recordFrame(frame, imageIndex, view, settings, drawDebug, ui);
        LOG_INFO("dlss", "Frame {} re-recorded with the custom denoiser", m_frameNumber);
    }
    if (m_context.gpuDiagnostics) {
        LOG_INFO("gpu-diag", "CPU frame {} slot {} recorded; image {} backend {} rrActive {} validation {} errors {} warnings {}; submitting",
                 m_frameNumber, m_frameIndex, imageIndex, denoiserBackendName(settings.pathTracer.denoiser.backend),
                 m_pathTracer.rayReconstructionActive(), m_context.validationEnabled,
                 m_context.validationErrors.load(), m_context.validationWarnings.load());
        core::logCommit(); // opt-in evidence durability; no GPU wait
    }

    VkSemaphoreSubmitInfo waitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    waitInfo.semaphore = frame.imageAvailable;
    waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphoreSubmitInfo signalInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    signalInfo.semaphore = m_renderFinished[imageIndex];
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cmdInfo.commandBuffer = frame.commandBuffer;

    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.waitSemaphoreInfoCount = 1;
    submit.pWaitSemaphoreInfos = &waitInfo;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signalInfo;
    {
        CPU_PROFILE_SCOPE("Submit");
        core::watchdogStage("renderer: vkQueueSubmit2");
        VK_CHECK(vkQueueSubmit2(m_context.graphicsQueue, 1, &submit, frame.inFlight));
        if (m_context.gpuDiagnostics) LOG_INFO("gpu-diag", "CPU frame {} submit returned VK_SUCCESS (not GPU completion)", m_frameNumber);
    }

    {
        // With vsync on, the present call is where the frame waits for the display.
        CPU_PROFILE_IDLE_SCOPE("Present");
        core::watchdogStage("renderer: vkQueuePresentKHR");
        VkPresentInfoKHR present{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        present.waitSemaphoreCount = 1;
        present.pWaitSemaphores = &m_renderFinished[imageIndex];
        present.swapchainCount = 1;
        present.pSwapchains = &m_swapchain.handle;
        present.pImageIndices = &imageIndex;
        const VkResult presentResult = vkQueuePresentKHR(m_context.graphicsQueue, &present);
        if (m_context.gpuDiagnostics)
            LOG_INFO("gpu-diag", "CPU frame {} present returned {} (not proof of scanout)", m_frameNumber, vkResultToString(presentResult));
        if (presentResult == VK_ERROR_OUT_OF_DATE_KHR || presentResult == VK_SUBOPTIMAL_KHR) {
            noteSwapchainResult("vkQueuePresentKHR", presentResult);
            m_swapchainDirty = true;
        }
        else
            VK_CHECK(presentResult);
    }

    if (m_hdrReadbackRecorded) {
        CPU_PROFILE_IDLE_SCOPE("HDR Readback");
        waitForFrameFence(device, frame.inFlight, "HDR readback", &m_breadcrumbs);
        VK_CHECK(vmaInvalidateAllocation(m_context.allocator, m_hdrReadbackBuffer.allocation, 0, VK_WHOLE_SIZE));
        const uint16_t* half = static_cast<const uint16_t*>(m_hdrReadbackBuffer.mapped);
        const size_t pixels = static_cast<size_t>(m_hdrReadback.width) * m_hdrReadback.height;
        m_hdrReadback.rgb.resize(pixels * 3);
        for (size_t i = 0; i < pixels; ++i)
            for (int c = 0; c < 3; ++c) m_hdrReadback.rgb[i * 3 + c] = glm::unpackHalf1x16(half[i * 4 + c]);
        m_hdrReadbackRecorded = false;
        m_hdrReadbackRequested = false;
        m_hdrReadbackFrame = m_frameNumber;
    }

    if (m_screenshotRecorded) {
        CPU_PROFILE_IDLE_SCOPE("Screenshot Readback");
        // One-off stall: the readback buffer is only valid once this frame has executed.
        waitForFrameFence(device, frame.inFlight, "screenshot", &m_breadcrumbs);
        writeScreenshot();
    }

    m_frameIndex = (m_frameIndex + 1) % kFramesInFlight;
    ++m_frameNumber;
    return true;
}

} // namespace gfx
