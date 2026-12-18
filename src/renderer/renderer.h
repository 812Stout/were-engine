// Frame rendering: swapchain management, per-frame resources, pipelines and draw submission.
//
// Frame structure (each step is a labelled region for RenderDoc and a GPU timer scope):
//
//   Shadows (cascades 0..3)        depth only, into the shadow map array (when shadow maps are used)
//   Scene Pass -> HDR target       opaque, sky, transparent (linear RGBA16F); sun shadows from
//                                  the shadow maps or from ray queries against the scene TLAS
//     or
//   Path Tracing -> HDR target     ray dispatch + accumulation (RenderMode::PathTraced)
//   Tonemap (-> FXAA)              exposure + tone curve, optional FXAA, into the swapchain
//   Debug Draw                     debug lines/text/overlay, shadow map previews
//   Developer UI                   Dear ImGui, when shown
//
// Hardware ray tracing is optional: without it the renderer behaves as before (shadow maps,
// rasterization only) and the ray tracing settings are ignored.
#pragma once

#include "core/math.h"
#include "debug/debug_renderer.h"
#include "debug/gpu_profiler.h"
#include "debug/image_metrics.h"
#include "renderer/acceleration_structures.h"
#include "renderer/environment.h"
#include "renderer/gpu_breadcrumbs.h"
#include "renderer/gpu_resources.h"
#include "renderer/gpu_scene.h"
#include "renderer/path_tracer.h"
#include "renderer/raster_gbuffer.h"
#include "renderer/screen_space_lighting.h"
#include "renderer/post_process.h"
#include "renderer/render_settings.h"
#include "renderer/shadow_maps.h"
#include "renderer/swapchain.h"
#include "renderer/camera_optics.h"
#include "renderer/volumetric_lighting.h"
#include "renderer/fire_renderer.h"
#include "renderer/weather_renderer.h"

#include <array>
#include <filesystem>
#include <functional>
#include <vector>

namespace core {
class Window;
}
namespace scene {
struct Scene;
}

namespace gfx {

class VulkanContext;

constexpr uint32_t kFramesInFlight = 2;
constexpr uint32_t kMaxPointLights = 32;
constexpr uint32_t kMaxBindlessTextures = 4096;
// Texture slots the scene descriptor set reserves beyond the loaded scene's textures, for
// textures assigned at runtime (height maps, test materials).
constexpr uint32_t kTextureSlotHeadroom = 64;
// True once shaders/pbr_brdf.glsl defines PBR_BRDF_IMPLEMENTED 1 (CMake reads the file).
constexpr bool kPbrAvailable = SPZ_PBR_BRDF_IMPLEMENTED != 0;

struct RenderView {
    glm::mat4 view{1.0f};
    glm::mat4 projection{1.0f};
    glm::vec3 position{0.0f};
    float fovY = 1.0f;
    float aspect = 1.0f;
    float nearZ = 0.1f;
    float farZ = 1000.0f;
};

// Optional work recorded after the debug pass, in its own colour-only rendering pass on the
// swapchain image (the developer UI).
using UiRecorder = std::function<void(VkCommandBuffer)>;

struct GpuMemoryBreakdown {
    uint64_t textures = 0;
    uint64_t geometry = 0;
    uint64_t shadowMaps = 0;
    uint64_t environment = 0;
    uint64_t renderTargets = 0; // HDR, FXAA input, depth
    uint64_t accelerationStructures = 0; // BLAS + TLAS + instance buffer + geometry table
    uint64_t pathTracer = 0;             // sample/accumulation images, denoiser images, SBT, light tables
    uint64_t fire = 0;                   // simulations, streamed VDB frames, screen images
};

class Renderer {
public:
    static constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

    Renderer(VulkanContext& context, core::Window& window, const std::filesystem::path& shaderDirectory,
             const dbg::DebugFont& debugFont, bool vsync, const RtGuardOptions& rtGuard = {});
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    // Uploads the scene to the GPU. The CPU scene is not referenced afterwards.
    void setScene(const scene::Scene& scene);
    // Re-uploads the scene's textures after their CPU data changed (size cap, compression).
    void reloadSceneTextures(const scene::Scene& scene);
    // Material inspector: rewrites one material's factors (textures stay) in the GPU material
    // buffer. Both renderers see it next frame; the path tracer's accumulation restarts.
    void updateMaterial(uint32_t index, const scene::Material& material);
    bool sceneHasTransmission() const { return m_sceneTransmission; }
    // Loads an HDR environment (equirectangular .hdr) for the sky and ambient lighting.
    bool loadEnvironment(const std::filesystem::path& path);

    // Renders and presents one frame. Returns false when the frame was skipped (window
    // minimized or the swapchain had to be recreated). Debug geometry (lines, text, overlay)
    // is drawn on top in its own pass; pass nullptr or an empty DebugDraw to skip that pass.
    bool renderFrame(const RenderView& view, const RenderSettings& settings, const dbg::DebugDraw* debugDraw = nullptr,
                     const UiRecorder& ui = {});

    // The next presented frame is written to 'path' as PNG (blocks for that one frame).
    void requestScreenshot(const std::filesystem::path& path);
    bool screenshotPending() const { return !m_screenshotPath.empty(); }
    // The next frame's HDR target (before tone mapping) is read back into hdrReadback() as linear
    // float RGB (blocks for that one frame). For automated image comparisons.
    void requestHdrReadback() { m_hdrReadbackRequested = true; }
    bool hdrReadbackPending() const { return m_hdrReadbackRequested; }
    const dbg::HdrImage& hdrReadback() const { return m_hdrReadback; }
    uint64_t hdrReadbackFrame() const { return m_hdrReadbackFrame; }

    void setVsync(bool vsync);
    bool vsync() const { return m_vsync; }

    const RenderStats& stats() const { return m_stats; }
    // Temporal history of the raster G-buffer (tests): resets so far, the last reason, and how many
    // raster frames had their motion vectors zeroed because of a reset.
    uint32_t historyResets() const { return m_gbuffer.invalidationCount(); }
    const std::string& lastHistoryReset() const { return m_gbuffer.lastInvalidation(); }
    uint64_t motionResets() const { return m_motionResets; }
    const Swapchain& swapchain() const { return m_swapchain; }
    const GpuScene& gpuScene() const { return m_scene; }
    const ShadowMaps& shadows() const { return m_shadows; }
    const Environment& environment() const { return m_environment; }
    const WeatherRenderer& weatherRenderer() const { return m_weather; }
    FireRenderer& fireRenderer() { return m_fire; }
    WeatherRenderer& weatherRenderer() { return m_weather; }
    // Weather renders this frame (enabled, simulated state present, passes available).
    bool weatherActive(const RenderSettings& settings) const;
    // Exposure in EV this frame: the setting plus the weather's auto exposure.
    float exposureEv(const RenderSettings& settings) const;
    float defaultLightIntensity(const RenderSettings& settings) const;
    VkExtent2D extent() const { return m_swapchain.extent; }
    uint64_t frameNumber() const { return m_frameNumber; }
    prof::GpuProfiler& gpuProfiler() { return m_gpuProfiler; }
    const prof::GpuProfiler& gpuProfiler() const { return m_gpuProfiler; }
    GpuMemoryBreakdown memoryBreakdown() const;

    // Hardware ray tracing: available when the device supports it and the scene's acceleration
    // structures exist. Ray-traced shadows and path tracing fall back to rasterization otherwise.
    bool rayTracingAvailable() const { return m_accel.valid(); }
    const AccelerationStats& accelerationStats() const { return m_accel.stats(); }
    const PathTracer& pathTracer() const { return m_pathTracer; }
    // Restarts the path tracer's accumulation (the UI's reset button).
    void resetPathTracer(const char* reason) {
        if (m_pathTracer.available()) m_pathTracer.reset(reason);
    }
    uint32_t emissiveTriangleCount() const { return m_emissiveTriangleCount; }
    uint32_t fixtureLightCount() const { return m_fixtureLights; }
    uint32_t pointLightCount() const { return static_cast<uint32_t>(m_pointLights.size()); }
    // Textures the scene descriptor set can hold (loaded textures plus headroom).
    uint32_t sceneTextureCapacity() const { return m_sceneTextureCapacity; }

    // Direction towards the sun used for lighting and shadows with these settings.
    glm::vec3 sunDirection(const RenderSettings& settings) const;
    // Sun irradiance at normal incidence (RGB) used for lighting with these settings.
    glm::vec3 sunIrradiance(const RenderSettings& settings) const;
    // Sky light and cloud statistics the GPU measured (weather on): fed back to the WeatherSystem.
    const weather::GpuLightingFeedback& weatherLightingFeedback() const { return m_weather.lightingFeedback(); }
    bool hasSceneSun() const { return m_haveSceneSun; }
    glm::vec3 sceneSunDirection() const { return m_sceneSunDirection; }
    VkFormat depthFormat() const { return m_depthFormat; }

private:
    struct Frame {
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        VkFence inFlight = VK_NULL_HANDLE;
        Buffer uniforms;
        VkDescriptorSet frameSet = VK_NULL_HANDLE;
    };

    struct PointLight {
        glm::vec3 position;
        glm::vec3 color;
        float intensity;
        float range;
    };

    void destroy();
    void createFrames();
    void createDescriptors();
    void createPipelines();
    void destroyScenePipelines();
    void writeSceneDescriptors();
    void writeFrameDescriptors();
    void createSwapchainResources();
    void destroySwapchainResources();
    void recreateSwapchain();
    void applySettingChanges(const RenderSettings& settings);
    uint64_t weatherLightingHash(const RenderSettings& settings) const;

    void updateUniforms(Frame& frame, const RenderView& view, const RenderSettings& settings);
    void recordPathTracing(VkCommandBuffer cmd, Frame& frame, const RenderView& view, const RenderSettings& settings,
                           bool clearDepth);
    void recordFrame(Frame& frame, uint32_t imageIndex, const RenderView& view, const RenderSettings& settings,
                     bool drawDebug, const UiRecorder& ui);
    // Which part of the scene a scene pass draws: everything, or (hybrid with screen-space
    // lighting) the opaque surfaces and sky before the indirect resolve, the transparent ones after.
    enum class ScenePart { All, OpaqueAndSky, Transparent };
    void drawScene(VkCommandBuffer cmd, const RenderView& view, const RenderSettings& settings, ScenePart part = ScenePart::All);
    void drawItems(VkCommandBuffer cmd, const std::vector<const DrawItem*>& items, uint32_t drawFlags = 0);
    void recordScreenshotCopy(VkCommandBuffer cmd, VkImage image);
    void writeScreenshot();

    VulkanContext& m_context;
    core::Window& m_window;
    std::filesystem::path m_shaderDirectory;

    Swapchain m_swapchain;
    bool m_vsync = true;
    bool m_swapchainDirty = false;
    Image m_hdr;   // scene colour, linear HDR
    Image m_ldr;   // tone-mapped colour for FXAA
    Image m_depth;
    VkFormat m_depthFormat = VK_FORMAT_UNDEFINED;
    std::vector<VkSemaphore> m_renderFinished; // one per swapchain image

    std::array<Frame, kFramesInFlight> m_frames{};
    uint32_t m_frameIndex = 0;
    uint64_t m_frameNumber = 0;

    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_frameSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_sceneSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_geometrySetLayout = VK_NULL_HANDLE; // set 2: geometry for ray tracing (RT devices only)
    VkDescriptorSet m_sceneSet = VK_NULL_HANDLE;
    VkDescriptorSet m_geometrySet = VK_NULL_HANDLE;
    uint32_t m_sceneTextureCapacity = 0;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_weatherPipelineLayout = VK_NULL_HANDLE; // scene layout + weather set 3
    VkDescriptorSetLayout m_emptySetLayout = VK_NULL_HANDLE;    // set 2 placeholder without ray tracing
    bool m_weatherPreparedThisFrame = false;
    // The scene pipelines exist once per fragment shader variant. A frame binds the leanest
    // variant that covers what it does: ray query and parallax code that is compiled in costs
    // time even when no fragment executes it (measured on Sponza at 1080p: 0.06 ms and 0.14 ms
    // of a 1.2 ms scene pass). The ray query variants only exist with hardware ray tracing.
    enum MeshVariant : uint32_t { kMeshVariantRayQueries = 1, kMeshVariantParallax = 2, kMeshVariantCount = 4 };
    struct MeshPipelines {
        VkPipeline opaque = VK_NULL_HANDLE;     // legacy shading (mesh.frag)
        VkPipeline blend = VK_NULL_HANDLE;
        VkPipeline wireframe = VK_NULL_HANDLE;
        VkPipeline pbrOpaque = VK_NULL_HANDLE;  // mesh_pbr.frag
        VkPipeline pbrBlend = VK_NULL_HANDLE;
        VkPipeline pbrOpaqueWx = VK_NULL_HANDLE; // mesh_pbr*_wx.frag (weather set 3, m_weatherPipelineLayout)
        VkPipeline pbrBlendWx = VK_NULL_HANDLE;
    };
    std::array<MeshPipelines, kMeshVariantCount> m_meshPipelines;
    VkPipeline m_skyPipeline = VK_NULL_HANDLE;
    VkPipeline m_overdrawPipeline = VK_NULL_HANDLE;

    GpuScene m_scene;
    core::AABB m_sceneBounds;
    std::vector<PointLight> m_pointLights;
    bool m_haveSceneSun = false;
    glm::vec3 m_sceneSunDirection{0.0f, 1.0f, 0.0f};

    ShadowMaps m_shadows;
    Environment m_environment;
    WeatherRenderer m_weather;
    FireRenderer m_fire;
    CameraOptics m_optics;
    VolumetricLighting m_volumetrics;
    FireViewInputs fireView(const RenderView& view, const RenderSettings& settings, bool weather) const;
    PostProcess m_post;
    AccelerationStructures m_accel;
    PathTracer m_pathTracer;
    RasterGBuffer m_gbuffer;    // hybrid stage 1: G-buffer, motion vectors, Hi-Z, history
    ScreenSpaceLighting m_ssl;  // hybrid stage 2: SSILVB, SSR, indirect resolve
    // Path tracer light sampling (set 2, bindings 3-4; the environment table lives in m_environment).
    Buffer m_emissiveTriangleBuffer;
    Buffer m_emissiveAliasBuffer;
    uint32_t m_emissiveTriangleCount = 0;
    float m_emissivePower = 0.0f;
    uint32_t m_fixtureLights = 0;
    uint32_t m_fixturePrimitives = 0;

    // What this frame does, resolved from the settings and what the device supports.
    struct FramePlan {
        bool pathTraced = false;
        bool shadowMaps = false;   // render and sample the cascaded shadow maps
        bool rayShadows = false;   // trace sun visibility with ray queries
        bool compare = false;      // split screen between the two
        bool parallax = false;
        bool screenSpaceLighting = false; // hybrid stage 2: deferred ambient + SSILVB / SSR resolve
    } m_plan;
    bool m_sceneWeatherShading = false; // the scene pass used the weather shading variants this frame
    glm::mat4 m_frameMotionPrevViewProj{1.0f}; // this frame's FrameUniforms::prevViewProj
    bool m_wasPathTraced = false;
    // Motion vectors / temporal history of the raster G-buffer.
    glm::mat4 m_prevViewProj{1.0f};
    glm::vec3 m_prevCameraPosition{0.0f};
    uint64_t m_lastRasterFrame = ~0ull;
    uint64_t m_motionResets = 0;       // raster frames whose motion vectors were zeroed (history reset)
    bool m_sceneTransmission = false;
    uint64_t m_sceneVersion = 0;       // bumped when geometry, materials or textures change
    uint64_t m_environmentVersion = 0; // bumped when the environment is (re)loaded

    // Scratch lists reused every frame.
    std::vector<const DrawItem*> m_visibleOpaque;
    std::vector<const DrawItem*> m_visibleBlend;

    RenderStats m_stats;

    prof::GpuProfiler m_gpuProfiler;
    GpuBreadcrumbs m_breadcrumbs; // which pass a hung frame stopped in (gpu_breadcrumbs.h)
    void noteSwapchainResult(const char* call, VkResult result);
    uint32_t m_swapchainResults = 0;
    double m_lastSwapchainNote = -10.0;
    dbg::DebugRenderer m_debugRenderer;
    bool m_drawShadowPreview = false;

    bool m_hdrReadbackRequested = false;
    bool m_hdrReadbackRecorded = false;
    Buffer m_hdrReadbackBuffer;
    dbg::HdrImage m_hdrReadback;
    uint64_t m_hdrReadbackFrame = 0;

    std::filesystem::path m_screenshotPath;
    Buffer m_screenshotBuffer;
    VkExtent2D m_screenshotExtent{};
    bool m_screenshotRecorded = false;
};

} // namespace gfx
