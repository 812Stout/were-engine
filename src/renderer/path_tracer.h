// Path tracer on the hardware ray tracing pipeline, with two ways of turning samples into an
// image:
//
//   reference        (denoiser spatial and temporal both off, and every material debug view)
//     Ray Dispatch    pathtrace.rgen traces 'samplesPerFrame' paths per pixel into the sample image
//     Accumulation    pt_accumulate.comp folds it into the running mean (unbiased, progressive)
//                     and writes the mean to the HDR target. Restarts whenever anything the image
//                     depends on changes, including the camera.
//   reconstruction   (default)
//     Ray Dispatch    the same paths, written demodulated together with the denoiser's G-buffer
//     Denoise ...     Denoiser (denoiser.h): temporal reprojection, variance, a-trous, composite, TAA.
//                     The camera may move: history follows it by reprojection. Lighting, scene and
//                     path tracing setting changes discard the history.
//   ray reconstruction (reconstruction with the DLSS-RR backend, where available)
//     Ray Dispatch    radiance + DLSS-RR guide buffers, Halton jitter (ray_reconstruction.h)
//     DLSS Ray Reconstruction   denoise + anti-alias into the HDR target
//
// The pipeline shares the rasterizer's descriptor sets (frame data incl. the TLAS, materials
// and textures, geometry and light sampling tables) and adds one set with its own images. The
// images are allocated the first time a mode needs them (a session that never path traces
// allocates nothing) and recreated on resize; a frame allocates nothing after that.
#pragma once

#include "renderer/denoiser.h"
#include "renderer/gpu_resources.h"
#include "renderer/ray_reconstruction.h"
#include "renderer/render_settings.h"
#include "renderer/rt_compile_guard.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <string>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;

class PathTracer {
public:
    enum StateCategory : uint32_t { kCamera, kLighting, kScene, kSettings, kCategoryCount };

    struct FrameInputs {
        uint64_t frameNumber = 0; // diagnostic correlation with renderer submission
        VkDescriptorSet frameSet = VK_NULL_HANDLE;    // set 0
        VkDescriptorSet sceneSet = VK_NULL_HANDLE;    // set 1
        VkDescriptorSet geometrySet = VK_NULL_HANDLE; // set 2
        VkDescriptorSet weatherSet = VK_NULL_HANDLE;  // set 4 (always bound: the shaders reference it)
        bool weather = false;                         // PT_FLAG_WEATHER: procedural sky, cloud shadows, wet surfaces
        VkDescriptorSet fireSet = VK_NULL_HANDLE;     // set 5 (always bound)
        bool fire = false;                            // fires to render: selects the FIRE shader variant
        PathTracerSettings settings;
        DebugView debugView = DebugView::Lit;
        bool showSky = true;
        bool environmentLoaded = false;
        glm::vec3 clearColor{0.0f};
        float sunThreshold = 1e30f;                   // luminance above which the environment is "sun"
        std::array<uint64_t, kCategoryCount> stateHash{};
        // Camera (reconstruction: motion vectors and world-position reconstruction).
        glm::mat4 viewProj{1.0f};
        glm::mat4 view{1.0f};
        glm::mat4 projection{1.0f};
        glm::vec3 cameraPosition{0.0f};
        // Emissive triangle sampling (0 triangles = none in the scene).
        uint32_t emissiveTriangleCount = 0;
        float emissivePower = 0.0f;
        float emissiveSelectProbability = 0.0f;
        bool transmission = false; // the scene has transmissive materials (selects the glass variant)
    };

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
              VkDescriptorSetLayout sceneSetLayout, VkDescriptorSetLayout geometrySetLayout,
              VkDescriptorSetLayout weatherSetLayout, VkDescriptorSetLayout fireSetLayout, const RtGuardOptions& guard = {});
    // Shader execution reordering compiled into the ray generation shaders (off when unsupported,
    // turned off with --no-ser, or when the driver failed to compile the SER pipeline: rt_compile_guard.h).
    bool shaderExecutionReordering() const { return m_ser; }
    // Why the path tracer runs without SER or is unavailable (empty when nothing was turned off).
    const std::string& compatNote() const { return m_compatNote; }
    // DLSS Ray Reconstruction state (unavailable: the custom denoiser is used instead).
    bool rayReconstructionAvailable() const { return m_rr.available(); }
    const std::string& rayReconstructionStatus() const { return m_rr.status(); }
    // Whether the last reconstruction frame used DLSS-RR.
    bool rayReconstructionActive() const { return m_rrActive; }
    uint64_t rayReconstructionBytes() const { return m_rr.memoryBytes(); }
    // Resolution the rays were traced at last frame (below the output resolution when DLSS-RR upscales).
    VkExtent2D renderExtent() const { return m_renderExtent; }
    // Which backend reconstruction uses with these settings and this view.
    bool usesRayReconstruction(const PathTracerSettings& settings, DebugView view) const;
    void shutdown();
    bool available() const { return m_variants[kVariantDefault].pipeline != VK_NULL_HANDLE; }

    // Sets the render target size and the HDR target (STORAGE | TRANSFER_DST usage). Frees the
    // images, which are reallocated on next use. The device must be idle.
    void resize(VkExtent2D extent, const Image& hdrTarget);

    // Restarts the accumulation / discards the reconstruction history with the next frame.
    void reset(const char* reason);
    // After a RayReconstructionError: waits for the device, disables DLSS-RR for the session,
    // frees its feature and guide images and restarts the history on the custom denoiser. The
    // caller has already reset (not submitted) the command buffer that was being recorded.
    void disableRayReconstruction(const std::string& reason);

    // Records this frame's ray dispatch and accumulation or reconstruction. Leaves the HDR target
    // in SHADER_READ_ONLY_OPTIMAL holding the image. Returns the samples per pixel traced (0 once
    // the reference sample limit is reached; the HDR target then keeps its contents).
    uint32_t record(VkCommandBuffer cmd, const FrameInputs& inputs, prof::GpuProfiler& profiler);

    // Which first-hit view the path tracer renders for a debug view (0 = none: it renders lit).
    static uint32_t debugMode(DebugView view);
    // Whether tone mapping should pass the image through untouched for this debug view.
    static bool isDebugOutput(DebugView view);
    // Whether these settings and this view use the reconstruction (denoiser) path.
    static bool usesReconstruction(const PathTracerSettings& settings, DebugView view);

    uint32_t accumulatedSamples() const { return m_samples; }
    uint32_t resetCount() const { return m_resetCount; }
    const std::string& lastResetReason() const { return m_resetReason; }
    bool reconstructing() const { return m_reconstructing; }
    // Reconstruction: frames since the camera last moved (the history of a still image).
    uint32_t staticFrames() const { return m_staticFrames; }
    uint64_t memoryBytes() const;
    const DenoiserStats& denoiserStats() const { return m_denoiser.stats(); }
    double pipelineCreateMs() const { return m_pipelineCreateMs; }
    uint32_t seed() const { return m_seed; }

private:
    void createPipelines(VkDescriptorSetLayout frameSetLayout, VkDescriptorSetLayout sceneSetLayout,
                         VkDescriptorSetLayout geometrySetLayout);
    void createVariant(uint32_t index);
    // A SER variant failed to compile mid-session (Vulkan error): recreate the path tracer without SER.
    void fallBackWithoutSer(const std::string& reason);
    void destroyImages();
    enum class ImageMode { Reference, Custom, RayReconstruction };
    void ensureImages(VkCommandBuffer cmd, ImageMode mode, uint32_t rrPreset, float rrRenderScale);
    void writeImageSets();

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;

    VkDescriptorSetLayout m_imageSetLayout = VK_NULL_HANDLE; // set 3 of the RT pipeline, set 0 of the compute pass
    VkDescriptorSetLayout m_weatherSetLayout = VK_NULL_HANDLE; // set 4 (not owned: WeatherRenderer)
    VkDescriptorSetLayout m_fireSetLayout = VK_NULL_HANDLE;    // set 5 (not owned: FireRenderer)
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_imageSets{};            // per frame parity (current normal/depth image)
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_accumulateLayout = VK_NULL_HANDLE;
    VkPipeline m_accumulatePipeline = VK_NULL_HANDLE;
    double m_pipelineCreateMs = 0.0;

    // Ray tracing pipelines by ray generation shader variant, each with its shader binding table.
    // Index bits: 1 environment sampling, 2 transmission, 4 RIS, 8 DLSS-RR guides, 16 the custom
    // denoiser's specular signal (8 and 16 never together), 32 weather (sky cube, cloud shadows,
    // wet surfaces, scene distances for the weather composite), 64 volumetric fire (never with 4).
    enum : uint32_t {
        kVariantDefault = 0,
        kVariantEnvironment = 1,
        kVariantTransmission = 2,
        kVariantRis = 4,
        kVariantRrGuides = 8,
        kVariantSpecularSplit = 16,
        kVariantWeather = 32,
        kVariantFire = 64,
        kVariantCount = 128
    };
    struct RtVariant {
        VkPipeline pipeline = VK_NULL_HANDLE;
        Buffer sbt;
        VkStridedDeviceAddressRegionKHR raygen{};
        VkStridedDeviceAddressRegionKHR miss{};
        VkStridedDeviceAddressRegionKHR hit{};
        VkStridedDeviceAddressRegionKHR callable{};
        double createMs = 0.0;
    };
    std::array<RtVariant, kVariantCount> m_variants;

    Image m_sampleImage;        // this frame's samples (RGBA32F: radiance or demodulated illumination, rays per path)
    Image m_accumulationImage;  // reference running mean (RGBA32F)
    Image m_hdrTarget;          // not owned: handle + view of the renderer's HDR image
    VkExtent2D m_extent{};       // output (HDR target) resolution
    VkExtent2D m_renderExtent{}; // ray dispatch resolution: m_extent, or lower with DLSS-RR upscaling
    Denoiser m_denoiser;
    RayReconstruction m_rr;
    RtCompileGuard m_guard;     // crash protection of ray tracing pipeline compiles
    bool m_ser = false;
    std::string m_compatNote;
    bool m_rrActive = false;

    uint32_t m_samples = 0;
    uint32_t m_seed = 0;
    uint32_t m_resetCount = 0;
    bool m_pendingReset = true;
    uint32_t m_framesSinceResize = 0;
    bool m_haveState = false;
    bool m_reconstructing = false;
    bool m_historyValid = false;
    uint32_t m_frameCounter = 0;   // reconstruction frames (seeds, parity)
    uint32_t m_staticFrames = 0;
    glm::mat4 m_prevViewProj{1.0f};
    std::string m_resetReason = "start";
    std::string m_pendingReason = "start";
    std::array<uint64_t, kCategoryCount> m_stateHash{};
};

} // namespace gfx
