// NVIDIA DLSS Ray Reconstruction (DLSS-RR) as an alternative to the in-house denoiser: one
// neural network pass that denoises and anti-aliases the path tracer's 1-sample-per-pixel output
// (NGX SDK, Vulkan, DLAA mode: input and output at the same resolution).
//
//   inputs (written by pathtrace.rgen with PT_FLAG_RR_GUIDES)
//     colour            noisy radiance (the sample image, linear HDR)
//     diffuse albedo    base colour x (1 - metallic); sky 0.5
//     specular albedo   directional albedo of the specular lobe; sky 0
//     normal roughness  world-space shading normal (rgb) + linear roughness (a); sky 0
//     depth             linear view depth; sky 1e5
//     motion            offset to the previous frame's position, pixels (no jitter in it)
//     specular hit dist distance from the camera ray's hit to what its mirror reflection hits
//   jitter              one Halton (2, 3) offset per frame for the whole image (64 phases)
//   output              the HDR target (linear, before tone mapping)
//
// Requires an NVIDIA RTX GPU, a driver with DLSS-RR support and nvngx_dlssd.dll next to the
// executable. Built without the SDK (WERE_HAS_DLSS undefined) everything reports unavailable and
// the custom denoiser is used. The NGX library is not thread safe: all calls from the render thread.
#pragma once

#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace prof {
class GpuProfiler;
}

struct NVSDK_NGX_Parameter;
struct NVSDK_NGX_Handle;

namespace gfx {

class VulkanContext;

// Thrown while a frame is being recorded when DLSS-RR fails (feature creation, evaluation). The
// command buffer may hold partial NGX work: the renderer must reset it without submitting, disable
// RR (PathTracer::disableRayReconstruction) and re-record the frame with the custom denoiser.
class RayReconstructionError : public std::runtime_error {
public:
    RayReconstructionError(const char* stage, const std::string& message) : std::runtime_error(message), m_stage(stage) {}
    const char* stage() const { return m_stage; }

private:
    const char* m_stage; // string literal
};

class RayReconstruction {
public:
    // Extensions NGX needs, queried before the instance / device exist (empty without the SDK).
    static std::vector<std::string> requiredInstanceExtensions();
    static std::vector<std::string> requiredDeviceExtensions(VkInstance instance, VkPhysicalDevice physicalDevice);
    // DLSS jitter offset of a frame, in (-0.5, 0.5] pixels: the negated Halton (2, 3) offset of
    // the frame's camera rays from the pixel centre (the ray generation shader computes the same
    // sequence).
    static glm::vec2 jitter(uint32_t frame);
    static constexpr uint32_t kJitterPhases = 64;

    void init(VulkanContext& context, const std::filesystem::path& logDirectory);
    void shutdown();
    bool available() const { return m_available; }
    const std::string& status() const { return m_status; }
    // Marks RR unusable for the rest of the session (no retry: a failing feature is not recreated
    // every frame). The caller releases resources after the device is idle.
    void disable(const std::string& reason);
    bool failed() const { return m_failed; }

    // (Re)creates the guide images for 'extent' and the NGX feature (needs a recording command
    // buffer). Returns true if anything was recreated (history lost). The device must be idle
    // when images are recreated (the caller waits).
    // 'extent' is the render (input) resolution, 'targetExtent' the output resolution (equal = DLAA).
    bool ensureResources(VkCommandBuffer cmd, VkExtent2D extent, VkExtent2D targetExtent, uint32_t preset);
    // Input resolution for an output resolution and render scale (1 = DLAA). Clamped to [1/3, 1].
    static VkExtent2D renderExtent(VkExtent2D target, float scale);
    void releaseResources();
    bool allocated() const { return m_diffuseAlbedo.handle != VK_NULL_HANDLE; }

    const Image& diffuseAlbedo() const { return m_diffuseAlbedo; }
    const Image& specularAlbedo() const { return m_specularAlbedo; }
    const Image& normalRoughness() const { return m_normalRoughness; }
    const Image& depth() const { return m_depth; }
    const Image& motion() const { return m_motion; }
    const Image& specularHitDistance() const { return m_specularHitDistance; }

    struct EvalParams {
        uint64_t frameNumber = 0; // diagnostic correlation only
        const Image* color = nullptr;   // sample image (GENERAL, written by the ray dispatch)
        const Image* output = nullptr;  // HDR target (SHADER_READ_ONLY_OPTIMAL on entry and exit)
        glm::vec2 jitter{0.0f};         // pixels, this frame's offset from the pixel centre
        bool reset = false;
        glm::mat4 worldToView{1.0f};
        glm::mat4 viewToClip{1.0f};     // NDC y up (D3D convention), see renderer
    };
    // Records the evaluation: transitions the inputs to SHADER_READ_ONLY_OPTIMAL, the output to
    // GENERAL, evaluates, and leaves the output in SHADER_READ_ONLY_OPTIMAL for tone mapping and
    // the inputs in SHADER_READ_ONLY_OPTIMAL (the next ray dispatch discards them).
    // Failure throws before the frame can be submitted. Never consume partially recorded NGX work.
    void record(VkCommandBuffer cmd, const EvalParams& params, prof::GpuProfiler& profiler);

    // Guide images we own plus what NGX reports for the feature.
    uint64_t memoryBytes() const;
    uint64_t featureBytes() const { return m_featureBytes; }
    uint32_t activePreset() const { return m_preset; }

private:
    void destroyFeature();

    VulkanContext* m_context = nullptr;
    bool m_initialized = false;   // NGX initialized
    bool m_available = false;     // DLSS-RR can be created on this system
    bool m_failed = false;        // disabled after a runtime failure (session-long)
    uint64_t m_evaluations = 0;   // successful + attempted evaluations (fault injection frame)
    // Health monitor (completed GPU timings only; never waits for the GPU).
    struct Monitor {
        double windowStart = -1.0;      // seconds (steady clock)
        uint32_t gpuSamples = 0;
        double gpuSumMs = 0.0;
        float gpuMaxMs = 0.0f;
        double cpuMaxMs = 0.0;
        uint64_t evaluations = 0;
        double lastSlowWarning = -1e9;
    } m_monitor;
    std::string m_status = "not initialized";
    NVSDK_NGX_Parameter* m_parameters = nullptr;
    NVSDK_NGX_Handle* m_feature = nullptr;
    VkExtent2D m_extent{};        // render (input) resolution
    VkExtent2D m_targetExtent{};  // output resolution
    uint32_t m_preset = 0;
    uint64_t m_featureBytes = 0;
    bool m_statsPending = false;

    Image m_diffuseAlbedo;        // RGBA8
    Image m_specularAlbedo;       // RGBA8
    Image m_normalRoughness;      // RGBA16F
    Image m_depth;                // R32F
    Image m_motion;               // RG16F
    Image m_specularHitDistance;  // R16F
};

} // namespace gfx
