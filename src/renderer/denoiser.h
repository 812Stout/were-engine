// Spatiotemporal reconstruction of the path tracer's 1-sample-per-pixel output (Vulkan compute,
// SVGF-style; no vendor SDK).
//
//   inputs (written by pathtrace.rgen)   noisy diffuse and specular illumination (each
//                                        demodulated by its own albedo), both albedos + roughness,
//                                        emission, normal + view depth, surface motion and the
//                                        motion of the reflected point (mirror hit distance)
//   Denoise Temporal     reprojection with depth/normal history validation and disocclusion
//                        fallback; 1/n accumulation of illumination and luminance moments; the
//                        specular signal also through the reflected point, by roughness
//   Denoise Variance     variance of the accumulated mean (spatial estimate for short histories)
//   Denoise A-Trous i    edge-avoiding wavelet iterations (plane distance, normal, luminance)
//   Denoise Composite    albedo * illumination + emission, debug views, raw | denoised split
//   TAA                  jitter resolve + variance-clipped history, copied into the HDR target
//
// Every pass has its own GPU timer scope. Images are allocated on first use (a renderer that
// never path traces with reconstruction never pays for them) and live in GENERAL layout; passes
// are separated by memory barriers only. Two descriptor sets alternate per frame so "current"
// and "previous" history swap without copies.
#pragma once

#include "renderer/gpu_resources.h"
#include "renderer/render_settings.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <vector>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;

// Counters of one frame's temporal pass (read back with a two-frame delay).
struct DenoiserStats {
    bool valid = false;
    uint32_t surfacePixels = 0;   // pixels showing a surface (not sky)
    uint32_t reusedPixels = 0;    // of which reprojected history was accepted
    double meanHistory = 0.0;     // frames, over surface pixels
    double raysPerPixel = 0.0;    // rays traced per pixel and frame (all samples, all bounces, shadow rays)
    uint32_t pixels = 0;
};

class Denoiser {
public:
    enum class Mode : uint32_t { Final, Raw, Temporal, Variance, History, Motion };

    struct FrameParams {
        DenoiserSettings settings;
        Mode mode = Mode::Final;
        bool reset = false;           // discard all history (lighting/scene/settings changed, first frame)
        uint32_t parity = 0;          // which history set is "current"
        // Camera rays for world-position reconstruction: direction through the image corner and
        // its change per pixel, each scaled to unit view depth.
        glm::vec3 cameraPosition{0.0f};
        glm::vec3 rayOrigin{0.0f};
        glm::vec3 rayDx{0.0f};
        glm::vec3 rayDy{0.0f};
    };

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown();

    // Allocates (or reallocates on a size change) the images. 'noisy' is the path tracer's
    // sample image, 'output' the HDR target (STORAGE | TRANSFER_DST). Records the initial layout
    // transitions into 'cmd'. Returns true if images were (re)created: all history is invalid.
    bool ensureImages(VkCommandBuffer cmd, VkExtent2D extent, const Image& noisy, const Image& output);
    // Frees the images (resize; the device must be idle). The next ensureImages() reallocates.
    void releaseImages();
    bool allocated() const { return m_albedo.handle != VK_NULL_HANDLE; }

    // G-buffer the path tracer writes this frame.
    const Image& albedo() const { return m_albedo; }
    const Image& emission() const { return m_emission; }
    const Image& normalDepth(uint32_t parity) const { return m_normalDepth[parity & 1u]; }
    const Image& motion() const { return m_motion; }
    const Image& specularSamples() const { return m_specularNoisy; }
    const Image& specularAlbedo() const { return m_specularAlbedo; }
    const Image& specularMotion() const { return m_specularMotion; }

    // Records the passes. Expects the G-buffer and noisy image written (barrier done by the
    // caller) and the HDR target in SHADER_READ_ONLY_OPTIMAL holding the previous frame's
    // output; leaves it in SHADER_READ_ONLY_OPTIMAL with this frame's result.
    void record(VkCommandBuffer cmd, const FrameParams& params, prof::GpuProfiler& profiler);

    uint64_t memoryBytes() const;
    const DenoiserStats& stats() const { return m_stats; }

private:
    void writeDescriptors(const Image& noisy, const Image& output);
    std::vector<Image*> allImages();

    VulkanContext* m_context = nullptr;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_temporal = VK_NULL_HANDLE;
    VkPipeline m_variance = VK_NULL_HANDLE;
    VkPipeline m_atrous = VK_NULL_HANDLE;
    VkPipeline m_composite = VK_NULL_HANDLE;
    VkPipeline m_taa = VK_NULL_HANDLE;

    VkExtent2D m_extent{};
    VkImage m_output = VK_NULL_HANDLE;
    Image m_albedo;                       // RGBA8
    Image m_emission;                     // RGBA16F
    std::array<Image, 2> m_normalDepth;   // RG32UI: octahedral normal (2 x snorm16), view depth (float bits)
    Image m_motion;                       // RGBA16F: xy = offset to the previous position (pixels), z = previous view depth
    std::array<Image, 2> m_history;       // RGBA32F: illumination mean, second luminance moment
    std::array<Image, 2> m_length;        // RGBA16F: history lengths (frames): diffuse, radiance/albedo, specular
    std::array<Image, 2> m_albedoHistory;   // RGBA16F: albedo averaged over jittered samples (exponential)
    std::array<Image, 2> m_radianceHistory; // RGBA32F: remodulated radiance, 1/n mean (the reference estimate)
    std::array<Image, 4> m_filter;        // RGBA16F: a-trous ping-pong (illumination, variance) / composite / TAA;
                                          // 0/1 diffuse, 2/3 specular
    Image m_specularNoisy;                // RGBA16F: specular illumination (demodulated), mirror hit distance
    Image m_specularAlbedo;               // RGBA8: specular albedo, roughness
    Image m_specularMotion;               // RGBA16F: offset of the reflected point to its previous position, hit distance
    std::array<Image, 2> m_specularHistory;       // RGBA16F: specular mean, second luminance moment
    std::array<Image, 2> m_specularAlbedoHistory; // RGBA16F
    Buffer m_statsDevice;                 // 4 counters the temporal pass adds to (device local: atomics
                                          // on host-visible memory cost milliseconds)
    Buffer m_statsBuffer;                 // 3 slots x 4 counters, host visible, copied from m_statsDevice
    uint32_t m_statsFrame = 0;
    uint32_t m_statsSlot = 0;
    DenoiserStats m_stats;
};

} // namespace gfx
