#pragma once

// Hybrid stage 2: screen-space indirect lighting and reflections (docs/WERE_ROADMAP.md).
//
// Runs in Hybrid mode between the opaque scene pass and the transparent pass:
//   SSILVB trace (half res)  -> temporal accumulation -> bilateral filter   (ssilvb_*.comp)
//   SSR Hi-Z trace (full res) -> temporal accumulation + roughness-aware filter (ssr_*.comp)
//   indirect resolve: the ambient term from the G-buffer with both plugged in, written into the
//   HDR target, plus this frame's lit opaque image for next frame's gathers (ssl_resolve.comp).
//
// Targets (all GENERAL, pre-exposed radiance):
//   radiance x2       full  RGBA16F   lit opaque image, ping-pong (source of SSILVB and SSR)
//   SSILVB A / B      half  RGBA16F   A: indirect irradiance / pi (rgb), visibility (a)
//                                     B: octahedral bent normal (rg), surface flag (b), history length (a)
//                     trace, history x2, filtered
//   SSR               full  RGBA16F   radiance x confidence (rgb), confidence (a): trace, history x2
//
// The opaque pass writes direct light and emission only (FRAME_FLAG_DEFERRED_AMBIENT); with both
// effects off the resolve reproduces the forward ambient term (parity test).

#include "renderer/gpu_resources.h"
#include "renderer/render_settings.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;
class RasterGBuffer;

class ScreenSpaceLighting {
public:
    // Mirrors SSL_DEBUG_* in shaders/ssl_common.glsl.
    enum class DebugMode : uint32_t { None, Gi, Visibility, BentNormal, Ssr, SsrConfidence, Diffuse, Specular };

    // weatherSetLayout may be null (no weather variant of the resolve).
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
              VkDescriptorSetLayout weatherSetLayout);
    void shutdown();
    bool ready() const { return m_resolvePipeline != VK_NULL_HANDLE; }

    // After the G-buffer was (re)allocated for this size.
    void resize(VkExtent2D extent, const Image& depth, const Image& hdr, const RasterGBuffer& gbuffer);

    struct FrameParams {
        const HybridSettings* settings = nullptr;
        DebugMode debug = DebugMode::None;
        glm::mat4 view{1.0f};
        glm::mat4 projection{1.0f};
        glm::mat4 prevViewProj{1.0f};
        glm::vec3 cameraPosition{0.0f};
        float preExposure = 1.0f;
        uint64_t frameNumber = 0;
        bool gbufferHistory = false;  // the G-buffer's history is continuous (motion vectors valid)
        uint32_t gbufferParity = 0;   // which Hi-Z pyramid is this frame's
        VkDescriptorSet frameSet = VK_NULL_HANDLE;
        VkDescriptorSet weatherSet = VK_NULL_HANDLE; // non-null: weather shading (resolve variant)
    };
    // Expects: G-buffer SHADER_READ_ONLY, Hi-Z built, depth DEPTH_ATTACHMENT_OPTIMAL, HDR
    // SHADER_READ_ONLY_OPTIMAL. Leaves: HDR COLOR_ATTACHMENT_OPTIMAL and depth
    // DEPTH_ATTACHMENT_OPTIMAL, ready for the transparent pass.
    void record(VkCommandBuffer cmd, const FrameParams& params, prof::GpuProfiler& profiler);

    void invalidateHistory() { m_validFrames = 0; }
    uint64_t memoryBytes() const;

private:
    void destroyTargets();

    VulkanContext* m_context = nullptr;
    VkExtent2D m_extent{};
    VkExtent2D m_halfExtent{};
    VkImage m_depthImage = VK_NULL_HANDLE;
    VkImage m_hdrImage = VK_NULL_HANDLE;

    std::array<Image, 2> m_radiance;
    Image m_giTraceA, m_giTraceB, m_giFilteredA, m_giFilteredB;
    std::array<Image, 2> m_giHistoryA, m_giHistoryB;
    Image m_ssrTrace;
    std::array<Image, 2> m_ssrHistory;
    Buffer m_uniforms;

    VkSampler m_nearest = VK_NULL_HANDLE;
    VkSampler m_linear = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_emptyLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, 2>, 2> m_sets{}; // [own parity][G-buffer parity]
    VkPipelineLayout m_layout = VK_NULL_HANDLE;
    VkPipeline m_giTracePipeline = VK_NULL_HANDLE;
    VkPipeline m_giTemporalPipeline = VK_NULL_HANDLE;
    VkPipeline m_giDenoisePipeline = VK_NULL_HANDLE;
    VkPipeline m_ssrTracePipeline = VK_NULL_HANDLE;
    VkPipeline m_ssrTemporalPipeline = VK_NULL_HANDLE;
    VkPipeline m_resolvePipeline = VK_NULL_HANDLE;
    VkPipeline m_resolveWeatherPipeline = VK_NULL_HANDLE;

    uint32_t m_parity = 0;
    uint32_t m_validFrames = 0;
    uint64_t m_lastFrame = ~0ull;
    float m_lastPreExposure = 1.0f;
    bool m_lastSsilvb = false;
    bool m_lastSsr = false;
};

} // namespace gfx
