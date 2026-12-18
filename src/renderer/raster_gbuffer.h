// Raster infrastructure for the hybrid renderer (stage 1, docs/WERE_ROADMAP.md): a thin G-buffer
// written by the existing forward scene pass, a min/max depth pyramid (Hi-Z) and the temporal
// history state the screen-space and ray-traced passes of later stages build on.
//
//   Scene Pass (forward, MRT)   colour 0: HDR (unchanged)
//                               colour 1: normal + roughness + AO   RGBA16F  oct normal (rg), perceptual roughness (b), material AO (a)
//                               colour 2: material                  RGBA8 sRGB  base colour (rgb, written/read linear), metallic (a, linear); post-weather values
//                               colour 3: motion                    RG16F    UV offset to the previous frame (unjittered)
//   Hi-Z                        RG32F, full mip chain: min (r) and max (g) device depth per texel. Two pyramids ping-pong
//                               by frame parity, so the previous frame's depth is available for disocclusion tests.
//   G-buffer debug              optional compute pass that decodes the G-buffer / Hi-Z into the HDR target (debug views)
//
// Only the PBR opaque pipelines write the G-buffer; every other pipeline drawn in the scene pass
// declares the same attachments with write mask 0. Transparent surfaces keep the opaque surface
// behind them. Sky pixels keep the clear values (identified by depth = 1).
#pragma once

#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;

class RasterGBuffer {
public:
    static constexpr VkFormat kNormalFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat kMaterialFormat = VK_FORMAT_R8G8B8A8_SRGB; // sRGB: base colour precision in the darks; alpha (metallic) stays linear
    static constexpr VkFormat kMotionFormat = VK_FORMAT_R16G16_SFLOAT;
    static constexpr VkFormat kHiZFormat = VK_FORMAT_R32G32_SFLOAT;
    static constexpr uint32_t kAttachmentCount = 3;
    // Formats of colour attachments 1..3 of the scene pass, in order.
    static std::vector<VkFormat> attachmentFormats() { return {kNormalFormat, kMaterialFormat, kMotionFormat}; }

    // What the debug pass shows (DebugView mapping in the renderer).
    enum class DebugMode : uint32_t {
        None = 0,
        Normal,     // decoded shading normal, encoded like the forward "normal" view
        Roughness,
        BaseColor,
        Metallic,
        Occlusion,
        Motion,     // motion vectors (pixels), hue = direction, brightness = length
        HiZMin,     // Hi-Z level 'level', nearest depth
        HiZMax,     // Hi-Z level 'level', farthest depth
        HiZPrevious // previous frame's pyramid, level 0 (history check)
    };

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown();
    // (Re)creates the targets for the swapchain size. 'depth' must have SAMPLED usage; 'hdr'
    // STORAGE usage (the debug pass writes it). The device must be idle. Invalidates history.
    void resize(VkExtent2D extent, const Image& depth, const Image& hdr);
    bool allocated() const { return m_normal.handle != VK_NULL_HANDLE; }

    // Scene pass: transitions the targets to COLOR_ATTACHMENT_OPTIMAL (contents discarded and
    // cleared by the pass) and returns their attachment infos (colour attachments 1..3).
    std::array<VkRenderingAttachmentInfo, kAttachmentCount> beginScenePass(VkCommandBuffer cmd);

    // A second scene pass after the screen-space passes (hybrid: transparent surfaces over the
    // resolved image). Its pipelines declare the G-buffer attachments but do not write them, so
    // the targets are bound with their contents discarded: nothing reads the G-buffer after it.
    std::array<VkRenderingAttachmentInfo, kAttachmentCount> beginLateScenePass(VkCommandBuffer cmd);

    struct PostSceneParams {
        DebugMode debug = DebugMode::None;
        uint32_t hizLevel = 0;
        glm::mat4 invViewProj{1.0f};
        glm::vec3 cameraPosition{0.0f};
    };
    // After the scene pass: the G-buffer becomes SHADER_READ_ONLY_OPTIMAL, this frame's Hi-Z is
    // built and, for a debug view, the decoded G-buffer is written into the HDR target. Expects the
    // depth buffer in DEPTH_ATTACHMENT_OPTIMAL and the HDR target in SHADER_READ_ONLY_OPTIMAL and
    // leaves both that way.
    void recordPostScene(VkCommandBuffer cmd, const PostSceneParams& params, prof::GpuProfiler& profiler);

    // Temporal history: the previous frame's Hi-Z and the motion vectors' previous view are only
    // meaningful if nothing discontinuous happened in between.
    void invalidateHistory(const std::string& reason);
    bool historyValid() const { return m_validFrames >= 2; }
    // Frames built since the last invalidation (before this frame's recordPostScene: 0 = this
    // frame has no usable predecessor, motion vectors must be zero).
    uint32_t framesSinceInvalidation() const { return m_validFrames; }
    const std::string& lastInvalidation() const { return m_invalidationReason; }
    uint32_t invalidationCount() const { return m_invalidations; }

    const Image& normal() const { return m_normal; }
    const Image& material() const { return m_material; }
    const Image& motion() const { return m_motion; }
    // This frame's pyramid (after recordPostScene) and the previous frame's.
    const Image& hiz() const { return m_hiz[m_parity]; }
    const Image& previousHiZ() const { return m_hiz[m_parity ^ 1u]; }
    uint32_t hizLevels() const { return m_hiz[0].mipLevels; }
    // Pyramid by index (descriptor sets built once for both parities) and this frame's index.
    const Image& pyramid(uint32_t index) const { return m_hiz[index & 1u]; }
    uint32_t parity() const { return m_parity; }
    uint64_t memoryBytes() const;

private:
    void destroyTargets();
    void writeDescriptors(const Image& depth, const Image& hdr);

    VulkanContext* m_context = nullptr;
    VkExtent2D m_extent{};
    VkImage m_depthImage = VK_NULL_HANDLE; // not owned
    VkImage m_hdrImage = VK_NULL_HANDLE;   // not owned

    Image m_normal;
    Image m_material;
    Image m_motion;
    std::array<Image, 2> m_hiz;
    std::array<std::vector<VkImageView>, 2> m_hizMipViews; // one storage view per mip

    VkSampler m_nearest = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_hizSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_debugSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE; // recreated with the targets
    std::array<std::vector<VkDescriptorSet>, 2> m_hizSets; // [pyramid][mip]
    std::array<VkDescriptorSet, 2> m_debugSets{};          // [pyramid]
    VkPipelineLayout m_hizLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_debugLayout = VK_NULL_HANDLE;
    VkPipeline m_hizPipeline = VK_NULL_HANDLE;
    VkPipeline m_debugPipeline = VK_NULL_HANDLE;

    uint32_t m_parity = 0;
    uint32_t m_validFrames = 0;
    uint32_t m_invalidations = 0;
    std::string m_invalidationReason = "start";
};

} // namespace gfx
