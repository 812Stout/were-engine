// Cascaded shadow maps for the directional sun light.
//
// The camera frustum, up to ShadowSettings::maxDistance, is split into up to four slices
// (practical split scheme: a blend of logarithmic and uniform splits). Each slice gets an
// orthographic light projection fitted to the slice's bounding sphere; with stabilization
// on, the projection is snapped to whole shadow texels so the shadow edges do not shimmer
// while the camera moves or turns. All cascades live in one D16 2D-array image, rendered in
// one depth-only pass per cascade with per-cascade frustum culling.
#pragma once

#include "core/math.h"
#include "renderer/gpu_resources.h"
#include "renderer/render_settings.h"

#include <array>
#include <filesystem>
#include <vector>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;
class GpuScene;
struct DrawItem;

struct ShadowCascade {
    glm::mat4 viewProj{1.0f};
    float splitNear = 0.0f; // view-space distance where the cascade starts
    float splitFar = 0.0f;  // ... and ends
    float texelWorld = 0.0f; // world-space size of one shadow texel
    float radius = 0.0f;     // of the bounding sphere the projection is fitted to
};

// Camera parameters the cascades are fitted to.
struct ShadowCameraInfo {
    glm::mat4 view{1.0f};
    float fovY = 1.0f;
    float aspect = 1.0f;
    float nearZ = 0.1f;
    float farZ = 1000.0f;
};

class ShadowMaps {
public:
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkPipelineLayout sceneLayout,
              uint32_t resolution);
    void shutdown();

    // Recreates the depth array when the resolution changes. The device must be idle.
    // Returns true if the image (and therefore its views) changed.
    bool setResolution(uint32_t resolution);

    // Fits the cascades to the camera. Cheap; call every frame shadows are enabled.
    void update(const ShadowCameraInfo& camera, const ShadowSettings& settings, const glm::vec3& towardsSun,
                const core::AABB& sceneBounds);

    // Records the depth passes for all active cascades. 'sets' are the frame and scene
    // descriptor sets of the scene pipeline layout. Leaves the image ready for sampling.
    void record(VkCommandBuffer cmd, const GpuScene& scene, const VkDescriptorSet sets[2],
                const ShadowSettings& settings, prof::GpuProfiler& profiler, uint32_t& drawCalls,
                uint64_t& triangles);

    VkImageView arrayView() const { return m_image.view; }
    VkSampler compareSampler() const { return m_compareSampler; }
    VkSampler depthSampler() const { return m_depthSampler; }  // raw depth, for previews
    uint32_t resolution() const { return m_resolution; }
    uint32_t cascadeCount() const { return m_cascadeCount; }
    const std::array<ShadowCascade, kMaxShadowCascades>& cascades() const { return m_cascades; }
    uint64_t memoryBytes() const { return m_image.sizeBytes; }

private:
    void createImage(uint32_t resolution);
    void destroyImage();
    void createPipelines(VkPipelineLayout sceneLayout);

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    VkPipelineLayout m_layout = VK_NULL_HANDLE; // not owned

    Image m_image;
    std::array<VkImageView, kMaxShadowCascades> m_layerViews{};
    VkSampler m_compareSampler = VK_NULL_HANDLE;
    VkSampler m_depthSampler = VK_NULL_HANDLE;
    VkPipeline m_opaquePipeline = VK_NULL_HANDLE; // depth only, no fragment shader
    VkPipeline m_maskedPipeline = VK_NULL_HANDLE; // alpha-tested casters
    uint32_t m_resolution = 0;
    uint32_t m_cascadeCount = 0;
    std::array<ShadowCascade, kMaxShadowCascades> m_cascades{};

    std::vector<const DrawItem*> m_visible; // scratch
};

} // namespace gfx
