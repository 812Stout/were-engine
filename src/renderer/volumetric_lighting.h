// Volumetric lighting: light scattered by dust, haze and mist on its way to the camera - the shafts
// behind windows, doorways and foliage.
//
// Single scattering with extinction, absorption and a Henyey-Greenstein phase function, integrated
// along the camera rays in world space (shaders/volumetric_trace.comp). What lights a point in the air
// is decided by a shadow ray against the scene's acceleration structure, so frames, furniture, leaves,
// doors and characters cut the shafts where they are, at any sun angle. Without hardware ray tracing
// the sun's cascaded shadow maps answer instead.
//
//   guide      full-resolution distance to the visible surface
//   enclosure  a few slices per frame of a grid that knows how enclosed each point of a dust volume is,
//              so that dust can hang in the rooms of a house and not around it
//   trace      one ray per reduced-resolution pixel: dust, haze, sun, lamps, sky light
//   temporal   reprojection at the depth of the light itself, depth test, variance clipping
//   filter     depth-aware a-trous passes
//   composite  joint bilateral upsampling, then image x transmittance + scattered light
//
// With weather the pass also takes over the sunlit part of the weather's air near the camera (the
// weather composite leaves it out, WeatherViewInputs::airHandoverMetres), shadowed by the scene.
#pragma once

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

struct VolumetricInputs {
    glm::mat4 viewProj{1.0f}; // unjittered
    glm::vec3 cameraPosition{0.0f};
    float exposureEv = 0.0f;
    float preExposure = 1.0f;       // scale of the HDR image's contents
    float worldScale = 1.0f;        // scene units per metre
    float time = 0.0f;              // s, moves the dust
    float airRangeMetres = 0.0f;    // what the weather composite was told (airHandoverMetres)
    uint64_t frameNumber = 0;
    uint64_t sceneVersion = 0;      // a change restarts the history
    bool rasterDepth = false;       // the depth buffer holds this frame's scene (DEPTH_ATTACHMENT_OPTIMAL)
    bool rayTraced = false;         // the TLAS and sets 1-2 exist
    bool shadowMaps = false;        // the cascades were rendered this frame
    bool weather = false;           // the weather set was prepared this frame
    bool environment = false;       // an HDR environment is loaded
    glm::vec3 lightDirection{0.0f, 1.0f, 0.0f}; // towards the sun or moon
    VkDescriptorSet frameSet = VK_NULL_HANDLE, sceneSet = VK_NULL_HANDLE, geometrySet = VK_NULL_HANDLE, weatherSet = VK_NULL_HANDLE;
};

class VolumetricLighting {
public:
    // geometrySetLayout may be null (no ray tracing).
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
              VkDescriptorSetLayout sceneSetLayout, VkDescriptorSetLayout geometrySetLayout, VkDescriptorSetLayout weatherSetLayout);
    void shutdown();
    // Device idle. New output size: the images are recreated by the next configure().
    void resize(VkExtent2D extent, const Image& hdr, const Image& depth);
    // Before the frame is recorded: creates, resizes or frees the images the settings ask for (waits for
    // the device when something changes). Disabled = no images.
    void configure(const VolumetricSettings& settings);

    bool available() const { return m_available; }
    // Something would be drawn: enabled, images exist and the sun or the lamps have a visibility test.
    bool active(const VolumetricSettings& settings, bool rayTraced, bool shadowMaps) const;

    // HDR in SHADER_READ_ONLY_OPTIMAL (kept), the depth buffer as in VolumetricInputs (kept).
    void record(VkCommandBuffer cmd, uint32_t slot, const VolumetricSettings& settings, const VolumetricInputs& inputs,
                prof::GpuProfiler& profiler);

    uint64_t memoryBytes() const;

private:
    void destroySized();
    VkPipeline computePipeline(const char* file, const char* name);
    void writeDescriptors(uint32_t slot);

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    bool m_available = false;
    VkExtent2D m_extent{}, m_low{};
    uint32_t m_divisor = 0; // of the images that exist, 0 = none
    VkImage m_hdrImage = VK_NULL_HANDLE, m_depthImage = VK_NULL_HANDLE;
    VkImageView m_hdrView = VK_NULL_HANDLE, m_depthView = VK_NULL_HANDLE;

    VkSampler m_pointSampler = VK_NULL_HANDLE, m_linearSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE, m_emptySetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    VkPipelineLayout m_layout = VK_NULL_HANDLE;
    VkPipeline m_guideRaster = VK_NULL_HANDLE, m_guideWeather = VK_NULL_HANDLE, m_guideRays = VK_NULL_HANDLE, m_enclosurePipeline = VK_NULL_HANDLE;
    std::array<VkPipeline, 4> m_trace{}; // bit 0 ray tracing, bit 1 weather
    VkPipeline m_temporalPipeline = VK_NULL_HANDLE, m_filterPipeline = VK_NULL_HANDLE, m_compositePipeline = VK_NULL_HANDLE;
    std::array<Buffer, 2> m_uniforms;

    Image m_guide, m_rawScatter, m_rawInfo;
    std::array<Image, 2> m_history, m_historyInfo, m_filter;
    Image m_enclosure; // 3D, one block of slices per dust volume
    bool m_imagesFresh = false, m_enclosureFresh = false, m_enclosureFilled = false;
    std::array<glm::vec4, 8> m_enclosedBoxes{}; // what the grid was filled for
    uint32_t m_enclosureSlice = 0;

    uint32_t m_parity = 0; // which history image this frame writes
    bool m_historyValid = false;
    uint64_t m_lastFrame = 0, m_lastVersion = 0;
    glm::mat4 m_prevViewProj{1.0f};
    glm::vec3 m_prevCamera{0.0f};
    glm::vec3 m_prevLight{0.0f};
    float m_prevStorage = 1.0f;
};

} // namespace gfx
