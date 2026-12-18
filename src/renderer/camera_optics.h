// The camera between the scene and the sensor: veiling glare (bloom), lens flare, the diffraction star
// of the aperture, vignetting, lateral chromatic aberration, film grain and white balance.
//
// Runs on the finished HDR image and writes its own image, which the tone mapper reads: the HDR target
// keeps the scene's radiance (measurements, HDR captures and the path tracer's accumulation see no
// optics).
//
//   bloom      the image convolved with a wide point spread function of unit energy, built from a
//              pyramid; 'bloomStrength' is the share of the light the lens scatters (real lenses 1-5 %).
//              No threshold: everything scatters, only what is bright shows.
//   flare      sunlight reflected twice between the glass surfaces of a real 50 mm f/2 double-Gauss
//              lens, traced ray by ray through its prescription (Hullin et al. 2011): where the ghosts
//              lie, how big, how bright and what colour follows from glass, coating and aperture.
//   starburst  Fraunhofer diffraction at the aperture's blades (an even number n gives n spikes, an
//              odd one 2n).
// The sun's visibility is ray traced (so a sun just outside the frame still flares) and dimmed by
// clouds, smoke and fire. Without ray tracing the depth buffer answers for a sun inside the frame.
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

struct CameraOpticsInputs {
    glm::mat4 viewProj{1.0f};
    glm::vec3 cameraPosition{0.0f};
    glm::vec3 sunDirection{0.0f, 1.0f, 0.0f};
    glm::vec3 sunIrradiance{0.0f};  // at the camera, renderer units, clouds not applied
    float cloudTransmittance = 1.0f;
    float sunAngularRadius = 0.00465f;
    float tanHalfFovY = 0.5f;
    float aspect = 1.0f;
    float preExposure = 1.0f;       // scale of the HDR image's contents
    bool rayTraced = false;         // the three sets below are bound and the TLAS exists
    bool depthValid = false;        // the depth buffer holds this frame's scene
    VkDescriptorSet frameSet = VK_NULL_HANDLE, sceneSet = VK_NULL_HANDLE, geometrySet = VK_NULL_HANDLE;
    // Fire and smoke over the sun (VK_NULL_HANDLE = none): the filtered fire image and its valid pixels.
    VkImageView fireView = VK_NULL_HANDLE;
    glm::ivec4 fireRect{0};
    glm::uvec2 fireSize{0};
};

class CameraOptics {
public:
    // With ray tracing the sun test uses the renderer's sets 0-2 (may be null without).
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
              VkDescriptorSetLayout sceneSetLayout, VkDescriptorSetLayout geometrySetLayout);
    void shutdown();
    // Device idle. (Re)creates the images for a new output size.
    void resize(VkExtent2D extent, const Image& hdr, const Image& depth);

    // HDR in SHADER_READ_ONLY_OPTIMAL (kept). Afterwards outputView() is in SHADER_READ_ONLY_OPTIMAL for
    // fragment shaders. 'slot' = frame in flight.
    void record(VkCommandBuffer cmd, uint32_t slot, const CameraOpticsSettings& settings, const CameraOpticsInputs& inputs,
                prof::GpuProfiler& profiler);

    bool available() const { return m_available; }
    VkImageView outputView() const { return m_output.view; }
    uint64_t memoryBytes() const;

    // The lens and its ghosts (tests): focal length from the prescription, in mm.
    static double lensFocalLength();

private:
    static constexpr uint32_t kMaxLevels = 8;
    struct Bloom {
        Image image;
        std::vector<VkImageView> views; // one per level
        std::vector<VkDescriptorSet> down, up;
    };
    void destroySized();
    void buildLens();
    VkPipeline computePipeline(const char* file, VkPipelineLayout layout, const char* name);

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    bool m_available = false;
    VkExtent2D m_extent{};
    VkImage m_hdrImage = VK_NULL_HANDLE;
    VkImageView m_hdrView = VK_NULL_HANDLE;
    VkImage m_depthImage = VK_NULL_HANDLE;
    VkImageView m_depthView = VK_NULL_HANDLE;

    VkSampler m_sampler = VK_NULL_HANDLE, m_pointSampler = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE, m_bloomSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE, m_bloomPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    VkPipelineLayout m_layout = VK_NULL_HANDLE, m_sunRtLayout = VK_NULL_HANDLE, m_bloomLayout = VK_NULL_HANDLE;
    VkPipeline m_downPipeline = VK_NULL_HANDLE, m_upPipeline = VK_NULL_HANDLE, m_sunPipeline = VK_NULL_HANDLE, m_sunRtPipeline = VK_NULL_HANDLE,
               m_compositePipeline = VK_NULL_HANDLE, m_ghostPipeline = VK_NULL_HANDLE;
    std::array<Buffer, 2> m_uniforms;
    Buffer m_sunBuffer, m_lensBuffer;
    bool m_sunCleared = false;
    uint32_t m_ghostCount = 0;
    double m_focalLength = 50.0, m_sensorZ = 0.0; // mm
    Bloom m_bloom;
    Image m_flare, m_output;
    uint64_t m_frame = 0;
};

} // namespace gfx
