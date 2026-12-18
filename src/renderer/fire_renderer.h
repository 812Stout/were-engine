// Volumetric fire and smoke: GPU side (shaders/fire_*.comp, FIRE variants of pathtrace.rgen).
//
// Per frame, when an emitter is enabled:
//   Prepare (before path tracing / the scene pass)
//     Fire Simulation     every simulated emitter advances (fire_simulation.h)
//     VDB upload          streamed sequence frames, a bounded amount per frame
//     Fire Medium         coarse optical copy of each volume (emission, extinction)
//     Fire Lights         cumulative distribution of the emitted power (light sampling)
//     Fire Light Grid     sun, sky and fire light arriving in each volume
//   Path tracing          set 5: light sampling, smoke shadows, fire in reflections (fire_pt.glsl)
//   Composite (after the weather composite, before the camera optics and tone mapping)
//     Fire March          blackbody emission, scattering and absorption along camera rays
//     Fire Temporal       reprojected accumulation
//     Fire Filter         spatial denoising
//     Fire Composite      over the HDR image, refracted by the hot air
//
// Only the screen rectangle the volumes cover is processed. All images stay in GENERAL layout.
#pragma once

#include "fire/fire_params.h"
#include "fire/vdb_stream.h"
#include "renderer/fire_simulation.h"
#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;

struct FireViewInputs {
    glm::mat4 viewProj{1.0f}; // unjittered
    glm::vec3 cameraPosition{0.0f};
    VkExtent2D extent{};
    float pixelAngle = 0.001f; // radians per output pixel
    glm::vec3 sunDirection{0.0f, 1.0f, 0.0f};
    glm::vec3 sunIrradiance{0.0f};
    float sunAngularRadius = 0.0047f;
    glm::vec3 ambientSky{0.0f};
    glm::vec3 ambientGround{0.0f};
    bool weatherSky = false;      // sky light from the weather's cube map
    bool environmentSky = false;  // ... from the HDR environment
    float skyIntensity = 1.0f;
    VkImageView weatherCube = VK_NULL_HANDLE; // GENERAL layout
    VkImageView environmentCube = VK_NULL_HANDLE;
    float preExposure = 1.0f;     // scale of the HDR image's contents
    bool rasterDepth = false;     // depth buffer (else the path tracer's distances)
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    uint64_t sceneVersion = 0;
    float worldScale = 1.0f;      // world units per metre
};

// What the CPU knows about a fire's light (a few frames old): the rasterizer lights the scene with it.
struct FireLightEstimate {
    glm::vec3 position{0.0f};
    glm::vec3 intensity{0.0f}; // radiance x area (renderer units x world units^2), isotropic
};

class FireRenderer {
public:
    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown();
    bool available() const { return m_available; }
    const std::string& status() const { return m_status; }

    // Render target size changed. The device must be idle.
    void resize(VkExtent2D extent, const Image& hdr, const Image& depth);

    VkDescriptorSetLayout setLayout() const { return m_setLayout; }
    VkDescriptorSet descriptorSet(uint32_t slot) const { return m_sets[slot & 1u]; }

    // Simulation, streaming and lighting. False when there is no fire to render this frame.
    bool recordPrepare(VkCommandBuffer cmd, uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view,
                       prof::GpuProfiler& profiler);
    // Over the HDR image (expected and left in SHADER_READ_ONLY_OPTIMAL). The raster depth buffer
    // is expected and left in DEPTH_ATTACHMENT_OPTIMAL.
    void recordComposite(VkCommandBuffer cmd, uint32_t slot, const FireViewInputs& view, prof::GpuProfiler& profiler);
    bool active() const { return m_active; }
    // Changes whenever the fires do (reference accumulation restarts on it).
    uint64_t stateVersion() const { return m_stateVersion; }

    void resetHistory() { m_historyValid = false; }
    const std::vector<FireLightEstimate>& lights() const { return m_lights; }
    // Result of the last composite (a = transmittance), valid while active: the lens flare's sun test.
    VkImageView filteredView() const { return m_filteredColor.view; }
    glm::ivec4 filteredRect() const { return m_rect; } // its valid pixels: min xy, max xy
    glm::uvec2 filteredSize() const { return {m_filteredColor.extent.width, m_filteredColor.extent.height}; }
    uint64_t memoryBytes() const;

    struct VolumeInfo {
        uint32_t emitterId = 0;
        std::string text;     // one line for the UI
        uint64_t bytes = 0;
        float power = 0.0f;   // luminous power proxy (see FireLightEstimate)
    };
    std::vector<VolumeInfo> volumeInfo() const;
    uint64_t vdbPoolBytes() const { return m_pool.size; }
    uint64_t vdbResidentBytes() const;
    bool streamIdle() const { return m_stream.idle(); }

    // Reads a simulated volume back: (density, kelvin, flame) per cell, x fastest. Blocks.
    bool readSimulation(const fire::FireEmitter& emitter, glm::ivec3& dims, float& cellSize, std::vector<glm::vec3>& out);

private:
    struct Volume {
        uint32_t emitterId = 0;
        std::string name;
        // simulation
        FireSimulation simulation;
        glm::vec3 simSize{0.0f};
        uint32_t simResolution = 0;
        uint32_t resetCounter = 0;
        // sequence
        uint64_t sequence = 0;
        std::vector<std::filesystem::path> files;
        double playhead = 0.0; // seconds
        uint32_t shownA = 0, shownB = 0;
        bool haveShown = false;
        glm::vec3 localMin{0.0f}, localMax{0.0f}; // grow-only bounds of the frames seen
        bool haveBounds = false;
        std::string problem;
        // both
        glm::uvec3 grid{0};
        Image medium, light;
        VkDescriptorSet set = VK_NULL_HANDLE;
        bool layoutsReady = false;
        uint32_t lightFrames = 0;
        // this frame
        bool visible = false;
        glm::mat4 boxToWorld{1.0f};
        glm::vec3 extent{1.0f}; // world units
        float voxel = 0.0f;     // world units
        float unitsPerMetre = 1.0f;
        uint32_t frameA = 0, frameB = 0;
        float blend = 0.0f;
        float power = 0.0f;
    };
    struct ResidentFrame {
        VkDeviceSize offset = 0, size = 0;
        VkDeviceSize uploaded = 0;
        uint64_t lastUsed = 0;
        std::shared_ptr<const fire::VdbFrame> data; // until fully uploaded (metadata kept after)
        glm::mat4 indexToLocal{1.0f};
        glm::vec3 localMin{0.0f}, localMax{0.0f};
        float voxelSize = 0.1f;
        bool ready() const { return uploaded >= size; }
    };

    VkPipeline loadPipeline(const char* file, const char* name);
    void destroyVolume(Volume& volume);
    void destroySized();
    void ensureSized(uint32_t divisor);
    Volume* findVolume(uint32_t emitterId);
    void updateVolumes(VkCommandBuffer cmd, uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view,
                       prof::GpuProfiler& profiler);
    void updateSequence(Volume& volume, const fire::FireEmitter& emitter, const fire::FireSettings& settings,
                        std::vector<fire::VdbStream::Request>& wanted);
    bool ensurePool(const fire::FireSettings& settings);
    bool allocate(VkDeviceSize size, VkDeviceSize& offset);
    void recordUploads(VkCommandBuffer cmd, uint32_t slot);
    void ensureGrid(VkCommandBuffer cmd, Volume& volume, const fire::FireSettings& settings);
    void fillUniforms(uint32_t slot, const fire::FireSettings& settings, const FireViewInputs& view);
    void writeDescriptors(uint32_t slot, const FireViewInputs& view);
    uint64_t freeVideoMemory() const;

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    bool m_available = false;
    std::string m_status = "not initialised";

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_volumeSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    std::vector<VkDescriptorSet> m_freeVolumeSets;
    VkPipelineLayout m_layout = VK_NULL_HANDLE;
    VkPipeline m_mediumPipeline = VK_NULL_HANDLE;
    VkPipeline m_cellsPipeline = VK_NULL_HANDLE;
    VkPipeline m_cdfPipeline = VK_NULL_HANDLE;
    VkPipeline m_lightPipeline = VK_NULL_HANDLE;
    VkPipeline m_marchPipeline = VK_NULL_HANDLE;
    VkPipeline m_temporalPipeline = VK_NULL_HANDLE;
    VkPipeline m_filterPipeline = VK_NULL_HANDLE;
    VkPipeline m_compositePipeline = VK_NULL_HANDLE;
    VkSampler m_linearClamp = VK_NULL_HANDLE;
    VkSampler m_cubeSampler = VK_NULL_HANDLE;
    FireSimulationPipelines m_simulationPipelines;

    std::array<Buffer, 2> m_uniforms;
    Buffer m_blackbody;
    Buffer m_lightBuffer;                  // FireLights (fire_common.glsl)
    std::array<Buffer, 2> m_lightReadback;
    struct Readback {
        bool pending = false;
        std::vector<uint32_t> emitterIds;
        std::vector<glm::vec3> colors;
    };
    std::array<Readback, 2> m_readback;

    std::vector<std::unique_ptr<Volume>> m_volumes;  // one per enabled emitter, in emitter order
    std::vector<Volume*> m_shown;                    // this frame's, index = FireData.volumes[]
    std::vector<fire::FireEmitter> m_shownEmitters;

    // VDB streaming.
    fire::VdbStream m_stream;
    Buffer m_pool;                                   // NanoVDB grids of the resident frames
    std::array<Buffer, 2> m_staging;
    std::map<fire::VdbKey, ResidentFrame> m_resident;
    std::map<fire::VdbKey, std::string> m_failed;
    uint64_t m_frame = 0;

    // Size dependent (created when the first fire appears).
    VkExtent2D m_extent{};
    uint32_t m_divisor = 0;
    Image m_distance;        // R32F, output resolution (path tracer)
    Image m_rawColor, m_rawInfo;
    std::array<Image, 2> m_historyColor{}, m_historyInfo{};
    Image m_filteredColor, m_filteredInfo;
    Image m_hdrCopy;
    bool m_sizedLayoutsReady = false;
    VkImage m_hdrImage = VK_NULL_HANDLE;
    VkImageView m_hdrView = VK_NULL_HANDLE;
    VkImage m_depthImage = VK_NULL_HANDLE;
    VkImageView m_depthView = VK_NULL_HANDLE;

    bool m_active = false;
    bool m_historyValid = false;
    uint32_t m_parity = 0;
    glm::mat4 m_prevViewProj{1.0f};
    glm::ivec4 m_rect{0}, m_prevRect{0};
    uint64_t m_stateVersion = 1;
    uint64_t m_volumesHash = 0;
    uint64_t m_lightFrame = 0;
    std::vector<FireLightEstimate> m_lights;
};

} // namespace gfx
