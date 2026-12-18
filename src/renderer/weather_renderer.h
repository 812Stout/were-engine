// GPU side of the weather: procedural atmosphere, volumetric clouds, cloud shadows, the lighting
// cube map of the path tracer, the surface water grid and the weather composite.
//
// Per frame (all compute; atmosphere overhaul 2026-12-02, ATMOSPHERE_OVERHAUL_REPORT.md):
//   Prepare (before path tracing / the scene pass)
//     hydrology upload    the CPU surface water grid, when the simulation published a new state
//     Atmosphere LUTs     only when the air changed (turbidity, fog, precipitation): spectral
//                         transmittance + Rayleigh-weighted transmittance (256 x 64), multiple
//                         scattering Psi_ms and clear-sky irradiance (32 x 32 each)
//     Weather Maps        1024^2 x layers: presence / column top / base / type, 160 km per layer
//     Cloud Layer Profile per layer: statistics per altitude (32 bins), the statistical beam
//                         transmittance from each altitude, a summary, and the two-stream
//                         illumination cascade between the layers
//     Cloud Shadow Map    512^2 RGBA: optical depth along the key light through layers >= k, 40 km
//     Sky-View LUT        256 x 128 clear air behind the top cloud layer per view direction
//     Sky Cube Face       one of six 256^2 faces (rotating), blended over its previous content:
//                         the path tracer's sky light, reflections and miss radiance
//     Sky Cube Mips       box-filtered mip chain (rough reflections of the raster weather shading)
//     Sky Lighting        SH projection of the cube: the measured sky light every weather and
//                         scene shader uses, copied to a readback buffer for the CPU
//   Composite (after the HDR image exists, before tone mapping)
//     Sky View            half-resolution clouds + atmosphere, only where sky can be visible
//     Sky Resolve         temporal accumulation (direction reprojection, variance clipping)
//     Weather Composite   full-resolution sky + sun disc, aerial perspective, rain / snow
//
// The descriptor set doubles as set 4 of the path tracing pipeline (weather_common.glsl). All
// weather images stay in VK_IMAGE_LAYOUT_GENERAL. Every shader loop is bounded (watchdog safety).
#pragma once

#include "renderer/gpu_resources.h"
#include "renderer/render_settings.h"
#include "weather/weather_system.h"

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

struct WeatherViewInputs {
    glm::mat4 viewProj{1.0f};   // unjittered
    glm::vec3 cameraPosition{0.0f};
    VkExtent2D extent{};
    float sunAngularRadius = 0.0047f; // radians
    bool rasterDepth = false;   // composite reads the rasterizer's depth buffer (else the path tracer's distances)
    // Whether the depth buffer holds content that must survive the composite (raster depth, or the
    // path tracer's cleared depth for debug lines): it is then in DEPTH_ATTACHMENT_OPTIMAL. Otherwise
    // its layout is undefined and it is transitioned from UNDEFINED.
    bool depthContentValid = false;
    // Volumetric lighting scatters the key light in the air closer than this itself (metres, 0 = off).
    float airHandoverMetres = 0.0f;
};

class WeatherRenderer {
public:
    static constexpr uint32_t kCubeSize = 256;

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown();
    // Weather passes can run (pipelines created). The descriptor set is valid either way.
    bool available() const { return m_available; }
    const std::string& status() const { return m_status; }

    // Render target size changed: (re)creates the sky view and distance images. The device must be idle.
    void resize(VkExtent2D extent, const Image& hdr, const Image& depth);

    VkDescriptorSetLayout setLayout() const { return m_setLayout; }
    VkDescriptorSet descriptorSet(uint32_t slot) const { return m_sets[slot & 1u]; }
    // The sky as seen from the scene, cube view in VK_IMAGE_LAYOUT_GENERAL (valid once prepared).
    VkImageView skyCubeView() const { return m_skyCube.view; }

    // Fills this slot's uniforms and records the prepare passes. Returns false when weather is off.
    bool recordPrepare(VkCommandBuffer cmd, uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view,
                       prof::GpuProfiler& profiler);
    // Sky view, resolve and composite on the HDR image (expected and left in SHADER_READ_ONLY_OPTIMAL).
    // The depth image is left in DEPTH_ATTACHMENT_OPTIMAL (see WeatherViewInputs::depthContentValid).
    void recordComposite(VkCommandBuffer cmd, uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view,
                         prof::GpuProfiler& profiler);

    // Restarts the temporal history and the cube accumulation (big weather changes, teleports).
    void resetHistory() {
        m_historyValid = false;
        m_cubeFramesSinceReset = 0;
        m_shadowHistoryValid = false;
        m_profileReset = true;
        m_layerMapValid = {};
    }
    // The latest sky light / cloud statistics the GPU measured (a few frames old; valid = false
    // until the first readback).
    const weather::GpuLightingFeedback& lightingFeedback() const { return m_feedback; }
    uint64_t memoryBytes() const;
    uint32_t hydrologyWidth() const { return m_hydrology.extent.width; }
    uint32_t hydrologyHeight() const { return m_hydrology.extent.height; }

private:
    VkPipeline loadPipeline(const char* file, const char* name);
    Image createImage3D(uint32_t size, VkFormat format, const char* name);
    void createStaticImages();
    void destroySizedImages();
    void writeDescriptors();
    void ensureHydrologyImage(uint32_t width, uint32_t height);
    void fillUniforms(uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view);
    void dispatch(VkCommandBuffer cmd, uint32_t slot, VkPipeline pipeline, uint32_t mode, uint32_t face, uint32_t x,
                  uint32_t y, uint32_t z, float blend);
    void readLightingFeedback(uint32_t slot);
    std::filesystem::path skyAssetDirectory() const;
    Image uploadSkyImage(const std::filesystem::path& path, const glm::vec4& fallback, const char* name, bool& loaded,
                         float* valueScale = nullptr);
    void loadNightSkyAssets();
    void createBlueNoise();
    void createSizedImages();

    static constexpr uint32_t kCubeMips = 9; // 256 .. 1

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;
    bool m_available = false;
    std::string m_status = "not initialised";

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_lutPipeline = VK_NULL_HANDLE;          // atmo_transmittance.comp
    VkPipeline m_multiScatterPipeline = VK_NULL_HANDLE; // atmo_multiscatter.comp (Psi_ms + sky irradiance)
    VkPipeline m_skyViewLutPipeline = VK_NULL_HANDLE;   // atmo_skyview.comp
    VkPipeline m_noisePipeline = VK_NULL_HANDLE;
    VkPipeline m_mapPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadowPipeline = VK_NULL_HANDLE;
    VkPipeline m_skyPipeline = VK_NULL_HANDLE;
    VkPipeline m_resolvePipeline = VK_NULL_HANDLE;
    VkPipeline m_compositePipeline = VK_NULL_HANDLE;
    VkPipeline m_layerPipeline = VK_NULL_HANDLE;
    VkPipeline m_skyLightingPipeline = VK_NULL_HANDLE;
    VkPipeline m_starPipeline = VK_NULL_HANDLE;
    VkPipeline m_meterPipeline = VK_NULL_HANDLE;
    VkSampler m_linearMipRepeatU = VK_NULL_HANDLE;
    VkSampler m_linearMipClamp = VK_NULL_HANDLE;
    VkSampler m_linearClamp = VK_NULL_HANDLE;
    VkSampler m_linearRepeat = VK_NULL_HANDLE;
    VkSampler m_nearestClamp = VK_NULL_HANDLE;

    std::array<Buffer, 2> m_uniforms;
    Image m_transmittance;   // 256 x 64 RGBA32F: band-integrated sunlight transmittance
    Image m_rayleighLut;     // 256 x 64 RGBA32F: Rayleigh-weighted transmittance
    Image m_multiScatter;    // 32 x 32 RGBA32F: Psi_ms
    Image m_skyIrradiance;   // 96 x 32 RGBA32F: clear-sky light (irradiance up, mean radiance above / below)
    Image m_skyViewLut;      // 256 x 128 RGBA32F: clear air behind the top cloud layer
    Image m_shapeNoise;      // 128^3 RGBA8
    Image m_detailNoise;     // 32^3 RGBA8
    Image m_warpNoise;       // 64^3 RGBA8: vector noise (domain warp, base undulation)
    Image m_blueNoise;       // 64^2 R16 UNORM: void-and-cluster ranks
    Image m_weatherMap;      // 1024^2 x kMaxCloudLayers RGBA16F array: presence, column top, column base, local type
    std::array<Image, 2> m_cloudShadow; // 512^2 RGBA32F, ping-pong by slot (temporal accumulation)
    Image m_skyCube;         // 6 x 256^2 RGBA16F, 9 mips (cube view for sampling)
    Image m_cloudProfile;    // 32 x (layers x 5) RGBA32F: per layer statistics, far fields (Sun, Moon), summary, illumination
    Image m_milkyWay;        // 2048 x 1024 RGBA16F mips: Milky Way / diffuse starlight (J2000), units
    Image m_moonAlbedo;      // 2048 x 1024 RGBA16F mips: lunar albedo pattern (near-side mean 1)
    Image m_moonNormal;      // 2048 x 1024 RGBA16F mips: lunar normals (east, north, up)
    Buffer m_stars;          // GpuStar[m_starCount]
    uint32_t m_starCount = 0;
    bool m_milkyWayLoaded = false;
    float m_milkyWayScale = 0.0f; // stored value -> radiance (renderer units), from the file header
    Image m_starAccum;       // (3 x width) x height R32_UINT, fixed-point star illuminance
    Buffer m_skyLighting;    // SkyLightingData, device-local
    std::array<Buffer, 2> m_skyLightingReadback;
    std::array<bool, 2> m_readbackPending{};
    weather::GpuLightingFeedback m_feedback;
    uint32_t m_profileFrames = 0;
    bool m_profileReset = false;
    uint32_t m_skyLightingFrames = 0;
    VkImageView m_skyCubeArrayView = VK_NULL_HANDLE; // 2D array view for storage
    Image m_hydrology;       // w x h RGBA32UI (1x1 placeholder without a grid)
    std::array<Buffer, 2> m_hydrologyStaging;
    uint64_t m_hydrologyVersion = 0;
    bool m_hydrologyValid = false;
    glm::vec4 m_hydroGrid{0.0f};
    glm::vec4 m_hydroGrid2{0.0f};

    // Size dependent.
    VkExtent2D m_extent{};
    Image m_skyRaw;                    // half resolution, this frame's samples
    std::array<Image, 2> m_skyView{};  // half resolution, accumulated (ping-pong by slot)
    Image m_sceneDistance;             // full resolution R32F (path tracer writes)
    VkImageView m_hdrView = VK_NULL_HANDLE;   // not owned
    VkImage m_hdrImage = VK_NULL_HANDLE;
    VkImageView m_depthView = VK_NULL_HANDLE; // not owned
    VkImage m_depthImage = VK_NULL_HANDLE;

    // State.
    glm::mat4 m_prevViewProj{1.0f};
    bool m_historyValid = false;
    uint32_t m_frame = 0;
    uint32_t m_cubeFace = 0;
    uint32_t m_cubeFramesSinceReset = 0;
    glm::vec4 m_lutKey{-1.0f};
    bool m_lutValid = false;
    glm::vec4 m_lastCloudKey{-1.0f};
    glm::vec2 m_mapCentre{0.0f};     // this frame's cloud shadow map centre (world ground frame, m)
    uint32_t m_skyDivisor = 2;       // sky view resolution divisor the sized images were created with
    // Weather maps are regenerated one layer per frame (round robin); each slice keeps the centre it was
    // generated with (the shaders read it from the uniforms), so a slice never swims.
    std::array<glm::vec2, 4> m_layerMapCentre{};
    std::array<bool, 4> m_layerMapValid{};
    std::array<float, 4> m_layerMapKey{};
    uint32_t m_mapRoundRobin = 0;
    VkExtent2D m_requestedExtent{};
    glm::vec2 m_shadowCentre{0.0f};  // centre of the last cloud shadow map written
    int m_shadowWrittenSlot = -1;
    bool m_shadowHistoryValid = false;
    WeatherDebugView m_lastDebugView = WeatherDebugView::None;
};

} // namespace gfx
