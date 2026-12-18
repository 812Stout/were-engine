#include "renderer/weather_renderer.h"

#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"
#include "weather/atmosphere_model.h"
#include "weather/hydrology.h"
#include "weather/spectral.h"
#include "weather/weather_system.h"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <string>
#include <fstream>

namespace gfx {

namespace {

// Mirrors 'CloudLayerData' in shaders/weather_common.glsl.
struct CloudLayerUniform {
    glm::vec4 altitude;
    glm::vec4 shape;
    glm::vec4 motion;
    glm::vec4 form;
    glm::vec4 mapInfo;
    glm::vec4 shearDir;
};

// Mirrors 'WeatherData' in shaders/weather_common.glsl (std140).
struct WeatherUniforms {
    glm::mat4 viewProj;
    glm::mat4 invViewProj;
    glm::mat4 prevViewProj;
    glm::vec4 cameraPosition;
    glm::vec4 sunDirection;
    glm::vec4 solarIrradiance;
    glm::vec4 rayleighScattering;
    glm::vec4 mieScattering;
    glm::vec4 mieAbsorption;
    glm::vec4 ozoneAbsorption;
    glm::vec4 atmosphereParams;
    glm::vec4 cloudLayer;
    glm::vec4 cloudQuality;
    glm::vec4 cloudMisc;
    glm::vec4 wind;
    glm::vec4 precipitation;
    glm::vec4 fog;
    glm::vec4 lightning;
    glm::vec4 hydroGrid;
    glm::vec4 hydroGrid2;
    glm::vec4 shadowMap;
    glm::vec4 resolution;
    glm::vec4 groundIrradiance;
    glm::vec4 skyAmbient;
    glm::vec4 skyZenith;
    glm::vec4 precipitation2;
    glm::vec4 skyAboveClouds;
    glm::vec4 sunAboveClouds;
    glm::vec4 moonDirection;
    glm::vec4 moonIrradiance;
    glm::vec4 moonAxisX;
    glm::vec4 moonAxisY;
    glm::vec4 moonAxisZ;
    glm::vec4 sunFromMoon;
    glm::vec4 moonAboveClouds;
    glm::vec4 moonSkyAboveClouds;
    glm::vec4 celestial0;
    glm::vec4 celestial1;
    glm::vec4 celestial2;
    glm::vec4 nightSky;
    glm::vec4 skyglowColour;
    glm::vec4 noiseInfo;
    CloudLayerUniform cloudLayers[weather::kMaxCloudLayers];
    glm::uvec4 flags;
};
static_assert(sizeof(WeatherUniforms) == 3 * 64 + 39 * 16 + weather::kMaxCloudLayers * 6 * 16 + 16);

// Mirrors 'SkyLighting' in shaders/weather_common.glsl (std430).
struct SkyLightingData {
    glm::vec4 sh[9];
    glm::vec4 irradianceUp;
    glm::vec4 averageRadiance;
    glm::vec4 feedback;
    glm::vec4 sceneMeter; // x log-average luminance of the final HDR frame (scene_meter.comp), y valid
};
static_assert(sizeof(SkyLightingData) == 13 * 16);

// Mirrors 'Star' in shaders/star_splat.comp.
struct GpuStar {
    glm::vec4 directionFlux;
    glm::vec4 colour;
};
constexpr float kStarFixedPointScale = 1e17f; // illuminance (units) -> r32ui counts in the star accumulation

// Mirrors the push constants of the weather compute shaders.
struct WeatherPush {
    uint32_t mode;
    uint32_t face;
    uint32_t frame;
    float blend;
};

constexpr uint32_t kFlagEnabled = 1u;
constexpr uint32_t kFlagHydrology = 2u;
constexpr uint32_t kFlagShadowMap = 4u;
constexpr uint32_t kFlagRasterDepth = 8u;
constexpr uint32_t kFlagPrecipitation = 16u;
constexpr uint32_t kFlagSurfaces = 32u;
constexpr uint32_t kFlagHistory = 64u;
constexpr uint32_t kFlagQuarter = 128u;
constexpr uint32_t kFlagCloudStats = 256u;
constexpr uint32_t kFlagSkyLight = 512u;
constexpr uint32_t kFlagSkyViewLut = 1024u;
constexpr uint32_t kFlagReference = 2048u;
constexpr uint32_t kCloudProfileBins = 32; // shaders: kCloudProfileBins (weather_common.glsl)
constexpr uint32_t kCloudProfileRows = 5;  // shaders: kCloudProfileRows (rows per layer)
constexpr uint32_t kSkyViewLutWidth = 256, kSkyViewLutHeight = 128;
constexpr uint32_t kBlueNoiseSize = 64;

constexpr float kWeatherMapExtent = 160000.0f; // metres (shaders: kWeatherMapExtent / kExtent)
constexpr uint32_t kWeatherMapSize = 1024;
constexpr float kShadowMapExtent = 40000.0f;
constexpr uint32_t kShadowMapSize = 512;
constexpr float kMaxCloudMarch = 70000.0f;     // metres of cloud layer marched per ray

enum Binding : uint32_t {
    kUniforms = 0,
    kTransmittance = 1,
    kShape = 2,
    kDetail = 3,
    kWeatherMapSampled = 4,      // 2D array, one slice per cloud layer
    kCloudShadowSampled = 5,
    kSkyCubeSampled = 6,
    kHydrologySampled = 7,
    kSkyViewSampled = 8,
    kRayleighSampled = 9,        // Rayleigh-weighted transmittance LUT
    kTransmittanceStorage = 10,
    kShapeStorage = 11,
    kDetailStorage = 12,
    kWeatherMapStorage = 13,
    kCloudShadowStorage = 14,
    kSkyCubeStorage = 15,
    kSkyRawStorage = 16,
    kSkyViewStorage = 17,
    kSkyHistorySampled = 18,
    kHdrStorage = 19,
    kDistanceStorage = 20,
    kDepthSampled = 21,
    kRayleighStorage = 22,
    kCloudShadowHistory = 23,    // the other slot's cloud shadow map (temporal accumulation)
    kSkyRawSampled = 24,         // this frame's raw sky samples, read by the composite's debug view
    kSkyLightingBuffer = 25,     // measured sky light (sky_lighting.comp), storage buffer
    kCloudProfileSampled = 26,   // cloud layer statistics, far fields, illumination (cloud_layer.comp)
    kCloudProfileStorage = 27,
    kMilkyWaySampled = 28,       // Milky Way / diffuse starlight (assets/sky/generated/milkyway.bin)
    kMoonAlbedoSampled = 29,     // lunar albedo pattern
    kMoonNormalSampled = 30,     // lunar surface normals
    kStarBuffer = 31,            // catalogue stars (storage buffer)
    kStarAccumStorage = 32,      // star accumulation, r32ui, 3 texels per pixel
    kMultiScatterSampled = 33,   // Psi_ms LUT
    kMultiScatterStorage = 34,
    kSkyIrradianceSampled = 35,  // clear-sky irradiance LUT
    kSkyIrradianceStorage = 36,
    kSkyViewLutSampled = 37,     // sky-view LUT (clear air behind the clouds)
    kSkyViewLutStorage = 38,
    kWarpSampled = 39,           // vector warp noise
    kWarpStorage = 40,
    kBlueNoiseSampled = 41,      // blue-noise mask
    kBindingCount = 42,
};

bool isStorage(uint32_t b) {
    return (b >= kTransmittanceStorage && b <= kSkyViewStorage) || b == kHdrStorage || b == kDistanceStorage || b == kRayleighStorage ||
           b == kCloudProfileStorage || b == kStarAccumStorage || b == kMultiScatterStorage || b == kSkyIrradianceStorage ||
           b == kSkyViewLutStorage || b == kWarpStorage;
}
bool isSampler(uint32_t b) {
    return (b >= kTransmittance && b <= kRayleighSampled) || b == kSkyHistorySampled || b == kDepthSampled || b == kCloudShadowHistory ||
           b == kSkyRawSampled || b == kCloudProfileSampled || b == kMilkyWaySampled || b == kMoonAlbedoSampled || b == kMoonNormalSampled ||
           b == kMultiScatterSampled || b == kSkyIrradianceSampled || b == kSkyViewLutSampled || b == kWarpSampled || b == kBlueNoiseSampled;
}
bool isStorageBuffer(uint32_t b) { return b == kSkyLightingBuffer || b == kStarBuffer; }

// Blue-noise mask by void-and-cluster (Ulichney 1993): ranks of a 64 x 64 toroidal pattern whose every
// threshold is a blue-noise point set (Gaussian energy, sigma 1.5 texels). Deterministic; ~30 ms once.
std::vector<uint16_t> voidAndCluster(uint32_t size) {
    const int n = static_cast<int>(size), count = n * n;
    std::vector<float> kernel(count);
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            const int dx = std::min(x, n - x), dy = std::min(y, n - y);
            kernel[y * n + x] = std::exp(-static_cast<float>(dx * dx + dy * dy) / (2.0f * 1.5f * 1.5f));
        }
    std::vector<uint8_t> pattern(count, 0);
    std::vector<float> energy(count, 0.0f);
    const auto toggle = [&](int i, bool on) {
        pattern[i] = on ? 1 : 0;
        const int px = i % n, py = i / n;
        const float sign = on ? 1.0f : -1.0f;
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x) energy[y * n + x] += sign * kernel[((y - py + n) % n) * n + ((x - px + n) % n)];
    };
    const auto tightestCluster = [&]() {
        int best = -1;
        for (int i = 0; i < count; ++i)
            if (pattern[i] && (best < 0 || energy[i] > energy[best])) best = i;
        return best;
    };
    const auto largestVoid = [&]() {
        int best = -1;
        for (int i = 0; i < count; ++i)
            if (!pattern[i] && (best < 0 || energy[i] < energy[best])) best = i;
        return best;
    };
    // Initial pattern: 10 % of the texels from a fixed LCG, then relaxed until stable.
    uint32_t state = 12345u;
    const int ones = count / 10;
    for (int k = 0; k < ones;) {
        state = state * 1664525u + 1013904223u;
        const int i = static_cast<int>((state >> 8) % static_cast<uint32_t>(count));
        if (!pattern[i]) {
            toggle(i, true);
            ++k;
        }
    }
    for (int iter = 0; iter < 4 * count; ++iter) {
        const int c = tightestCluster();
        toggle(c, false);
        const int v = largestVoid();
        if (v == c) {
            toggle(c, true);
            break;
        }
        toggle(v, true);
    }
    const std::vector<uint8_t> initial = pattern;
    const std::vector<float> initialEnergy = energy;
    std::vector<int> rank(count, -1);
    for (int r = ones - 1; r >= 0; --r) { // phase 1: remove the tightest clusters
        const int c = tightestCluster();
        toggle(c, false);
        rank[c] = r;
    }
    pattern = initial;
    energy = initialEnergy;
    for (int r = ones; r < count; ++r) { // phases 2 and 3: fill the largest voids
        const int v = largestVoid();
        toggle(v, true);
        rank[v] = r;
    }
    std::vector<uint16_t> out(count);
    for (int i = 0; i < count; ++i) out[i] = static_cast<uint16_t>((static_cast<float>(rank[i]) + 0.5f) / static_cast<float>(count) * 65535.0f);
    return out;
}

// Fragment: the rasterizer's weather shading variant (mesh_pbr_wx*.frag) binds this set as set 3.
constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_MISS_BIT_KHR |
                                       VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR |
                                       VK_SHADER_STAGE_FRAGMENT_BIT;
constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
// Stages that read the weather resources. The ray tracing stage only exists (and may only appear in
// barriers: VUID-VkMemoryBarrier2-*StageMask-07946) when the ray tracing pipeline feature is on.
VkPipelineStageFlags2 shaderReaders(const VulkanContext& context) {
    return VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
           (context.rayTracingEnabled ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : VkPipelineStageFlags2(0));
}
const glm::vec4 kLabelWeather{0.55f, 0.75f, 1.0f, 1.0f};

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                   VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

void computeToCompute(VkCommandBuffer cmd) {
    memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

uint32_t groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

} // namespace

VkPipeline WeatherRenderer::loadPipeline(const char* file, const char* name) {
    VkShaderModule module = loadShaderModule(*m_context, m_shaderDirectory / file);
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        pipeline = createComputePipeline(*m_context, module, m_pipelineLayout, name);
    } catch (...) {
        vkDestroyShaderModule(m_context->device, module, nullptr);
        throw;
    }
    vkDestroyShaderModule(m_context->device, module, nullptr);
    return pipeline;
}

Image WeatherRenderer::createImage3D(uint32_t size, VkFormat format, const char* name) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_3D;
    info.format = format;
    info.extent = {size, size, size};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    Image image;
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateImage(m_context->allocator, &info, &allocInfo, &image.handle, &image.allocation, &result));
    image.format = format;
    image.extent = {size, size};
    image.sizeBytes = result.size;
    vmaSetAllocationName(m_context->allocator, image.allocation, name);
    dbg::setObjectName(VK_OBJECT_TYPE_IMAGE, image.handle, name);
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.handle;
    view.viewType = VK_IMAGE_VIEW_TYPE_3D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VK_CHECK(vkCreateImageView(m_context->device, &view, nullptr, &image.view));
    return image;
}

void WeatherRenderer::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;

    // --- descriptor set layout (also set 4 of the path tracing pipeline) ----------------------
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorBindingFlags> bindingFlags;
    for (uint32_t b = 0; b < kBindingCount; ++b) {
        const VkDescriptorType type = b == kUniforms            ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                      : isStorageBuffer(b)      ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                      : isStorage(b)            ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings.push_back({b, type, 1, kStages, nullptr});
        bindingFlags.push_back(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT);
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    flagsInfo.bindingCount = static_cast<uint32_t>(bindingFlags.size());
    flagsInfo.pBindingFlags = bindingFlags.data();
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.pNext = &flagsInfo;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, m_setLayout, "Weather Set Layout");

    const VkDescriptorPoolSize poolSizes[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * 24},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * 20},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * 2}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 4;
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
    const VkDescriptorSetLayout layouts[2] = {m_setLayout, m_setLayout};
    VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    setInfo.descriptorPool = m_pool;
    setInfo.descriptorSetCount = 2;
    setInfo.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(device, &setInfo, m_sets.data()));
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_sets[0], "Weather Set (slot 0)");
    dbg::setObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET, m_sets[1], "Weather Set (slot 1)");

    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(WeatherPush)};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &m_setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &push;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &m_pipelineLayout));

    // --- samplers --------------------------------------------------------------------------------
    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = VK_FILTER_LINEAR;
    sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.maxLod = 0.0f;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linearClamp));
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linearRepeat));
    sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
    sampler.addressModeU = sampler.addressModeV = sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_nearestClamp));
    // The sky cube's mip chain (rough reflections and sky light sampling).
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linearMipClamp));
    // Equirectangular sky / Moon maps: wrap around in u (longitude), clamp at the poles.
    sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VK_CHECK(vkCreateSampler(device, &sampler, nullptr, &m_linearMipRepeatU));

    for (uint32_t i = 0; i < 2; ++i) {
        m_uniforms[i] = createBuffer(context, sizeof(WeatherUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, BufferMemory::CpuToGpu,
                                     i == 0 ? "Weather Uniforms 0" : "Weather Uniforms 1");
        std::memset(m_uniforms[i].mapped, 0, sizeof(WeatherUniforms));
        // Readback of the measured sky light (one per frame slot: read after the slot's fence).
        m_skyLightingReadback[i] = createBuffer(context, sizeof(SkyLightingData), VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuToCpu,
                                                i == 0 ? "Sky Lighting Readback 0" : "Sky Lighting Readback 1");
        std::memset(m_skyLightingReadback[i].mapped, 0, sizeof(SkyLightingData));
    }
    // Device-local: written by one dispatch per frame, read by every weather / scene shader.
    m_skyLighting = createBuffer(context, sizeof(SkyLightingData),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 BufferMemory::GpuOnly, "Sky Lighting");
    createStaticImages();
    writeDescriptors();

    // --- pipelines and the one-time noise generation -----------------------------------------
    try {
        m_lutPipeline = loadPipeline("atmo_transmittance.comp.spv", "Atmosphere Transmittance LUTs");
        m_multiScatterPipeline = loadPipeline("atmo_multiscatter.comp.spv", "Atmosphere Multiple Scattering + Irradiance LUTs");
        m_skyViewLutPipeline = loadPipeline("atmo_skyview.comp.spv", "Atmosphere Sky-View LUT");
        m_noisePipeline = loadPipeline("weather_noise.comp.spv", "Weather Noise");
        m_mapPipeline = loadPipeline("weather_map.comp.spv", "Weather Map");
        m_shadowPipeline = loadPipeline("cloud_shadow.comp.spv", "Cloud Shadow Map");
        m_skyPipeline = loadPipeline("sky_render.comp.spv", "Sky Render");
        m_resolvePipeline = loadPipeline("sky_resolve.comp.spv", "Sky Resolve");
        m_compositePipeline = loadPipeline("weather_composite.comp.spv", "Weather Composite");
        m_layerPipeline = loadPipeline("cloud_layer.comp.spv", "Cloud Layer Profile");
        m_skyLightingPipeline = loadPipeline("sky_lighting.comp.spv", "Sky Lighting");
        m_starPipeline = loadPipeline("star_splat.comp.spv", "Star Splat");
        m_meterPipeline = loadPipeline("scene_meter.comp.spv", "Scene Luminance Meter");
        context.immediateSubmit([&](VkCommandBuffer cmd) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_noisePipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &m_sets[0], 0, nullptr);
            WeatherPush p{0u, 0u, 0u, 0.0f};
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
            vkCmdDispatch(cmd, 128 / 4, 128 / 4, 128 / 4);
            p.mode = 1u;
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
            vkCmdDispatch(cmd, 32 / 4, 32 / 4, 32 / 4);
            p.mode = 2u;
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
            vkCmdDispatch(cmd, 64 / 4, 64 / 4, 64 / 4);
            memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, shaderReaders(*m_context), VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        });
        m_available = true;
        m_status = "ready";
        LOG_INFO("weather", "Weather renderer ready: noise generated, {:.1f} MiB of static images",
                 static_cast<double>(memoryBytes()) / (1024.0 * 1024.0));
    } catch (const std::exception& e) {
        m_available = false;
        m_status = std::string("unavailable: ") + e.what();
        LOG_WARN("weather", "Weather renderer {}", m_status);
    }
}

void WeatherRenderer::createStaticImages() {
    VulkanContext& context = *m_context;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // FP32 LUTs: twilight transmittances (~1e-6) and night radiances are below half-float precision.
    m_transmittance = createImage2D(context, 256, 64, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    "Atmosphere Transmittance LUT (spectral)");
    m_rayleighLut = createImage2D(context, 256, 64, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                  "Atmosphere Rayleigh-Weighted Transmittance LUT");
    m_multiScatter = createImage2D(context, 32, 32, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                   "Atmosphere Multiple Scattering LUT");
    m_skyIrradiance = createImage2D(context, 96, 32, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                    "Atmosphere Sky Light LUT (3 sections)");
    m_skyViewLut = createImage2D(context, kSkyViewLutWidth, kSkyViewLutHeight, VK_FORMAT_R32G32B32A32_SFLOAT, usage,
                                 VK_IMAGE_ASPECT_COLOR_BIT, 1, "Atmosphere Sky-View LUT");
    m_shapeNoise = createImage3D(128, VK_FORMAT_R8G8B8A8_UNORM, "Cloud Shape Noise");
    m_detailNoise = createImage3D(32, VK_FORMAT_R8G8B8A8_UNORM, "Cloud Detail Noise");
    m_warpNoise = createImage3D(64, VK_FORMAT_R8G8B8A8_UNORM, "Cloud Warp Noise");
    {
        ImageDesc maps;
        maps.name = "Weather Maps (one slice per cloud layer)";
        maps.width = maps.height = kWeatherMapSize;
        maps.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        maps.usage = usage;
        maps.layers = weather::kMaxCloudLayers;
        m_weatherMap = createImage(context, maps);
    }
    for (uint32_t i = 0; i < 2; ++i)
        m_cloudShadow[i] = createImage2D(context, kShadowMapSize, kShadowMapSize, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT,
                                         1, i == 0 ? "Cloud Shadow Map 0" : "Cloud Shadow Map 1");
    m_cloudProfile = createImage2D(context, kCloudProfileBins, weather::kMaxCloudLayers * kCloudProfileRows, VK_FORMAT_R32G32B32A32_SFLOAT,
                                   usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Cloud Layer Profiles");
    createBlueNoise();
    loadNightSkyAssets();
    ImageDesc cube;
    cube.name = "Weather Sky Cube";
    cube.width = cube.height = kCubeSize;
    cube.format = VK_FORMAT_R32G32B32A32_SFLOAT; // physical radiance down to night levels (fp16 bands below ~1e-6)
    cube.usage = usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    cube.mipLevels = kCubeMips;
    cube.layers = 6;
    cube.cube = true;
    m_skyCube = createImage(context, cube);
    m_skyCubeArrayView = createImageView(context, m_skyCube, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6,
                                         "Weather Sky Cube (storage view)");
    m_hydrology = createImage2D(context, 1, 1, VK_FORMAT_R32G32B32A32_UINT,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                "Hydrology Grid (placeholder)");
    // Everything starts cleared in GENERAL (never sample garbage before the first update).
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
        const VkImageSubresourceRange allMips{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        for (const Image* image : {&m_transmittance, &m_rayleighLut, &m_multiScatter, &m_skyIrradiance, &m_skyViewLut, &m_shapeNoise,
                                   &m_detailNoise, &m_warpNoise, &m_weatherMap, &m_cloudShadow[0], &m_cloudShadow[1], &m_skyCube, &m_hydrology,
                                   &m_cloudProfile}) {
            if (image == &m_skyCube || image == &m_weatherMap) {
                // All mips of all faces (imageBarrier() covers mip 0 only).
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = image->handle;
                b.subresourceRange = allMips;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = 1;
                dep.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &dep);
                vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &allMips);
                continue;
            }
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            if (image != &m_shapeNoise && image != &m_detailNoise && image != &m_warpNoise) {
                if (image == &m_hydrology) {
                    VkClearColorValue clearUint{};
                    vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, &clearUint, 1, &range);
                } else {
                    vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
                }
            }
        }
        vkCmdFillBuffer(cmd, m_skyLighting.handle, 0, VK_WHOLE_SIZE, 0u);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });
}

void WeatherRenderer::createBlueNoise() {
    VulkanContext& context = *m_context;
    const std::vector<uint16_t> ranks = voidAndCluster(kBlueNoiseSize);
    m_blueNoise = createImage2D(context, kBlueNoiseSize, kBlueNoiseSize, VK_FORMAT_R16_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, 1, "Blue Noise (void and cluster)");
    Buffer staging = createBuffer(context, ranks.size() * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu, "Blue Noise Staging");
    std::memcpy(staging.mapped, ranks.data(), ranks.size() * 2);
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        imageBarrier(cmd, m_blueNoise.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {kBlueNoiseSize, kBlueNoiseSize, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, m_blueNoise.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        imageBarrier(cmd, m_blueNoise.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    destroyBuffer(context, staging);
}

void WeatherRenderer::ensureHydrologyImage(uint32_t width, uint32_t height) {
    if (m_hydrology.extent.width == width && m_hydrology.extent.height == height) return;
    VulkanContext& context = *m_context;
    // Only at scene changes: the image and both staging buffers are replaced while nothing is in flight.
    VK_CHECK(vkDeviceWaitIdle(context.device));
    // The grid uniforms (m_hydroGrid / m_hydroGrid2: width and height in cells) describe the image
    // being destroyed. Until a copy into the new image succeeds they must not be used: the shaders
    // clamp texel fetches to those dimensions, so stale, larger ones would read past the new image
    // (an out-of-bounds texelFetch on the GPU) if the copy below is rejected.
    m_hydrologyValid = false;
    m_hydrologyVersion = 0;
    destroyImage(context, m_hydrology);
    for (Buffer& b : m_hydrologyStaging) destroyBuffer(context, b);
    m_hydrology = createImage2D(context, width, height, VK_FORMAT_R32G32B32A32_UINT,
                                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                "Hydrology Grid");
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(width) * height * 16;
    for (uint32_t i = 0; i < 2; ++i)
        m_hydrologyStaging[i] = createBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu,
                                             i == 0 ? "Hydrology Staging 0" : "Hydrology Staging 1");
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        imageBarrier(cmd, m_hydrology.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, m_hydrology.handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT);
    });
    writeDescriptors();
    LOG_INFO("weather", "Hydrology grid texture {} x {} ({:.1f} MiB)", width, height, static_cast<double>(bytes) / (1024.0 * 1024.0));
}

void WeatherRenderer::resize(VkExtent2D extent, const Image& hdr, const Image& depth) {
    if (!m_context) return;
    destroySizedImages();
    m_extent = extent;
    m_hdrImage = hdr.handle;
    m_hdrView = hdr.view;
    m_depthImage = depth.handle;
    m_depthView = depth.view;
    createSizedImages();
}

void WeatherRenderer::createSizedImages() {
    VulkanContext& context = *m_context;
    const VkExtent2D extent = m_extent;
    const uint32_t div = std::max(m_skyDivisor, 1u);
    const uint32_t hw = std::max(1u, (extent.width + div - 1) / div), hh = std::max(1u, (extent.height + div - 1) / div);
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // FP32: night sky radiance (~1e-8 units) is below half-float precision.
    m_skyRaw = createImage2D(context, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Sky View Samples");
    m_skyView[0] = createImage2D(context, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Sky View 0");
    m_skyView[1] = createImage2D(context, hw, hh, VK_FORMAT_R32G32B32A32_SFLOAT, usage, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Sky View 1");
    m_sceneDistance = createImage2D(context, std::max(extent.width, 1u), std::max(extent.height, 1u), VK_FORMAT_R32_SFLOAT, usage,
                                    VK_IMAGE_ASPECT_COLOR_BIT, 1, "Weather Scene Distance");
    m_starAccum = createImage2D(context, std::max(extent.width, 1u) * 3, std::max(extent.height, 1u), VK_FORMAT_R32_UINT,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1, "Star Accumulation");
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        const VkClearColorValue zero{};
        VkClearColorValue sky{};
        sky.float32[0] = -1.0f; // "sky" until the path tracer writes distances
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (const Image* image : {&m_skyRaw, &m_skyView[0], &m_skyView[1], &m_sceneDistance, &m_starAccum}) {
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_GENERAL, image == &m_sceneDistance ? &sky : &zero, 1, &range);
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });
    m_historyValid = false;
    writeDescriptors();
}

void WeatherRenderer::destroySizedImages() {
    if (!m_context) return;
    destroyImage(*m_context, m_skyRaw);
    destroyImage(*m_context, m_skyView[0]);
    destroyImage(*m_context, m_skyView[1]);
    destroyImage(*m_context, m_sceneDistance);
    destroyImage(*m_context, m_starAccum);
}

void WeatherRenderer::writeDescriptors() {
    VkDevice device = m_context->device;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        struct Entry {
            uint32_t binding;
            VkImageView view;
            VkSampler sampler;
            VkImageLayout layout;
        };
        const Entry entries[] = {
            {kTransmittance, m_transmittance.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kShape, m_shapeNoise.view, m_linearRepeat, VK_IMAGE_LAYOUT_GENERAL},
            {kDetail, m_detailNoise.view, m_linearRepeat, VK_IMAGE_LAYOUT_GENERAL},
            {kWeatherMapSampled, m_weatherMap.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kRayleighSampled, m_rayleighLut.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kRayleighStorage, m_rayleighLut.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kMultiScatterSampled, m_multiScatter.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kMultiScatterStorage, m_multiScatter.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyIrradianceSampled, m_skyIrradiance.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyIrradianceStorage, m_skyIrradiance.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyViewLutSampled, m_skyViewLut.view, m_linearMipRepeatU, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyViewLutStorage, m_skyViewLut.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kWarpSampled, m_warpNoise.view, m_linearRepeat, VK_IMAGE_LAYOUT_GENERAL},
            {kWarpStorage, m_warpNoise.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kBlueNoiseSampled, m_blueNoise.view, m_nearestClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kCloudShadowSampled, m_cloudShadow[slot].view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kCloudShadowHistory, m_cloudShadow[slot ^ 1u].view, m_nearestClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyCubeSampled, m_skyCube.view, m_linearMipClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kCloudProfileSampled, m_cloudProfile.view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kMilkyWaySampled, m_milkyWay.view, m_linearMipRepeatU, VK_IMAGE_LAYOUT_GENERAL},
            {kMoonAlbedoSampled, m_moonAlbedo.view, m_linearMipRepeatU, VK_IMAGE_LAYOUT_GENERAL},
            {kMoonNormalSampled, m_moonNormal.view, m_linearMipRepeatU, VK_IMAGE_LAYOUT_GENERAL},
            {kStarAccumStorage, m_starAccum.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kCloudProfileStorage, m_cloudProfile.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kHydrologySampled, m_hydrology.view, m_nearestClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyViewSampled, m_skyView[slot].view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kTransmittanceStorage, m_transmittance.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kShapeStorage, m_shapeNoise.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kDetailStorage, m_detailNoise.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kWeatherMapStorage, m_weatherMap.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kCloudShadowStorage, m_cloudShadow[slot].view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyCubeStorage, m_skyCubeArrayView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyRawStorage, m_skyRaw.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyRawSampled, m_skyRaw.view, m_nearestClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyViewStorage, m_skyView[slot].view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kSkyHistorySampled, m_skyView[slot ^ 1u].view, m_linearClamp, VK_IMAGE_LAYOUT_GENERAL},
            {kHdrStorage, m_hdrView, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kDistanceStorage, m_sceneDistance.view, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL},
            {kDepthSampled, m_depthView, m_nearestClamp, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL},
        };
        std::vector<VkDescriptorImageInfo> infos;
        infos.reserve(std::size(entries));
        std::vector<VkWriteDescriptorSet> writes;
        for (const Entry& e : entries) {
            if (!e.view) continue; // partially bound
            infos.push_back({e.sampler, e.view, e.layout});
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = m_sets[slot];
            w.dstBinding = e.binding;
            w.descriptorCount = 1;
            w.descriptorType = isStorage(e.binding) ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &infos.back();
            writes.push_back(w);
        }
        VkDescriptorBufferInfo buffer{m_uniforms[slot].handle, 0, sizeof(WeatherUniforms)};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = m_sets[slot];
        w.dstBinding = kUniforms;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &buffer;
        writes.push_back(w);
        VkDescriptorBufferInfo lighting{m_skyLighting.handle, 0, sizeof(SkyLightingData)};
        VkWriteDescriptorSet wl{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        wl.dstSet = m_sets[slot];
        wl.dstBinding = kSkyLightingBuffer;
        wl.descriptorCount = 1;
        wl.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wl.pBufferInfo = &lighting;
        writes.push_back(wl);
        VkDescriptorBufferInfo starInfo{m_stars.handle, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        ws.dstSet = m_sets[slot];
        ws.dstBinding = kStarBuffer;
        ws.descriptorCount = 1;
        ws.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        ws.pBufferInfo = &starInfo;
        if (m_stars.handle) writes.push_back(ws);
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void WeatherRenderer::shutdown() {
    if (!m_context) return;
    VulkanContext& context = *m_context;
    VkDevice device = context.device;
    for (VkPipeline* p : {&m_lutPipeline, &m_multiScatterPipeline, &m_skyViewLutPipeline, &m_noisePipeline, &m_mapPipeline, &m_shadowPipeline, &m_skyPipeline, &m_resolvePipeline,
                          &m_compositePipeline, &m_layerPipeline, &m_skyLightingPipeline, &m_starPipeline, &m_meterPipeline}) {
        if (*p) vkDestroyPipeline(device, *p, nullptr);
        *p = VK_NULL_HANDLE;
    }
    destroySizedImages();
    if (m_skyCubeArrayView) vkDestroyImageView(device, m_skyCubeArrayView, nullptr);
    m_skyCubeArrayView = VK_NULL_HANDLE;
    for (Image* image : {&m_transmittance, &m_rayleighLut, &m_multiScatter, &m_skyIrradiance, &m_skyViewLut, &m_shapeNoise, &m_detailNoise,
                         &m_warpNoise, &m_blueNoise, &m_weatherMap, &m_cloudShadow[0], &m_cloudShadow[1], &m_skyCube, &m_hydrology,
                         &m_cloudProfile, &m_milkyWay, &m_moonAlbedo, &m_moonNormal})
        destroyImage(context, *image);
    destroyBuffer(context, m_stars);
    for (Buffer& b : m_hydrologyStaging) destroyBuffer(context, b);
    for (Buffer& b : m_uniforms) destroyBuffer(context, b);
    for (Buffer& b : m_skyLightingReadback) destroyBuffer(context, b);
    destroyBuffer(context, m_skyLighting);
    for (VkSampler* s : {&m_linearClamp, &m_linearRepeat, &m_nearestClamp, &m_linearMipClamp, &m_linearMipRepeatU}) {
        if (*s) vkDestroySampler(device, *s, nullptr);
        *s = VK_NULL_HANDLE;
    }
    if (m_pipelineLayout) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_setLayout) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    m_pipelineLayout = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_setLayout = VK_NULL_HANDLE;
    m_available = false;
    m_context = nullptr;
}

uint64_t WeatherRenderer::memoryBytes() const {
    uint64_t bytes = 0;
    for (const Image* image : {&m_transmittance, &m_rayleighLut, &m_multiScatter, &m_skyIrradiance, &m_skyViewLut, &m_shapeNoise,
                               &m_detailNoise, &m_warpNoise, &m_blueNoise, &m_weatherMap, &m_cloudShadow[0], &m_cloudShadow[1], &m_skyCube,
                               &m_hydrology, &m_skyRaw, &m_skyView[0], &m_skyView[1], &m_sceneDistance, &m_cloudProfile, &m_milkyWay,
                               &m_moonAlbedo, &m_moonNormal, &m_starAccum})
        bytes += image->sizeBytes;
    bytes += m_stars.size;
    for (const Buffer& b : m_hydrologyStaging) bytes += b.size;
    for (const Buffer& b : m_skyLightingReadback) bytes += b.size;
    bytes += m_skyLighting.size;
    return bytes;
}

void WeatherRenderer::fillUniforms(uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view) {
    using C = weather::AtmosphereConstants;
    const weather::WeatherFrame& f = *settings.weatherFrame;
    const weather::WeatherParams& p = f.params;
    const WeatherRenderOptions& o = settings.weather;
    const float ws = std::max(settings.worldScale, 1e-4f);
    // A diagnostic view writes other quantities into the sky view: its history must not carry over.
    if (o.debugView != m_lastDebugView) {
        m_lastDebugView = o.debugView;
        m_historyValid = false;
    }
    WeatherUniforms u{};
    u.viewProj = view.viewProj;
    u.invViewProj = glm::inverse(view.viewProj);
    u.prevViewProj = m_historyValid ? m_prevViewProj : view.viewProj;
    u.cameraPosition = glm::vec4(view.cameraPosition, ws);
    u.sunDirection = glm::vec4(f.sunDirection, view.sunAngularRadius);
    const float altitude = std::max((view.cameraPosition.y - settings.sceneGroundLevel) / ws, 1.0f) + 1.7f;
    u.solarIrradiance = glm::vec4(C::solarTint() * (C::kSolarIrradiance * p.sunIntensity), altitude);
    const float turbidity = std::max(p.turbidity, 0.5f);
    // Effective band coefficients of the spectral model (weather/spectral.h); the LUTs integrate the spectra.
    const weather::spectral::EffectiveCoefficients air = weather::spectral::effectiveCoefficients(turbidity);
    u.rayleighScattering = glm::vec4(air.rayleigh, 0.0f);
    u.mieScattering = glm::vec4(air.mieScattering, weather::spectral::kAngstromExponent);
    u.mieAbsorption = glm::vec4(air.mieAbsorption, 0.8f);
    u.ozoneAbsorption = glm::vec4(air.ozone, 0.15f);
    u.atmosphereParams = glm::vec4(turbidity, weather::spectral::kOzoneDobson, std::max(p.deckEdge, 0.0f) * 1000.0f, 0.0f);
    // Cloud layers (sorted; WeatherSystem). Each layer's weather map is centred on the camera in that
    // layer's own cloud space, snapped to map texels (no swimming).
    const glm::vec2 camWorld = glm::vec2(view.cameraPosition.x, view.cameraPosition.z) / ws;
    const float texel = kWeatherMapExtent / static_cast<float>(kWeatherMapSize);
    float lowest = 0.0f, highest = 0.0f, maxCover = 0.0f;
    const int layerCount = std::min(f.cloudLayerCount, weather::kMaxCloudLayers);
    for (int i = 0; i < layerCount; ++i) {
        const weather::CloudLayerDesc& l = f.cloudLayers[i];
        CloudLayerUniform& c = u.cloudLayers[i];
        c.altitude = glm::vec4(l.base, l.top, l.coverage, l.extinction);
        c.shape = glm::vec4(l.type, l.convection, l.erosion, l.anvil);
        c.motion = glm::vec4(l.offset, l.evolution, l.scale);
        c.form = glm::vec4(l.bandAxis, l.stretch, l.undulation);
        // The slice keeps the centre it was generated with until it is regenerated (round robin in
        // recordPrepare); a slice whose parameters changed, or whose window drifted by more than 1/8, now.
        const glm::vec2 centre = glm::floor((camWorld - l.offset) / texel) * texel;
        const float key = l.base + 7.0f * l.top + 1e3f * l.coverage + 1e4f * l.type + 3e4f * l.stretch + 1e5f * l.scale + (l.ice ? 5e5f : 0.0f);
        if (!m_layerMapValid[i] || m_layerMapKey[i] != key || glm::length(centre - m_layerMapCentre[i]) > kWeatherMapExtent / 8.0f) {
            m_layerMapValid[i] = false;
            m_layerMapCentre[i] = centre;
            m_layerMapKey[i] = key;
        } else if (m_mapRoundRobin % static_cast<uint32_t>(std::max(layerCount, 1)) == static_cast<uint32_t>(i)) {
            m_layerMapCentre[i] = centre; // this frame's round-robin slice is regenerated around the camera
        }
        c.mapInfo = glm::vec4(m_layerMapCentre[i], l.ice ? 1.0f : 0.0f, l.shear);
        c.shearDir = glm::vec4(l.shearDirection, l.dropletDiameter, l.detailScale);
        lowest = i == 0 ? l.base : std::min(lowest, l.base);
        highest = std::max(highest, l.top);
        maxCover = std::max(maxCover, l.coverage);
    }
    u.cloudLayer = glm::vec4(layerCount > 0 ? lowest : weather::cloudLayer(p).x, layerCount > 0 ? highest : weather::cloudLayer(p).y, maxCover,
                             static_cast<float>(layerCount));
    u.cloudQuality = glm::vec4(static_cast<float>(std::clamp(o.viewSteps, 16u, 256u)), static_cast<float>(std::clamp(o.lightSteps, 2u, 8u)),
                               static_cast<float>(std::clamp(o.cubeSteps, 8u, 128u)), static_cast<float>(m_frame));
    u.cloudMisc = glm::vec4(0.0f, weather::kCloudExtinction, kMaxCloudMarch, std::max(view.airHandoverMetres, 0.0f));
    // Blue-noise offsets of this frame: R2 sequence (Roberts 2018) and a golden-ratio value rotation.
    u.noiseInfo = glm::vec4(std::floor(std::fmod(0.7548776662f * static_cast<float>(m_frame), 1.0f) * 64.0f),
                            std::floor(std::fmod(0.5698402910f * static_cast<float>(m_frame), 1.0f) * 64.0f),
                            std::fmod(0.61803399f * static_cast<float>(m_frame), 1.0f), static_cast<float>(o.skyQuality));
    u.wind = glm::vec4(f.windVector, f.gust, static_cast<float>(std::fmod(f.time, 86400.0)));
    u.precipitation = glm::vec4(f.rainIntensity, f.snowIntensity, p.wetnessOverride, std::max(p.puddleAmount, 0.0f));
    // fog.w: 2^-EV, so the diagnostic views' colours reach the tone mapper unscaled (Renderer::exposureEv).
    // fog.w: scale of the diagnostic views' colours so they reach the display unscaled: pre-exposure / 2^EV.
    const float preExposure = preExposureScale(settings.exposureEv + f.exposureEv, !view.rasterDepth);
    u.fog = glm::vec4(std::max(p.fogDensity, 0.0f) * 0.001f, std::max(p.fogHeight, 1.0f), settings.sceneGroundLevel,
                      preExposure * std::exp2(-(settings.exposureEv + f.exposureEv)));
    u.lightning = glm::vec4(f.lightningPosition, f.lightningFlash);
    u.hydroGrid = m_hydroGrid;
    u.hydroGrid2 = glm::vec4(m_hydroGrid2.x, std::max(o.streakVisibility, 0.0f), std::max(o.exposureTime, 1e-3f), 0.0f);
    // Cloud shadow map centre: the camera in the world ground frame, snapped to shadow map texels.
    const float shadowTexel = kShadowMapExtent / static_cast<float>(kShadowMapSize);
    const glm::vec2 snapped = glm::floor(camWorld / shadowTexel) * shadowTexel;
    m_mapCentre = snapped;
    u.shadowMap = glm::vec4(snapped, kShadowMapExtent, std::max(p.clearRadius, 0.0f) * 1000.0f);
    const uint32_t hw = m_skyRaw.extent.width, hh = m_skyRaw.extent.height;
    u.resolution = glm::vec4(static_cast<float>(view.extent.width), static_cast<float>(view.extent.height), static_cast<float>(hw),
                             static_cast<float>(hh));
    // w: the CPU's estimate of the share of the sun blocked by clouds - used by the shaders only until
    // the cloud layer profile holds measured statistics (WEATHER_FLAG_CLOUD_STATS).
    u.groundIrradiance = glm::vec4(f.sunIrradiance, f.overcast);
    // Sky light fallback (average sky radiance from the CPU estimate) until the GPU has measured the
    // sky cube (WEATHER_FLAG_SKY_LIGHT); afterwards the shaders read SkyLighting.
    u.skyAmbient = glm::vec4(f.diffuseIrradiance / glm::pi<float>(), 0.0f);
    u.skyZenith = glm::vec4(f.skyZenith, 0.0f);
    // Falling rain and snow: extinction coefficients (one model with the CPU, weather::rainExtinction).
    const float precipExtinction = f.rainExtinction + f.snowExtinction;
    const float precipG = precipExtinction > 0.0f
                              ? (f.rainExtinction * weather::kRainAsymmetry + f.snowExtinction * weather::kSnowAsymmetry) / precipExtinction
                              : weather::kRainAsymmetry;
    u.precipitation2 = glm::vec4(f.rainExtinction, f.snowExtinction, precipG, 0.0f);
    u.skyAboveClouds = glm::vec4(f.skyAboveClouds, 0.0f);
    u.sunAboveClouds = glm::vec4(f.sunAboveClouds, 0.0f);
    // Moon and night sky (astronomy.h / WeatherFrame).
    u.moonDirection = glm::vec4(f.moonDirection, o.moon ? f.moonAngularRadius : 0.0f); // radius 0 hides the disc only
    u.moonIrradiance = glm::vec4(f.moonIrradiance, f.moonDiscNormalisation);
    u.moonAxisX = glm::vec4(f.moonAxisX, f.earthshineRadiance);
    u.moonAxisY = glm::vec4(f.moonAxisY, f.moonMarchWeight);
    u.moonAxisZ = glm::vec4(f.moonAxisZ, f.sunMarchWeight);
    u.sunFromMoon = glm::vec4(f.sunFromMoon, static_cast<float>(f.keyLight));
    u.moonAboveClouds = glm::vec4(f.moonAboveClouds, 0.0f);
    u.moonSkyAboveClouds = glm::vec4(f.moonSkyAboveClouds, 0.0f);
    // Rows of world -> J2000 = columns of J2000 -> world.
    // w: scale from the Milky Way map's stored values to radiance (from the file header, tools/sky_assets).
    u.celestial0 = glm::vec4(f.j2000ToWorld[0], m_milkyWayLoaded && o.milkyWay ? m_milkyWayScale : 0.0f);
    u.celestial1 = glm::vec4(f.j2000ToWorld[1], kStarFixedPointScale);
    u.celestial2 = glm::vec4(f.j2000ToWorld[2], f.airglowZenithRadiance);
    u.nightSky = glm::vec4(f.artificialSourceRadiance, 2000.0f, o.stars ? static_cast<float>(m_starCount) : 0.0f, preExposure);
    // w: the skyglow terms matter this frame - the city's up-light (pi L at the ground) above 1e-4 of the sunlight at
    // cloud altitude, or the skyglow diagnostic view. By day it is ~1e-5 of the sunlight even at Bortle 9; the
    // shaders skip the per-sample terms then (R3 in RENDERING_REGRESSION_RECOVERY.md).
    {
        const float sun3 = 0.2126f * f.sunAtClouds.x + 0.7152f * f.sunAtClouds.y + 0.0722f * f.sunAtClouds.z;
        const bool skyglowOn = 3.14159265f * f.artificialSourceRadiance > 1e-4f * sun3 || o.debugView == WeatherDebugView::Skyglow;
        u.skyglowColour = glm::vec4(f.skyglowColour, skyglowOn ? 1.0f : 0.0f);
    }
    u.flags = glm::uvec4(kFlagEnabled | kFlagShadowMap | (m_hydrologyValid ? kFlagHydrology : 0u) |
                             (view.rasterDepth ? kFlagRasterDepth : 0u) |
                             (o.precipitation && (f.rainIntensity > 0.0f || f.snowIntensity > 0.0f) ? kFlagPrecipitation : 0u) |
                             (o.surfaces ? kFlagSurfaces : 0u) | (m_historyValid ? kFlagHistory : 0u) |
                             (o.quarterRate ? kFlagQuarter : 0u) | (m_profileFrames > 0 ? kFlagCloudStats : 0u) |
                             (m_skyLightingFrames > 0 ? kFlagSkyLight : 0u) | kFlagSkyViewLut |
                             (o.skyQuality == SkyQuality::Reference ? kFlagReference : 0u),
                         m_cubeFace, kCubeSize, static_cast<uint32_t>(o.debugView));
    std::memcpy(m_uniforms[slot].mapped, &u, sizeof(u));
}

namespace {

// "WSKY" mip chains written by tools/sky_assets (RGBA16F, format version 2: the header carries the scale from
// stored to physical values). Any other version is rejected with a reason, never reinterpreted: version 1 had no
// scale field, and a v1 build reading a regenerated file misread the Milky Way by 10^6.
constexpr uint32_t kSkyImageVersion = 2u;
struct SkyImageFile {
    uint32_t width = 0, height = 0, mips = 0;
    float valueScale = 1.0f;
    std::vector<uint16_t> data;
};

bool readSkyImage(const std::filesystem::path& path, SkyImageFile& out, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { error = "cannot open"; return false; }
    uint32_t header[7] = {};
    in.read(reinterpret_cast<char*>(header), 6 * sizeof(uint32_t));
    if (!in || header[0] != 0x594b5357u) { error = "not a WSKY file"; return false; }
    if (header[1] != kSkyImageVersion) {
        error = std::format("format version {} (this build reads version {}; regenerate with tools/sky_assets)", header[1], kSkyImageVersion);
        return false;
    }
    in.read(reinterpret_cast<char*>(&header[6]), sizeof(uint32_t));
    if (!in || header[5] != 1u) { error = "unsupported texel format"; return false; }
    std::memcpy(&out.valueScale, &header[6], sizeof(float));
    if (!(out.valueScale > 0.0f) || !std::isfinite(out.valueScale)) { error = "invalid value scale"; return false; }
    out.width = header[2];
    out.height = header[3];
    out.mips = header[4];
    size_t values = 0;
    for (uint32_t m = 0, w = out.width, h = out.height; m < out.mips; ++m, w = std::max(1u, w / 2), h = std::max(1u, h / 2))
        values += static_cast<size_t>(w) * h * 4;
    out.data.resize(values);
    in.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(values * 2));
    if (!in) { error = "truncated"; return false; }
    return true;
}

} // namespace

std::filesystem::path WeatherRenderer::skyAssetDirectory() const {
    for (const std::filesystem::path& candidate :
         {m_shaderDirectory.parent_path() / "assets" / "sky" / "generated", std::filesystem::path(SPZ_SOURCE_DIR) / "assets" / "sky" / "generated"}) {
        std::error_code ec;
        if (std::filesystem::exists(candidate / "stars.bin", ec)) return candidate;
    }
    return {};
}

Image WeatherRenderer::uploadSkyImage(const std::filesystem::path& path, const glm::vec4& fallback, const char* name, bool& loaded,
                                      float* valueScale) {
    VulkanContext& context = *m_context;
    SkyImageFile file;
    std::string error;
    loaded = !path.empty() && readSkyImage(path, file, error);
    if (!loaded && !path.empty()) LOG_WARN("weather", "Sky asset {} not used: {}", path.string(), error);
    if (valueScale) *valueScale = loaded ? file.valueScale : 0.0f;
    if (!loaded) {
        file.width = file.height = file.mips = 1;
        file.data.resize(4);
        for (int c = 0; c < 4; ++c) file.data[c] = glm::packHalf1x16(fallback[c]);
    }
    ImageDesc desc;
    desc.name = name;
    desc.width = file.width;
    desc.height = file.height;
    desc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    desc.mipLevels = file.mips;
    Image image = createImage(context, desc);
    Buffer staging = createBuffer(context, file.data.size() * 2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu, "Sky Asset Staging");
    std::memcpy(staging.mapped, file.data.data(), file.data.size() * 2);
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image.handle;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, file.mips, 0, 1};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
        std::vector<VkBufferImageCopy> regions;
        VkDeviceSize offset = 0;
        for (uint32_t m = 0, w = file.width, h = file.height; m < file.mips; ++m, w = std::max(1u, w / 2), h = std::max(1u, h / 2)) {
            VkBufferImageCopy r{};
            r.bufferOffset = offset;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            r.imageExtent = {w, h, 1};
            regions.push_back(r);
            offset += static_cast<VkDeviceSize>(w) * h * 8;
        }
        vkCmdCopyBufferToImage(cmd, staging.handle, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(regions.size()), regions.data());
        b.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier2(cmd, &dep);
    });
    destroyBuffer(context, staging);
    return image;
}

void WeatherRenderer::loadNightSkyAssets() {
    VulkanContext& context = *m_context;
    const std::filesystem::path dir = skyAssetDirectory();
    bool albedoLoaded = false, normalLoaded = false;
    m_milkyWay = uploadSkyImage(dir.empty() ? dir : dir / "milkyway.bin", glm::vec4(0.0f, 0.0f, 0.0f, 1.0f), "Milky Way", m_milkyWayLoaded,
                                &m_milkyWayScale);
    m_moonAlbedo = uploadSkyImage(dir.empty() ? dir : dir / "moon_albedo.bin", glm::vec4(1.0f), "Moon Albedo", albedoLoaded);
    m_moonNormal = uploadSkyImage(dir.empty() ? dir : dir / "moon_normal.bin", glm::vec4(0.0f, 0.0f, 1.0f, 1.0f), "Moon Normals", normalLoaded);
    // Stars: J2000 direction, illuminance outside the atmosphere (V magnitude), colour (B-V).
    std::vector<GpuStar> stars;
    if (!dir.empty()) {
        std::ifstream in(dir / "stars.bin", std::ios::binary);
        uint32_t header[3] = {};
        in.read(reinterpret_cast<char*>(header), sizeof(header));
        if (in && header[0] == 0x52545357u && header[1] == 1u) {
            for (uint32_t i = 0; i < header[2]; ++i) {
                float rec[4];
                uint32_t hr;
                in.read(reinterpret_cast<char*>(rec), sizeof(rec));
                in.read(reinterpret_cast<char*>(&hr), 4);
                if (!in) break;
                const double ra = rec[0], dec = rec[1];
                GpuStar s;
                s.directionFlux = glm::vec4(static_cast<float>(std::cos(dec) * std::cos(ra)), static_cast<float>(std::cos(dec) * std::sin(ra)),
                                            static_cast<float>(std::sin(dec)), static_cast<float>(astro::magnitudeToLux(rec[2]) / astro::kLuxPerUnit));
                s.colour = glm::vec4(glm::vec3(astro::colourFromBV(rec[3])), 0.0f);
                stars.push_back(s);
            }
        }
    }
    if (stars.empty()) stars.push_back(GpuStar{glm::vec4(0.0f), glm::vec4(0.0f)}); // a valid (unused) buffer
    m_starCount = stars.size() == 1 && stars[0].directionFlux.w == 0.0f ? 0u : static_cast<uint32_t>(stars.size());
    const VkDeviceSize bytes = stars.size() * sizeof(GpuStar);
    m_stars = createBuffer(context, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuOnly, "Catalogue Stars");
    Buffer staging = createBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu, "Star Staging");
    std::memcpy(staging.mapped, stars.data(), bytes);
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        const VkBufferCopy copy{0, 0, bytes};
        vkCmdCopyBuffer(cmd, staging.handle, m_stars.handle, 1, &copy);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    });
    destroyBuffer(context, staging);
    if (dir.empty() || !m_milkyWayLoaded || !albedoLoaded || !normalLoaded || m_starCount == 0)
        LOG_WARN("weather", "Night sky assets incomplete (run tools/sky_assets on assets/sky): Milky Way {}, Moon albedo {}, Moon normals {}, {} stars",
                 m_milkyWayLoaded, albedoLoaded, normalLoaded, m_starCount);
    else
        LOG_INFO("weather", "Night sky: {} catalogue stars, Milky Way map (value scale {:g}), Moon albedo and normals from {}", m_starCount,
                 m_milkyWayScale, dir.string());
}

void WeatherRenderer::dispatch(VkCommandBuffer cmd, uint32_t slot, VkPipeline pipeline, uint32_t mode, uint32_t face, uint32_t x,
                               uint32_t y, uint32_t z, float blend) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &m_sets[slot & 1u], 0, nullptr);
    const WeatherPush push{mode, face, m_frame, blend};
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, x, y, z);
}

bool WeatherRenderer::recordPrepare(VkCommandBuffer cmd, uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view,
                                    prof::GpuProfiler& profiler) {
    if (!m_available || !settings.weather.enabled || !settings.weatherFrame || !m_skyRaw.handle) return false;
    const weather::WeatherFrame& f = *settings.weatherFrame;
    // A quality preset with another sky view resolution: recreate the sized images (user action; the
    // device is idle before anything this frame is recorded with them).
    if (std::max(settings.weather.skyResolutionDivisor, 1u) != m_skyDivisor) {
        VK_CHECK(vkDeviceWaitIdle(m_context->device));
        m_skyDivisor = std::max(settings.weather.skyResolutionDivisor, 1u);
        destroySizedImages();
        createSizedImages();
        LOG_INFO("weather", "Sky quality '{}': sky view {} x {}", skyQualityName(settings.weather.skyQuality), m_skyRaw.extent.width,
                 m_skyRaw.extent.height);
    }
    ++m_frame;
    readLightingFeedback(slot);

    // --- hydrology grid -----------------------------------------------------------------------
    bool uploadHydrology = false;
    if (settings.hydrology) {
        const weather::HydrologyWorker::GridInfo info = settings.hydrology->gridInfo();
        if (info.width == 0) {
            m_hydrologyValid = false;
        } else if (info.version != m_hydrologyVersion && (m_frame % 3u == 0u || !m_hydrologyValid)) {
            // Two texel rows per cell row: the top layer, then the sheltered ground (Hydrology::packTexels).
            ensureHydrologyImage(info.width, info.height * weather::Hydrology::kTexelsPerCell);
            weather::HydrologyWorker::GridInfo copied;
            Buffer& staging = m_hydrologyStaging[slot & 1u];
            if (settings.hydrology->copyTexels(staging.mapped, static_cast<size_t>(staging.size), copied) &&
                copied.width == m_hydrology.extent.width && copied.height * weather::Hydrology::kTexelsPerCell == m_hydrology.extent.height) {
                m_hydrologyVersion = copied.version;
                m_hydroGrid = glm::vec4(copied.origin, copied.cellScene, static_cast<float>(copied.width));
                m_hydroGrid2 = glm::vec4(static_cast<float>(copied.height), 0.0f, 0.0f, 0.0f);
                m_hydrologyValid = true;
                uploadHydrology = true;
            }
        }
    } else {
        m_hydrologyValid = false;
    }

    fillUniforms(slot, settings, view);

    prof::GpuZone zone(profiler, cmd, "Weather Prepare", kLabelWeather);
    // Previous frames' readers / writers of everything rewritten below (all GENERAL).
    // (Sampled reads: the cloud shadow history is the other slot's map, written last frame.)
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                  kCompute | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_BLIT_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                      VK_ACCESS_2_TRANSFER_WRITE_BIT);

    if (uploadHydrology) {
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {m_hydrology.extent.width, m_hydrology.extent.height, 1};
        vkCmdCopyBufferToImage(cmd, m_hydrologyStaging[slot & 1u].handle, m_hydrology.handle, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, shaderReaders(*m_context), VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }

    // --- transmittance LUT (only when the air changes: aerosols, mist, precipitation) -------------
    const glm::vec4 lutKey(f.params.turbidity, f.params.fogDensity + 1000.0f * f.params.fogHeight,
                           f.rainExtinction + f.snowExtinction, weather::cloudLayer(f.params).x);
    if (!m_lutValid || lutKey != m_lutKey) {
        prof::GpuZone z(profiler, cmd, "Atmosphere LUTs", kLabelWeather);
        dispatch(cmd, slot, m_lutPipeline, 0, 0, groups(256, 8), groups(64, 8), 1, 0.0f);
        computeToCompute(cmd);
        dispatch(cmd, slot, m_multiScatterPipeline, 0, 0, groups(32, 8), groups(32, 8), 1, 0.0f); // Psi_ms
        computeToCompute(cmd);
        dispatch(cmd, slot, m_multiScatterPipeline, 1, 0, groups(96, 8), groups(32, 8), 1, 0.0f); // sky light (3 sections)
        computeToCompute(cmd);
        m_lutKey = lutKey;
        m_lutValid = true;
    }
    {
        // Slices whose parameters / window changed now, plus one slice per frame in turn (evolution, drift).
        prof::GpuZone z(profiler, cmd, "Weather Maps", kLabelWeather);
        const int count = std::min(f.cloudLayerCount, weather::kMaxCloudLayers);
        const uint32_t turn = count > 0 ? m_mapRoundRobin % static_cast<uint32_t>(count) : 0u;
        for (int i = 0; i < count; ++i)
            if (!m_layerMapValid[i] || static_cast<uint32_t>(i) == turn) {
                dispatch(cmd, slot, m_mapPipeline, 1, static_cast<uint32_t>(i), groups(kWeatherMapSize, 8), groups(kWeatherMapSize, 8), 1, 0.0f);
                m_layerMapValid[i] = true;
            }
        ++m_mapRoundRobin;
    }
    computeToCompute(cmd);
    {
        // Statistics of the cloud field per altitude, then the statistical beam transmittance from
        // each altitude out of the layer (the far field of every sun path: cloud lighting, the
        // shadow map's long paths, the regional sun visibility). Blended over frames; restarted
        // with the history.
        prof::GpuZone z(profiler, cmd, "Cloud Layer Profile", kLabelWeather);
        // The statistics (~196k density samples) are refreshed every second frame with twice the
        // blend weight (the field changes over seconds); the far field follows the sun every frame.
        const bool restart = m_profileFrames == 0 || m_profileReset;
        if (restart || (m_frame & 1u) == 0u) {
            const float blend = restart ? 1.0f : f.transitioning ? 0.45f : 0.2f;
            m_profileReset = false;
            dispatch(cmd, slot, m_layerPipeline, 0, 0, kCloudProfileBins, static_cast<uint32_t>(std::max(f.cloudLayerCount, 1)), 1, blend);
            computeToCompute(cmd);
        }
        dispatch(cmd, slot, m_layerPipeline, 1, 0, static_cast<uint32_t>(std::max(f.cloudLayerCount, 1)), 1, 1, 1.0f); // far fields + summary
        computeToCompute(cmd);
        dispatch(cmd, slot, m_layerPipeline, 2, 0, 1, 1, 1, 1.0f); // illumination cascade
        ++m_profileFrames;
    }
    computeToCompute(cmd);
    {
        prof::GpuZone z(profiler, cmd, "Cloud Shadow Map", kLabelWeather);
        // Temporal accumulation in cloud space: the history is the other slot's map, written by the
        // previous frame; the map centre moves in whole texels, passed as a texel shift.
        float blend = 1.0f;
        uint32_t packedShift = 0;
        if (m_shadowHistoryValid && m_shadowWrittenSlot == static_cast<int>(slot ^ 1u)) {
            const float texel = kShadowMapExtent / static_cast<float>(kShadowMapSize);
            const glm::ivec2 shift = glm::ivec2(glm::round((m_mapCentre - m_shadowCentre) / texel));
            if (std::abs(shift.x) < static_cast<int>(kShadowMapSize) && std::abs(shift.y) < static_cast<int>(kShadowMapSize)) {
                blend = f.transitioning ? 0.5f : 0.2f;
                packedShift = (static_cast<uint32_t>(shift.x) & 0xFFFFu) | (static_cast<uint32_t>(shift.y) << 16u);
            }
        }
        dispatch(cmd, slot, m_shadowPipeline, 0, packedShift, groups(kShadowMapSize, 8), groups(kShadowMapSize, 8), 1, blend);
        m_shadowCentre = m_mapCentre;
        m_shadowWrittenSlot = static_cast<int>(slot);
        m_shadowHistoryValid = true;
    }
    computeToCompute(cmd);
    {
        // Clear air behind the top cloud layer per view direction (every frame: sun, camera, cloud shadows).
        prof::GpuZone z(profiler, cmd, "Sky-View LUT", kLabelWeather);
        dispatch(cmd, slot, m_skyViewLutPipeline, 0, 0, groups(kSkyViewLutWidth, 8), groups(kSkyViewLutHeight, 8), 1, 0.0f);
    }
    computeToCompute(cmd);
    {
        // One face per frame; the first six frames after a reset overwrite, then blend.
        prof::GpuZone z(profiler, cmd, "Sky Cube Face", kLabelWeather);
        const float blend = m_cubeFramesSinceReset < 6 ? 1.0f : f.transitioning ? 0.6f : 0.35f;
        dispatch(cmd, slot, m_skyPipeline, 1, m_cubeFace, groups(kCubeSize, 8), groups(kCubeSize, 8), 1, blend);
        m_cubeFace = (m_cubeFace + 1u) % 6u;
        ++m_cubeFramesSinceReset;
    }
    {
        // Mip chain of the cube (all faces; ~0.03 ms): rough reflections of the rasterizer's weather
        // shading and the sky light projection sample it. A box-filtered chain, not a GGX prefilter
        // (documented approximation).
        prof::GpuZone z(profiler, cmd, "Sky Cube Mips", kLabelWeather);
        memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        for (uint32_t level = 1; level < kCubeMips; ++level) {
            const int32_t src = static_cast<int32_t>(std::max(kCubeSize >> (level - 1), 1u));
            const int32_t dst = static_cast<int32_t>(std::max(kCubeSize >> level, 1u));
            VkImageBlit2 region{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 6};
            region.srcOffsets[1] = {src, src, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 6};
            region.dstOffsets[1] = {dst, dst, 1};
            VkBlitImageInfo2 blit{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
            blit.srcImage = m_skyCube.handle;
            blit.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            blit.dstImage = m_skyCube.handle;
            blit.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
            blit.regionCount = 1;
            blit.pRegions = &region;
            blit.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(cmd, &blit);
            memoryBarrier(cmd, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT,
                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
    if (m_cubeFramesSinceReset >= 6 || m_skyLightingFrames > 0) {
        // Sky light measured from the cube (once all six faces hold this weather; until then the
        // previous measurement, or the CPU estimate before the first one).
        prof::GpuZone z(profiler, cmd, "Sky Lighting", kLabelWeather);
        dispatch(cmd, slot, m_skyLightingPipeline, 0, 0, 1, 1, 1, 0.0f);
        ++m_skyLightingFrames;
        // Readback for the CPU (exposure, drying, UI): read when this slot comes round again.
        memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        const VkBufferCopy copy{0, 0, sizeof(SkyLightingData)};
        vkCmdCopyBuffer(cmd, m_skyLighting.handle, m_skyLightingReadback[slot & 1u].handle, 1, &copy);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        m_readbackPending[slot & 1u] = true;
    }
    // The path tracer (ray tracing stages), the rasterizer's weather shading and the composite read all of it.
    memoryBarrier(cmd, kCompute | VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  shaderReaders(*m_context), VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    return true;
}

void WeatherRenderer::readLightingFeedback(uint32_t slot) {
    // The slot's fence has been waited for (Renderer::render): the copy recorded the last time this
    // slot was used is complete.
    Buffer& buffer = m_skyLightingReadback[slot & 1u];
    if (!m_readbackPending[slot & 1u] || !buffer.mapped) return;
    m_readbackPending[slot & 1u] = false;
    vmaInvalidateAllocation(m_context->allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
    SkyLightingData data;
    std::memcpy(&data, buffer.mapped, sizeof(data));
    const auto finite = [](const glm::vec4& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w); };
    if (!finite(data.irradianceUp) || !finite(data.averageRadiance) || !finite(data.feedback) || data.averageRadiance.w < 0.5f) return;
    weather::GpuLightingFeedback& f = m_feedback;
    f.valid = true;
    f.skyIrradiance = glm::vec3(data.irradianceUp);
    f.averageRadiance = glm::vec3(data.averageRadiance);
    f.localSunVisibility = std::clamp(data.feedback.x, 0.0f, 1.0f);
    f.regionalSunVisibility = std::clamp(data.feedback.y, 0.0f, 1.0f);
    f.tauMean = std::max(data.feedback.z, 0.0f);
    f.cover = std::clamp(data.feedback.w, 0.0f, 1.0f);
    f.midLayerSunVisibility = std::clamp(data.irradianceUp.w, 0.0f, 1.0f);
    f.sceneLogLuminance = data.sceneMeter.y > 0.5f && std::isfinite(data.sceneMeter.x) ? std::max(data.sceneMeter.x, 0.0f) : -1.0f;
}

void WeatherRenderer::recordComposite(VkCommandBuffer cmd, uint32_t slot, const RenderSettings& settings, const WeatherViewInputs& view,
                                      prof::GpuProfiler& profiler) {
    if (!m_available || !settings.weather.enabled || !settings.weatherFrame || !m_skyRaw.handle || !m_hdrImage) return;
    if (!settings.weather.composite) return;
    const weather::WeatherFrame& f = *settings.weatherFrame;
    prof::GpuZone zone(profiler, cmd, "Weather Composite", kLabelWeather);

    const VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    // Scene distances: written by the ray generation shader (path tracer) or the depth buffer.
    memoryBarrier(cmd, m_context->rayTracingEnabled ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : kCompute,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    // The depth descriptor is statically used by the sky view and composite shaders, so the image
    // must be in the descriptor's layout in both renderers (the path tracer does not read it).
    if (m_depthImage)
        imageBarrier(cmd, m_depthImage, view.depthContentValid ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);

    const uint32_t hw = m_skyRaw.extent.width, hh = m_skyRaw.extent.height;
    {
        prof::GpuZone z(profiler, cmd, "Sky View", kLabelWeather);
        dispatch(cmd, slot, m_skyPipeline, 0, 0, groups(hw, 8), groups(hh, 8), 1, 0.0f);
    }
    computeToCompute(cmd);
    {
        prof::GpuZone z(profiler, cmd, "Sky Resolve", kLabelWeather);
        // Less history during lightning (the flash must not smear) and while the weather changes fast.
        const float blend = f.lightningFlash > 0.05f ? 0.4f : 1.0f;
        dispatch(cmd, slot, m_resolvePipeline, 0, 0, groups(hw, 8), groups(hh, 8), 1, blend);
    }
    computeToCompute(cmd);
    {
        // Catalogue stars: clear the accumulation, splat (one thread per star).
        prof::GpuZone z(profiler, cmd, "Star Splat", kLabelWeather);
        memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkClearColorValue zero{};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cmd, m_starAccum.handle, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (m_starCount > 0 && settings.weather.stars)
            dispatch(cmd, slot, m_starPipeline, 0, 0, groups(m_starCount, 64), 1, 1, 0.0f);
    }
    computeToCompute(cmd);
    {
        prof::GpuZone z(profiler, cmd, "Weather Composite Pass", kLabelWeather);
        imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        dispatch(cmd, slot, m_compositePipeline, 0, 0, groups(view.extent.width, 8), groups(view.extent.height, 8), 1, 0.0f);
        // The camera's meter: log-average luminance of the final HDR frame (exposure, read back).
        computeToCompute(cmd);
        dispatch(cmd, slot, m_meterPipeline, 0, 0, 1, 1, 1, 0.0f);
        imageBarrier(cmd, m_hdrImage, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute,
                     VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    if (m_depthImage)
        imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute,
                     VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, depthStages,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
    m_prevViewProj = view.viewProj;
    m_historyValid = true;
}

} // namespace gfx
