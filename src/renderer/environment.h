// HDR environment lighting resources.
//
//   environment cube   the equirectangular HDR resampled into a cube map with a full mip chain
//                      (background sky, and the source for the maps below)
//   irradiance cube    cosine-convolved environment for diffuse lighting (stores E / pi)
//   prefiltered cube   GGX-prefiltered environment, roughness in the mip chain   [PBR only]
//   BRDF LUT           split-sum scale/bias table                                 [PBR only]
//   sampling table     alias table over a 512 x 256 equirectangular luminance grid (sun disc
//                      clamped) for the path tracer's environment importance sampling
//
// The two PBR-only resources are produced by compute shaders that call the BRDF functions of
// shaders/pbr_brdf.glsl; they are generated when that file defines PBR_BRDF_IMPLEMENTED 1
// (SPZ_PBR_BRDF_IMPLEMENTED in C++), otherwise they stay 1x1 placeholders.
//
// Before load() succeeds every resource is a 1x1 placeholder, so descriptors are always valid.
#pragma once

#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <filesystem>
#include <string>

namespace gfx {

class VulkanContext;

struct EnvironmentInfo {
    std::filesystem::path path;
    uint32_t sourceWidth = 0;
    uint32_t sourceHeight = 0;
    float averageLuminance = 0.0f;  // of the source image, solid-angle weighted
    float maxLuminance = 0.0f;
    glm::vec3 brightestDirection{0.0f, 1.0f, 0.0f}; // usually the sun
    // The sun disc of the HDR (pixels brighter than sunThreshold), integrated over solid
    // angle: the irradiance it delivers at normal incidence, in the units of the irradiance map
    // times pi. The irradiance map excludes it (radiance is clamped to sunThreshold) so that the
    // shadowed directional light can carry this energy instead of unshadowed ambient light.
    glm::vec3 sunIrradiance{0.0f};
    uint32_t sunPixels = 0;
    float sunThreshold = 0.0f;
    glm::vec3 skyIrradianceUp{0.0f};  // irradiance on an upward-facing surface, sun excluded
    double loadSeconds = 0.0;       // file decode
    double generateSeconds = 0.0;   // GPU cube, mips, convolutions
};

class Environment {
public:
    static constexpr bool kSpecularSupported = SPZ_PBR_BRDF_IMPLEMENTED != 0;

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown();

    // Loads an equirectangular Radiance .hdr file and generates the maps. Blocks (a second or
    // so). Returns false and keeps the placeholders if the file cannot be used.
    bool load(const std::filesystem::path& hdrPath);

    bool loaded() const { return m_loaded; }
    bool specularReady() const { return m_specularReady; }
    const EnvironmentInfo& info() const { return m_info; }

    VkImageView environmentView() const { return m_environment.view; }
    VkImageView irradianceView() const { return m_irradiance.view; }
    VkImageView prefilteredView() const { return m_prefiltered.view; }
    VkImageView brdfLutView() const { return m_brdfLut.view; }
    VkSampler cubeSampler() const { return m_cubeSampler; }
    VkSampler lutSampler() const { return m_lutSampler; }
    // Storage buffer of GpuAliasEntry (light_sampling.h); a 1-entry placeholder until load().
    const Buffer& samplingBuffer() const { return m_samplingBuffer; }
    double samplingBuildMs() const { return m_samplingBuildMs; }
    float prefilteredMaxMip() const { return static_cast<float>(m_prefiltered.mipLevels - 1); }
    uint64_t memoryBytes() const;

private:
    void createPlaceholders();
    void destroyImages();
    VkPipeline loadPipeline(const char* shaderName);
    // Records a compute dispatch over size x size x layers texels.
    void dispatch(VkCommandBuffer cmd, VkPipeline pipeline, VkImageView sampled, VkSampler sampler,
                  VkImageView storage, uint32_t size, uint32_t layers, float param, uint32_t sampleCount,
                  float param2, float param3 = 0.0f);

    VulkanContext* m_context = nullptr;
    std::filesystem::path m_shaderDirectory;

    Image m_environment;
    Image m_irradiance;
    Image m_prefiltered;
    Image m_brdfLut;
    Buffer m_samplingBuffer;
    double m_samplingBuildMs = 0.0;
    VkSampler m_cubeSampler = VK_NULL_HANDLE;
    VkSampler m_lutSampler = VK_NULL_HANDLE;
    VkSampler m_equirectSampler = VK_NULL_HANDLE; // wraps in u

    VkDescriptorSetLayout m_setLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkPipeline m_equirectPipeline = VK_NULL_HANDLE;
    VkPipeline m_irradiancePipeline = VK_NULL_HANDLE;
    VkPipeline m_prefilterPipeline = VK_NULL_HANDLE;
    VkPipeline m_lutPipeline = VK_NULL_HANDLE;

    bool m_loaded = false;
    bool m_specularReady = false;
    EnvironmentInfo m_info;
};

} // namespace gfx
