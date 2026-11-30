#include "renderer/environment.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/parallel.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_markers.h"
#include "renderer/light_sampling.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"
#include "scene/texture_processing.h"

#include <glm/gtc/constants.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace gfx {

namespace {

using Clock = std::chrono::steady_clock;

constexpr VkFormat kHdrFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr uint32_t kEnvironmentSize = 1024;   // cube face, mip 0
constexpr uint32_t kIrradianceSize = 32;
constexpr uint32_t kPrefilteredSize = 256;
constexpr uint32_t kPrefilteredMips = 6;      // 256 .. 8, roughness 0 .. 1
constexpr uint32_t kBrdfLutSize = 256;
// Luminance above which an HDR pixel is treated as part of the sun disc. Daylight sky stays
// well below this (the Kloppenheim sky averages about 0.8); the sun is five orders brighter.
constexpr float kSunThreshold = 32.0f;

struct ComputePush {
    uint32_t size;
    float param;
    uint32_t sampleCount;
    float param2;
    float param3;
};

double secondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

bool formatSupports(VulkanContext& context, VkFormat format, VkFormatFeatureFlags features) {
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(context.physicalDevice, format, &props);
    return (props.optimalTilingFeatures & features) == features;
}

// Same mapping as equirectUV() in cube_utils.glsl, inverted.
glm::vec3 equirectDirection(float u, float v) {
    const float phi = (u - 0.5f) * glm::two_pi<float>();
    const float theta = v * glm::pi<float>();
    return glm::vec3(std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi));
}

} // namespace

void Environment::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    SPZ_ASSERT(!m_context);
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;

    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.maxLod = VK_LOD_CLAMP_NONE;
    VK_CHECK(vkCreateSampler(device, &info, nullptr, &m_cubeSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_cubeSampler, "Environment Cube Sampler");
    info.maxLod = 0.0f;
    VK_CHECK(vkCreateSampler(device, &info, nullptr, &m_lutSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_lutSampler, "BRDF LUT Sampler");
    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VK_CHECK(vkCreateSampler(device, &info, nullptr, &m_equirectSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_equirectSampler, "Equirect Sampler");

    // One layout for every generation shader: binding 0 = source, binding 1 = target.
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = bindings;
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));

    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ComputePush)};
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &m_setLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &range;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &m_pipelineLayout));
    dbg::setObjectName(VK_OBJECT_TYPE_PIPELINE_LAYOUT, m_pipelineLayout, "Environment Generation Layout");

    const VkDescriptorPoolSize poolSizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16}};
    VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    poolInfo.maxSets = 16;
    poolInfo.poolSizeCount = 2;
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));

    m_equirectPipeline = loadPipeline("env_equirect_to_cube.comp.spv");
    m_irradiancePipeline = loadPipeline("env_irradiance.comp.spv");
    if (kSpecularSupported) {
        m_prefilterPipeline = loadPipeline("env_prefilter.comp.spv");
        m_lutPipeline = loadPipeline("env_brdf_lut.comp.spv");
    }

    createPlaceholders();
    const GpuAliasEntry placeholder{1.0f, 0u, 1.0f, 0.0f};
    m_samplingBuffer = createBufferWithData(context, &placeholder, sizeof(placeholder), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            "Environment Sampling Table (placeholder)");
}

VkPipeline Environment::loadPipeline(const char* shaderName) {
    VkShaderModule shader = loadShaderModule(*m_context, m_shaderDirectory / shaderName);
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        pipeline = createComputePipeline(*m_context, shader, m_pipelineLayout, shaderName);
    } catch (...) {
        vkDestroyShaderModule(m_context->device, shader, nullptr);
        throw;
    }
    vkDestroyShaderModule(m_context->device, shader, nullptr);
    return pipeline;
}

void Environment::createPlaceholders() {
    VulkanContext& context = *m_context;
    const auto make = [&](const char* name, bool cube) {
        ImageDesc desc;
        desc.name = name;
        desc.format = kHdrFormat;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        desc.layers = cube ? 6 : 1;
        desc.cube = cube;
        return createImage(context, desc);
    };
    m_environment = make("Environment (placeholder)", true);
    m_irradiance = make("Irradiance (placeholder)", true);
    m_prefiltered = make("Prefiltered Environment (placeholder)", true);
    m_brdfLut = make("BRDF LUT (placeholder)", false);

    context.immediateSubmit([&](VkCommandBuffer cmd) {
        for (Image* image : {&m_environment, &m_irradiance, &m_prefiltered, &m_brdfLut}) {
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                VK_REMAINING_ARRAY_LAYERS};
            vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
    });
}

void Environment::destroyImages() {
    for (Image* image : {&m_environment, &m_irradiance, &m_prefiltered, &m_brdfLut}) destroyImage(*m_context, *image);
}

void Environment::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyImages();
    destroyBuffer(*m_context, m_samplingBuffer);
    for (VkPipeline* pipeline : {&m_equirectPipeline, &m_irradiancePipeline, &m_prefilterPipeline, &m_lutPipeline}) {
        if (*pipeline) vkDestroyPipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
    if (m_pool) vkDestroyDescriptorPool(device, m_pool, nullptr);
    if (m_pipelineLayout) vkDestroyPipelineLayout(device, m_pipelineLayout, nullptr);
    if (m_setLayout) vkDestroyDescriptorSetLayout(device, m_setLayout, nullptr);
    if (m_cubeSampler) vkDestroySampler(device, m_cubeSampler, nullptr);
    if (m_lutSampler) vkDestroySampler(device, m_lutSampler, nullptr);
    if (m_equirectSampler) vkDestroySampler(device, m_equirectSampler, nullptr);
    m_equirectSampler = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_pipelineLayout = VK_NULL_HANDLE;
    m_setLayout = VK_NULL_HANDLE;
    m_cubeSampler = m_lutSampler = VK_NULL_HANDLE;
    m_context = nullptr;
}

uint64_t Environment::memoryBytes() const {
    return m_environment.sizeBytes + m_irradiance.sizeBytes + m_prefiltered.sizeBytes + m_brdfLut.sizeBytes +
           m_samplingBuffer.size;
}

void Environment::dispatch(VkCommandBuffer cmd, VkPipeline pipeline, VkImageView sampled, VkSampler sampler,
                           VkImageView storage, uint32_t size, uint32_t layers, float param, uint32_t sampleCount,
                           float param2, float param3) {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo allocInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    allocInfo.descriptorPool = m_pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &m_setLayout;
    VK_CHECK(vkAllocateDescriptorSets(m_context->device, &allocInfo, &set));

    const VkDescriptorImageInfo source{sampler, sampled, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo target{VK_NULL_HANDLE, storage, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    uint32_t writeCount = 0;
    if (sampled) {
        writes[writeCount] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[writeCount].dstSet = set;
        writes[writeCount].dstBinding = 0;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[writeCount].pImageInfo = &source;
        ++writeCount;
    }
    writes[writeCount] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    writes[writeCount].dstSet = set;
    writes[writeCount].dstBinding = 1;
    writes[writeCount].descriptorCount = 1;
    writes[writeCount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[writeCount].pImageInfo = &target;
    ++writeCount;
    vkUpdateDescriptorSets(m_context->device, writeCount, writes, 0, nullptr);

    const ComputePush push{size, param, sampleCount, param2, param3};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    vkCmdDispatch(cmd, (size + 7) / 8, (size + 7) / 8, layers);
}

bool Environment::load(const std::filesystem::path& hdrPath) {
    CPU_PROFILE_SCOPE("Load Environment");
    VulkanContext& context = *m_context;

    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                        VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if (!formatSupports(context, kHdrFormat, needed)) {
        LOG_WARN("env", "RGBA16F storage/blit is not supported: HDR environment lighting is unavailable");
        return false;
    }

    // --- decode -------------------------------------------------------------------------------
    auto start = Clock::now();
    scene::HdrImage hdr;
    {
        CPU_PROFILE_SCOPE("Decode HDR");
        if (!scene::loadHdrImage(hdrPath, hdr)) return false;
    }
    EnvironmentInfo info;
    info.path = hdrPath;
    info.sourceWidth = hdr.width;
    info.sourceHeight = hdr.height;

    // Statistics (solid-angle weighted: rows near the poles cover less of the sphere) and the
    // brightest direction, which for an outdoor HDR is the sun.
    std::vector<uint16_t> halfPixels(static_cast<size_t>(hdr.width) * hdr.height * 4);
    {
        CPU_PROFILE_SCOPE("Convert HDR To Half");
        std::vector<double> rowLuminance(hdr.height, 0.0);
        std::vector<float> rowMax(hdr.height, 0.0f);
        std::vector<uint32_t> rowMaxX(hdr.height, 0);
        std::vector<glm::dvec3> rowSun(hdr.height, glm::dvec3(0.0));
        std::vector<glm::dvec3> rowSkyUp(hdr.height, glm::dvec3(0.0));
        std::vector<uint32_t> rowSunPixels(hdr.height, 0);
        // Solid angle of one pixel in row y: (2 pi / width) * (pi / height) * sin(theta).
        const double pixelArea = (2.0 * glm::pi<double>() / hdr.width) * (glm::pi<double>() / hdr.height);
        core::parallelFor(hdr.height, 0, [&](size_t y) {
            double sum = 0.0;
            const double theta = (y + 0.5) / hdr.height * glm::pi<double>();
            const double solidAngle = pixelArea * std::sin(theta);
            const double cosTheta = std::cos(theta); // against +Y (up)
            for (uint32_t x = 0; x < hdr.width; ++x) {
                const float* p = &hdr.rgb[(y * hdr.width + x) * 3];
                const float luminance = 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
                sum += luminance;
                const glm::dvec3 rgb(p[0], p[1], p[2]);
                if (luminance > kSunThreshold) {
                    rowSun[y] += rgb * solidAngle;
                    ++rowSunPixels[y];
                } else if (cosTheta > 0.0) {
                    rowSkyUp[y] += rgb * solidAngle * cosTheta;
                }
                if (luminance > rowMax[y]) {
                    rowMax[y] = luminance;
                    rowMaxX[y] = x;
                }
                uint16_t* out = &halfPixels[(y * hdr.width + x) * 4];
                for (int c = 0; c < 3; ++c) out[c] = glm::packHalf1x16(std::min(p[c], 65000.0f));
                out[3] = glm::packHalf1x16(1.0f);
            }
            rowLuminance[y] = sum / hdr.width;
        });
        core::setCurrentThreadName("main");
        double weighted = 0.0, weights = 0.0;
        uint32_t maxRow = 0;
        for (uint32_t y = 0; y < hdr.height; ++y) {
            const double w = std::sin((y + 0.5) / hdr.height * glm::pi<double>());
            weighted += rowLuminance[y] * w;
            weights += w;
            if (rowMax[y] > rowMax[maxRow]) maxRow = y;
        }
        glm::dvec3 sun(0.0), skyUp(0.0);
        for (uint32_t y = 0; y < hdr.height; ++y) {
            sun += rowSun[y];
            skyUp += rowSkyUp[y];
            info.sunPixels += rowSunPixels[y];
        }
        info.sunIrradiance = glm::vec3(sun);
        info.skyIrradianceUp = glm::vec3(skyUp);
        info.sunThreshold = kSunThreshold;
        info.averageLuminance = static_cast<float>(weighted / weights);
        info.maxLuminance = rowMax[maxRow];
        info.brightestDirection = equirectDirection((rowMaxX[maxRow] + 0.5f) / hdr.width, (maxRow + 0.5f) / hdr.height);
    }
    // Importance sampling table for the path tracer (same sun clamp as the irradiance map).
    std::vector<GpuAliasEntry> sampling;
    {
        CPU_PROFILE_SCOPE("Build Environment Sampling Table");
        const auto tableStart = Clock::now();
        sampling = buildEnvironmentDistribution(hdr.rgb.data(), hdr.width, hdr.height, kSunThreshold);
        m_samplingBuildMs = secondsSince(tableStart) * 1000.0;
    }
    hdr.rgb.clear();
    hdr.rgb.shrink_to_fit();
    info.loadSeconds = secondsSince(start);

    // --- GPU generation -----------------------------------------------------------------------
    start = Clock::now();
    TextureUpload upload;
    upload.name = "Environment Equirect";
    upload.format = kHdrFormat;
    upload.data = reinterpret_cast<const uint8_t*>(halfPixels.data());
    upload.mips.push_back({hdr.width, hdr.height, 0, halfPixels.size() * sizeof(uint16_t)});
    std::vector<Image> sources = createTexturesBatched(context, {upload});
    Image source = sources[0];
    halfPixels.clear();
    halfPixels.shrink_to_fit();

    VK_CHECK(vkDeviceWaitIdle(context.device)); // nothing may be sampling the placeholders being replaced
    destroyImages();
    if (!sampling.empty()) {
        destroyBuffer(context, m_samplingBuffer);
        m_samplingBuffer = createBufferWithData(context, sampling.data(), sampling.size() * sizeof(GpuAliasEntry),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "Environment Sampling Table");
        LOG_INFO("env", "Environment sampling table: {}x{} alias table ({:.1f} MiB) built in {:.1f} ms",
                 kEnvironmentSampleWidth, kEnvironmentSampleHeight, m_samplingBuffer.size / 1048576.0, m_samplingBuildMs);
    }

    const uint32_t envMips = mipLevelCount(kEnvironmentSize, kEnvironmentSize);
    const auto makeCube = [&](const char* name, uint32_t size, uint32_t mips, VkImageUsageFlags extra) {
        ImageDesc desc;
        desc.name = name;
        desc.width = desc.height = size;
        desc.format = kHdrFormat;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | extra;
        desc.mipLevels = mips;
        desc.layers = 6;
        desc.cube = true;
        return createImage(context, desc);
    };
    m_environment = makeCube("Environment Cube", kEnvironmentSize, envMips,
                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    m_irradiance = makeCube("Irradiance Cube", kIrradianceSize, 1, 0);
    const bool specular = kSpecularSupported;
    m_prefiltered = specular ? makeCube("Prefiltered Environment", kPrefilteredSize, kPrefilteredMips, 0)
                             : makeCube("Prefiltered Environment (unused: pbr_brdf.glsl not implemented)", 1, 1,
                                        VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    {
        ImageDesc desc;
        desc.name = specular ? "BRDF LUT" : "BRDF LUT (unused: pbr_brdf.glsl not implemented)";
        desc.width = desc.height = specular ? kBrdfLutSize : 1;
        desc.format = kHdrFormat;
        desc.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        m_brdfLut = createImage(context, desc);
    }

    // Storage views: one 2D-array view per written mip (cube faces as layers).
    std::vector<VkImageView> storageViews;
    const auto storageView = [&](const Image& image, uint32_t mip, uint32_t layers) {
        storageViews.push_back(createImageView(context, image, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_ASPECT_COLOR_BIT,
                                               mip, 1, 0, layers, "Environment Storage View"));
        return storageViews.back();
    };

    try {
        context.immediateSubmit([&](VkCommandBuffer cmd) {
            const auto toGeneral = [&](const Image& image) {
                imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            };
            const auto toRead = [&](const Image& image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                                    VkImageLayout oldLayout) {
                imageBarrier(cmd, image.handle, oldLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, srcStage, srcAccess,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            };

            // 1. Equirect -> cube mip 0.
            imageBarrier(cmd, m_environment.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1);
            dispatch(cmd, m_equirectPipeline, source.view, m_equirectSampler, storageView(m_environment, 0, 6),
                     kEnvironmentSize, 6, 0.0f, 0, 0.0f);

            // 2. Mip chain by successive linear blits (all six faces per blit).
            imageBarrier(cmd, m_environment.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1);
            for (uint32_t mip = 1; mip < envMips; ++mip) {
                imageBarrier(cmd, m_environment.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, mip, 1);
                const int32_t src = static_cast<int32_t>(std::max(kEnvironmentSize >> (mip - 1), 1u));
                const int32_t dst = static_cast<int32_t>(std::max(kEnvironmentSize >> mip, 1u));
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip - 1, 0, 6};
                blit.srcOffsets[1] = {src, src, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0, 6};
                blit.dstOffsets[1] = {dst, dst, 1};
                vkCmdBlitImage(cmd, m_environment.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, m_environment.handle,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                imageBarrier(cmd, m_environment.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_BLIT_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, mip, 1);
            }
            toRead(m_environment, VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

            // 3. Irradiance. Each theta step spans about 1.4 degrees; sample a mip whose texels
            //    are about that size (64 px faces) so the fixed grid does not alias.
            toGeneral(m_irradiance);
            const uint32_t thetaSteps = 64;
            const float stepAngle = 0.5f * glm::pi<float>() / thetaSteps;
            const float lod = std::clamp(std::log2(kEnvironmentSize * stepAngle / (0.5f * glm::pi<float>())), 0.0f,
                                         static_cast<float>(envMips - 1));
            dispatch(cmd, m_irradiancePipeline, m_environment.view, m_cubeSampler, storageView(m_irradiance, 0, 6),
                     kIrradianceSize, 6, lod, thetaSteps, kSunThreshold);
            toRead(m_irradiance, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_IMAGE_LAYOUT_GENERAL);

            // 4. Specular resources: only with the hand-written BRDF (see the header).
            if (specular) {
                toGeneral(m_prefiltered);
                for (uint32_t mip = 0; mip < kPrefilteredMips; ++mip) {
                    const float roughness = static_cast<float>(mip) / static_cast<float>(kPrefilteredMips - 1);
                    dispatch(cmd, m_prefilterPipeline, m_environment.view, m_cubeSampler,
                             storageView(m_prefiltered, mip, 6), std::max(kPrefilteredSize >> mip, 1u), 6, roughness,
                             mip == 0 ? 1u : 1024u, static_cast<float>(kEnvironmentSize), kSunThreshold);
                }
                toRead(m_prefiltered, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);
                toGeneral(m_brdfLut);
                dispatch(cmd, m_lutPipeline, VK_NULL_HANDLE, VK_NULL_HANDLE, storageView(m_brdfLut, 0, 1), kBrdfLutSize,
                         1, 0.0f, 1024u, 0.0f);
                toRead(m_brdfLut, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_IMAGE_LAYOUT_GENERAL);
            } else {
                for (Image* image : {&m_prefiltered, &m_brdfLut}) {
                    imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
                    const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
                    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                        VK_REMAINING_ARRAY_LAYERS};
                    vkCmdClearColorImage(cmd, image->handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
                    toRead(*image, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                }
            }
        });
    } catch (...) {
        for (VkImageView view : storageViews) vkDestroyImageView(context.device, view, nullptr);
        destroyImage(context, source);
        vkResetDescriptorPool(context.device, m_pool, 0);
        throw;
    }
    for (VkImageView view : storageViews) vkDestroyImageView(context.device, view, nullptr);
    destroyImage(context, source);
    VK_CHECK(vkResetDescriptorPool(context.device, m_pool, 0));

    info.generateSeconds = secondsSince(start);
    m_info = info;
    m_loaded = true;
    m_specularReady = specular;

    LOG_INFO("env", "Environment '{}': {}x{} equirect, average luminance {:.3f}, peak {:.0f}, brightest direction "
             "({:.2f}, {:.2f}, {:.2f})",
             hdrPath.filename().string(), info.sourceWidth, info.sourceHeight, info.averageLuminance, info.maxLuminance,
             info.brightestDirection.x, info.brightestDirection.y, info.brightestDirection.z);
    const auto luminance = [](const glm::vec3& c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; };
    LOG_INFO("env", "Sun disc in the HDR: {} pixels above luminance {:.0f}, irradiance {:.2f} (rgb {:.2f} {:.2f} {:.2f}); "
             "sky irradiance on an upward surface {:.2f}. The irradiance map excludes the sun; the directional light "
             "can carry it instead.",
             info.sunPixels, kSunThreshold, luminance(info.sunIrradiance), info.sunIrradiance.r, info.sunIrradiance.g,
             info.sunIrradiance.b, luminance(info.skyIrradianceUp));
    LOG_INFO("env", "Environment maps generated in {:.2f} s (decode {:.2f} s): cube {}px x {} mips, irradiance {}px, {} "
             "({:.0f} MiB)",
             info.generateSeconds, info.loadSeconds, kEnvironmentSize, envMips, kIrradianceSize,
             specular ? std::format("prefiltered {}px x {} mips, BRDF LUT {}px", kPrefilteredSize, kPrefilteredMips,
                                    kBrdfLutSize)
                      : std::string("specular IBL skipped until pbr_brdf.glsl is implemented"),
             memoryBytes() / (1024.0 * 1024.0));
    return true;
}

} // namespace gfx
