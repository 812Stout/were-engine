#include "renderer/camera_optics.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "fire/fire_blackbody.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace gfx {

namespace {

constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr uint32_t kGhostVertices = 20 * 20 * 6; // kFlareGrid of optics_common.glsl
const glm::vec4 kLabel{0.75f, 0.65f, 1.0f, 1.0f};

// Mirrors OpticsData in shaders/optics_common.glsl (std140).
struct OpticsUniforms {
    glm::vec4 sunDirection, sunColor, cameraPosition, sunNdc, tanHalf, resolution, bloom, lens, sensor, flare, fireRect, fireScale;
    glm::vec4 balance[3]; // rows of the white balance matrix
};

// --- the lens -------------------------------------------------------------------------------------

struct Element {
    double radius;    // mm, 0 = the aperture stop
    double thickness; // to the next surface
    double index;     // of the medium behind it
    double diameter;
};
// Double Gauss, 50 mm f/2 (Tronnier, US 2 673 491), the stop included; sensor half diagonal 21.6 mm.
constexpr Element kLens[] = {
    {29.475, 3.76, 1.67, 25.2},    {84.83, 0.12, 1.0, 25.2},     {19.275, 4.025, 1.67, 23.0},  {40.77, 3.275, 1.699, 23.0},
    {12.75, 5.705, 1.0, 18.0},     {0.0, 4.5, 1.0, 17.1},        {-14.495, 1.18, 1.603, 17.0}, {40.77, 6.065, 1.658, 20.0},
    {-20.385, 0.19, 1.0, 20.0},    {437.065, 3.22, 1.717, 20.0}, {-39.73, 0.0, 1.0, 20.0},
};
constexpr int kSurfaces = static_cast<int>(std::size(kLens));

double indexBefore(int i) { return i == 0 ? 1.0 : kLens[i - 1].index; }

struct ParaxialRay {
    double y, u; // height (mm) and slope dy/dz
};
// Through surface i; 'forward' = towards the sensor. Slopes are dy/dz in either direction.
void refractAt(int i, bool forward, ParaxialRay& ray) {
    if (kLens[i].radius == 0.0) return;
    const double left = indexBefore(i), right = kLens[i].index, power = (right - left) / kLens[i].radius;
    if (forward) ray.u = (left * ray.u - ray.y * power) / right;
    else ray.u = (right * ray.u + ray.y * power) / left;
}
void reflectAt(int i, ParaxialRay& ray) { ray.u = -2.0 * ray.y / kLens[i].radius - ray.u; }

// Height at the stop of a ray that reflects at 'first' (backwards), then at 'second' (forwards).
double ghostStopHeight(int first, int second, ParaxialRay ray) {
    double atStop = 0.0;
    ray.y += ray.u; // the vertex shader starts 1 mm in front of the lens
    const auto visit = [&](int i) {
        if (kLens[i].radius == 0.0) atStop = ray.y;
    };
    for (int i = 0; i < first; ++i) {
        visit(i);
        refractAt(i, true, ray);
        ray.y += ray.u * kLens[i].thickness;
    }
    reflectAt(first, ray);
    for (int i = first - 1; i > second; --i) {
        ray.y -= ray.u * kLens[i].thickness;
        visit(i);
        refractAt(i, false, ray);
    }
    ray.y -= ray.u * kLens[second].thickness;
    reflectAt(second, ray);
    for (int i = second + 1; i < kSurfaces; ++i) {
        ray.y += ray.u * kLens[i - 1].thickness;
        visit(i);
        refractAt(i, true, ray);
    }
    return atStop;
}

struct LensSurface {
    float radius, z, nBefore, nAfter, semiAperture, dispersion, dispersionAfter, coating;
};
struct LensGhost {
    uint32_t first, second;
    float stopA, stopB;
};
struct LensData {
    uint32_t surfaceCount, ghostCount, pad0, pad1;
    LensSurface surfaces[16];
    LensGhost ghosts[64];
};
static_assert(sizeof(LensSurface) == 32 && sizeof(LensGhost) == 16);

// Index difference between 610 nm and 465 nm: ordinary crown to flint glass (Abbe number ~60 to ~35).
double dispersionOf(double index) { return index > 1.0 ? 0.0085 + (index - 1.6) * 0.06 : 0.0; }

// --- white balance ----------------------------------------------------------------------------------

// Linear Rec. 709 -> the same light with a black body of 'kelvin' rendered neutral (Bradford).
glm::dmat3 whiteBalance(double kelvin) {
    if (std::abs(kelvin - 6500.0) < 1.0) return glm::dmat3(1.0);
    // Columns.
    const glm::dmat3 toXyz(0.4124, 0.2126, 0.0193, 0.3576, 0.7152, 0.1192, 0.1805, 0.0722, 0.9505);
    const glm::dmat3 bradford(0.8951, -0.7502, 0.0389, 0.2664, 1.7135, -0.0685, -0.1614, 0.0367, 1.0296);
    const auto cone = [&](double t) {
        const glm::dvec3 rgb = fire::blackbodyRadiance(t);
        const glm::dvec3 xyz = toXyz * rgb;
        return bradford * (xyz / xyz.y);
    };
    const glm::dvec3 gain = cone(6500.0) / cone(kelvin);
    const glm::dmat3 scale(gain.x, 0.0, 0.0, 0.0, gain.y, 0.0, 0.0, 0.0, gain.z);
    const glm::dmat3 m = bradford * toXyz;
    return glm::inverse(m) * scale * m;
}

void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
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

} // namespace

double CameraOptics::lensFocalLength() {
    ParaxialRay ray{1.0, 0.0};
    for (int i = 0; i < kSurfaces; ++i) {
        refractAt(i, true, ray);
        if (i + 1 < kSurfaces) ray.y += ray.u * kLens[i].thickness;
    }
    return -1.0 / ray.u;
}

void CameraOptics::buildLens() {
    LensData data{};
    data.surfaceCount = static_cast<uint32_t>(kSurfaces);
    double z = 0.0;
    ParaxialRay axial{1.0, 0.0};
    for (int i = 0; i < kSurfaces; ++i) {
        const bool cemented = kLens[i].radius != 0.0 && indexBefore(i) > 1.0 && kLens[i].index > 1.0;
        // Coatings of different centre wavelengths, as lens makers spread them: green-ish to purple ghosts.
        static constexpr float kCoating[] = {560.0f, 520.0f, 600.0f, 0.0f, 540.0f, 0.0f, 500.0f, 0.0f, 580.0f, 530.0f, 570.0f};
        data.surfaces[i] = {static_cast<float>(kLens[i].radius), static_cast<float>(z), static_cast<float>(indexBefore(i)),
                            static_cast<float>(kLens[i].index), static_cast<float>(kLens[i].diameter * 0.5),
                            static_cast<float>(dispersionOf(indexBefore(i))), static_cast<float>(dispersionOf(kLens[i].index)),
                            cemented ? 0.0f : kCoating[i]};
        refractAt(i, true, axial);
        if (i + 1 < kSurfaces) {
            axial.y += axial.u * kLens[i].thickness;
            z += kLens[i].thickness;
        }
    }
    m_focalLength = -1.0 / axial.u;
    m_sensorZ = z - axial.y / axial.u;
    // Every pair of glass-air surfaces. Cemented ones reflect a thousandth as much: nothing to see.
    const auto reflects = [](int i) { return kLens[i].radius != 0.0 && !(indexBefore(i) > 1.0 && kLens[i].index > 1.0); };
    for (int first = 1; first < kSurfaces; ++first) {
        if (!reflects(first)) continue;
        for (int second = 0; second < first; ++second) {
            if (!reflects(second) || data.ghostCount >= std::size(data.ghosts)) continue;
            data.ghosts[data.ghostCount++] = {static_cast<uint32_t>(first), static_cast<uint32_t>(second),
                                              static_cast<float>(ghostStopHeight(first, second, {1.0, 0.0})),
                                              static_cast<float>(ghostStopHeight(first, second, {0.0, 1.0}))};
        }
    }
    m_ghostCount = data.ghostCount;
    m_lensBuffer = createBufferWithData(*m_context, &data, sizeof(data), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "Lens Prescription");
    LOG_INFO("optics", "Lens: {:.1f} mm, {} surfaces, {} flare ghosts", m_focalLength, kSurfaces, m_ghostCount);
}

VkPipeline CameraOptics::computePipeline(const char* file, VkPipelineLayout layout, const char* name) {
    VkShaderModule module = loadShaderModule(*m_context, m_shaderDirectory / file);
    VkPipeline pipeline = VK_NULL_HANDLE;
    try {
        pipeline = createComputePipeline(*m_context, module, layout, name);
    } catch (...) {
        vkDestroyShaderModule(m_context->device, module, nullptr);
        throw;
    }
    vkDestroyShaderModule(m_context->device, module, nullptr);
    return pipeline;
}

void CameraOptics::init(VulkanContext& context, const std::filesystem::path& shaderDirectory, VkDescriptorSetLayout frameSetLayout,
                        VkDescriptorSetLayout sceneSetLayout, VkDescriptorSetLayout geometrySetLayout) {
    SPZ_ASSERT(!m_context);
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    VkDevice device = context.device;
    try {
        VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_sampler));
        samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_NEAREST;
        VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &m_pointSampler));

        const VkShaderStageFlags all = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        std::array<VkDescriptorSetLayoutBinding, 9> bindings{};
        std::array<VkDescriptorBindingFlags, 9> flags{};
        for (uint32_t b = 0; b < bindings.size(); ++b) {
            const VkDescriptorType type = b == 0   ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                          : b <= 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                          : b == 8 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[b] = {b, type, 1, b <= 2 ? all : VkShaderStageFlags(VK_SHADER_STAGE_COMPUTE_BIT), nullptr};
            flags[b] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT; // no fire image without a fire
        }
        VkDescriptorSetLayoutBindingFlagsCreateInfo flagInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        flagInfo.bindingCount = static_cast<uint32_t>(flags.size());
        flagInfo.pBindingFlags = flags.data();
        VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        layoutInfo.pNext = &flagInfo;
        layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        layoutInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_setLayout));
        const VkDescriptorSetLayoutBinding bloomBindings[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
                                                               {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}};
        layoutInfo.pNext = nullptr;
        layoutInfo.bindingCount = 2;
        layoutInfo.pBindings = bloomBindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &m_bloomSetLayout));

        const VkDescriptorPoolSize sizes[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4},
                                               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 10},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2}};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 2;
        poolInfo.poolSizeCount = 4;
        poolInfo.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_pool));
        const VkDescriptorSetLayout setLayouts[2] = {m_setLayout, m_setLayout};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = m_pool;
        allocate.descriptorSetCount = 2;
        allocate.pSetLayouts = setLayouts;
        VK_CHECK(vkAllocateDescriptorSets(device, &allocate, m_sets.data()));
        const VkDescriptorPoolSize bloomSizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kMaxLevels},
                                                    {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kMaxLevels}};
        poolInfo.maxSets = 2 * kMaxLevels;
        poolInfo.poolSizeCount = 2;
        poolInfo.pPoolSizes = bloomSizes;
        VK_CHECK(vkCreateDescriptorPool(device, &poolInfo, nullptr, &m_bloomPool));

        VkPipelineLayoutCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipelineInfo.setLayoutCount = 1;
        pipelineInfo.pSetLayouts = &m_setLayout;
        VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &m_layout));
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float)};
        pipelineInfo.pSetLayouts = &m_bloomSetLayout;
        pipelineInfo.pushConstantRangeCount = 1;
        pipelineInfo.pPushConstantRanges = &push;
        VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &m_bloomLayout));
        pipelineInfo.pushConstantRangeCount = 0;
        pipelineInfo.pPushConstantRanges = nullptr;

        m_downPipeline = computePipeline("optics_down.comp.spv", m_bloomLayout, "Bloom Down");
        m_upPipeline = computePipeline("optics_up.comp.spv", m_bloomLayout, "Bloom Up");
        m_sunPipeline = computePipeline("optics_sun.comp.spv", m_layout, "Sun Visibility (depth)");
        m_compositePipeline = computePipeline("optics_composite.comp.spv", m_layout, "Camera Optics Composite");
        if (context.rayTracingEnabled && geometrySetLayout) {
            const VkDescriptorSetLayout rtLayouts[4] = {frameSetLayout, sceneSetLayout, geometrySetLayout, m_setLayout};
            pipelineInfo.setLayoutCount = 4;
            pipelineInfo.pSetLayouts = rtLayouts;
            VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &m_sunRtLayout));
            m_sunRtPipeline = computePipeline("optics_sun_rt.comp.spv", m_sunRtLayout, "Sun Visibility (ray traced)");
        }
        {
            VkShaderModule vertex = loadShaderModule(context, shaderDirectory / "optics_ghost.vert.spv"), fragment = VK_NULL_HANDLE;
            const auto cleanup = [&] {
                vkDestroyShaderModule(device, vertex, nullptr);
                if (fragment) vkDestroyShaderModule(device, fragment, nullptr);
            };
            try {
                fragment = loadShaderModule(context, shaderDirectory / "optics_ghost.frag.spv");
                GraphicsPipelineDesc desc;
                desc.name = "Lens Flare Ghosts";
                desc.vertexShader = vertex;
                desc.fragmentShader = fragment;
                desc.layout = m_layout;
                desc.depthTest = desc.depthWrite = false;
                desc.additiveBlend = true;
                desc.colorFormat = kFormat;
                m_ghostPipeline = createGraphicsPipeline(context, desc);
            } catch (...) {
                cleanup();
                throw;
            }
            cleanup();
        }
        for (size_t i = 0; i < m_uniforms.size(); ++i)
            m_uniforms[i] = createBuffer(context, sizeof(OpticsUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, BufferMemory::CpuToGpu,
                                         std::format("Camera Optics Uniforms {}", i));
        m_sunBuffer = createBuffer(context, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuOnly,
                                   "Sun Visibility");
        buildLens();
        m_available = true;
    } catch (...) {
        shutdown();
        throw;
    }
}

void CameraOptics::destroySized() {
    for (VkImageView view : m_bloom.views) vkDestroyImageView(m_context->device, view, nullptr);
    destroyImage(*m_context, m_bloom.image);
    m_bloom = {};
    destroyImage(*m_context, m_flare);
    destroyImage(*m_context, m_output);
    if (m_bloomPool) VK_CHECK(vkResetDescriptorPool(m_context->device, m_bloomPool, 0));
}

void CameraOptics::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroySized();
    for (Buffer& buffer : m_uniforms) destroyBuffer(*m_context, buffer);
    destroyBuffer(*m_context, m_sunBuffer);
    destroyBuffer(*m_context, m_lensBuffer);
    for (VkPipeline pipeline : {m_downPipeline, m_upPipeline, m_sunPipeline, m_sunRtPipeline, m_compositePipeline, m_ghostPipeline})
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
    for (VkPipelineLayout layout : {m_layout, m_sunRtLayout, m_bloomLayout})
        if (layout) vkDestroyPipelineLayout(device, layout, nullptr);
    for (VkDescriptorPool pool : {m_pool, m_bloomPool})
        if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
    for (VkDescriptorSetLayout layout : {m_setLayout, m_bloomSetLayout})
        if (layout) vkDestroyDescriptorSetLayout(device, layout, nullptr);
    for (VkSampler sampler : {m_sampler, m_pointSampler})
        if (sampler) vkDestroySampler(device, sampler, nullptr);
    *this = {};
}

void CameraOptics::resize(VkExtent2D extent, const Image& hdr, const Image& depth) {
    if (!m_available) return;
    destroySized();
    m_extent = extent;
    m_hdrImage = hdr.handle;
    m_hdrView = hdr.view;
    m_depthImage = depth.handle;
    m_depthView = depth.view;
    VulkanContext& context = *m_context;
    const uint32_t w = std::max((extent.width + 1) / 2, 1u), h = std::max((extent.height + 1) / 2, 1u);
    m_output = createImage2D(context, extent.width, extent.height, kFormat, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT, 1, "Camera Optics Output");
    m_flare = createImage2D(context, w, h, kFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1,
                            "Lens Flare");
    // Down to about 6 pixels: the widest lobe spans the image.
    uint32_t levels = 1;
    while (levels < kMaxLevels && (std::min(w, h) >> levels) >= 6) ++levels;
    m_bloom.image = createImage2D(context, w, h, kFormat, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT, levels, "Bloom");
    for (uint32_t i = 0; i < levels; ++i)
        m_bloom.views.push_back(createImageView(context, m_bloom.image, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, i, 1, 0, 1, std::format("Bloom level {}", i)));

    const auto makeSet = [&](VkImageView source, VkImageLayout sourceLayout, VkImageView target) {
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = m_bloomPool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &m_bloomSetLayout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VK_CHECK(vkAllocateDescriptorSets(context.device, &allocate, &set));
        const VkDescriptorImageInfo images[2] = {{m_sampler, source, sourceLayout}, {VK_NULL_HANDLE, target, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t b = 0; b < 2; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = set;
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = b == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[b].pImageInfo = &images[b];
        }
        vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
        return set;
    };
    for (uint32_t i = 0; i < levels; ++i)
        m_bloom.down.push_back(i == 0 ? makeSet(m_hdrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, m_bloom.views[0])
                                      : makeSet(m_bloom.views[i - 1], VK_IMAGE_LAYOUT_GENERAL, m_bloom.views[i]));
    for (uint32_t i = 0; i + 1 < levels; ++i) m_bloom.up.push_back(makeSet(m_bloom.views[i + 1], VK_IMAGE_LAYOUT_GENERAL, m_bloom.views[i]));
}

uint64_t CameraOptics::memoryBytes() const { return m_bloom.image.sizeBytes + m_flare.sizeBytes + m_output.sizeBytes; }

void CameraOptics::record(VkCommandBuffer cmd, uint32_t slot, const CameraOpticsSettings& settings, const CameraOpticsInputs& in,
                          prof::GpuProfiler& profiler) {
    if (!m_available || !m_output.handle) return;
    slot &= 1u;
    prof::GpuZone zone(profiler, cmd, "Camera Optics", kLabel);

    // --- inputs -----------------------------------------------------------------------------------------
    const float tanY = std::max(in.tanHalfFovY, 1e-3f), tanX = tanY * in.aspect;
    const float sunLength = glm::length(in.sunDirection);
    const glm::vec3 sun = sunLength > 1e-6f ? in.sunDirection / sunLength : glm::vec3(0.0f, 1.0f, 0.0f);
    const glm::vec4 clip = in.viewProj * glm::vec4(sun, 0.0f);
    const glm::vec2 ndc = clip.w > 1e-4f ? glm::vec2(clip) / clip.w : glm::vec2(0.0f);
    const float light = in.sunIrradiance.r + in.sunIrradiance.g + in.sunIrradiance.b;
    const bool canTest = (in.rayTraced && m_sunRtPipeline) || in.depthValid;
    // A lens hood keeps out what comes from far outside the image.
    const bool flare = settings.lensFlare && (settings.ghostIntensity > 0.0f || settings.starburst > 0.0f) && canTest && clip.w > 0.05f && light > 0.0f &&
                       std::abs(ndc.x) < 2.0f && std::abs(ndc.y) < 2.0f;
    const bool ghosts = flare && settings.ghostIntensity > 0.0f;
    const bool bloom = settings.bloom && settings.bloomStrength > 0.0f;

    OpticsUniforms u{};
    u.sunDirection = glm::vec4(sun, std::max(in.sunAngularRadius, 1e-3f));
    u.sunColor = glm::vec4(in.sunIrradiance * in.preExposure, std::clamp(in.cloudTransmittance, 0.0f, 1.0f));
    u.cameraPosition = glm::vec4(in.cameraPosition, static_cast<float>(m_frame % 65536u));
    u.sunNdc = glm::vec4(ndc, flare ? 1.0f : 0.0f, 0.0f);
    u.tanHalf = glm::vec4(tanX, tanY, 0.7f, 0.0f);
    u.resolution = glm::vec4(m_extent.width, m_extent.height, m_flare.extent.width, m_flare.extent.height);
    u.bloom = glm::vec4(bloom ? std::clamp(settings.bloomStrength, 0.0f, 1.0f) : 0.0f, std::clamp(settings.bloomScatter, 0.0f, 1.0f),
                        std::clamp(settings.vignette, 0.0f, 1.0f), std::clamp(settings.chromaticAberration, 0.0f, 10.0f));
    u.lens = glm::vec4(std::clamp(settings.fNumber, 2.0f, 32.0f), static_cast<float>(std::clamp(settings.apertureBlades, 3u, 16u)), settings.apertureRotation,
                       std::clamp(settings.bladeCurvature, 0.0f, 1.0f));
    // The image's corners lie on the lens's image circle, whatever the aspect ratio.
    const float diagonal = std::sqrt(1.0f + in.aspect * in.aspect);
    u.sensor = glm::vec4(21.6f * in.aspect / diagonal, 21.6f / diagonal, static_cast<float>(m_focalLength), static_cast<float>(m_sensorZ));
    u.flare = glm::vec4(ghosts ? std::max(settings.ghostIntensity, 0.0f) : 0.0f, std::max(settings.starburst, 0.0f),
                        static_cast<float>(std::min(settings.lensCoating, 2u)), std::clamp(settings.filmGrain, 0.0f, 4.0f));
    const bool fire = in.fireView && in.fireRect.z > in.fireRect.x && in.fireRect.w > in.fireRect.y;
    u.fireRect = glm::vec4(in.fireRect);
    u.fireScale = glm::vec4(glm::vec2(in.fireSize), fire ? 1.0f : 0.0f, std::abs(settings.whiteBalance - 6500.0f) >= 1.0f ? 1.0f : 0.0f);
    const glm::dmat3 balance = whiteBalance(std::clamp(settings.whiteBalance, 1800.0f, 15000.0f));
    for (int row = 0; row < 3; ++row) u.balance[row] = glm::vec4(glm::vec3(balance[0][row], balance[1][row], balance[2][row]), 0.0f);
    ++m_frame;
    std::memcpy(m_uniforms[slot].mapped, &u, sizeof(u));
    VK_CHECK(vmaFlushAllocation(m_context->allocator, m_uniforms[slot].allocation, 0, VK_WHOLE_SIZE));

    {
        const VkDescriptorBufferInfo buffers[3] = {{m_uniforms[slot].handle, 0, VK_WHOLE_SIZE}, {m_sunBuffer.handle, 0, VK_WHOLE_SIZE}, {m_lensBuffer.handle, 0, VK_WHOLE_SIZE}};
        const VkDescriptorImageInfo images[6] = {
            {m_pointSampler, m_depthView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {m_sampler, fire ? in.fireView : m_bloom.views[0], VK_IMAGE_LAYOUT_GENERAL},
            {m_sampler, m_hdrView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {m_sampler, m_bloom.views[0], VK_IMAGE_LAYOUT_GENERAL},
            {m_sampler, m_flare.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, m_output.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet writes[9]{};
        for (uint32_t b = 0; b < 9; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = m_sets[slot];
            writes[b].dstBinding = b;
            writes[b].descriptorCount = 1;
            writes[b].descriptorType = b == 0   ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                       : b <= 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                                       : b == 8 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            if (b <= 2) writes[b].pBufferInfo = &buffers[b];
            else writes[b].pImageInfo = &images[b - 3];
        }
        vkUpdateDescriptorSets(m_context->device, 9, writes, 0, nullptr);
    }

    // Whatever wrote the HDR image (or the fire image) last. The images of this module are rewritten
    // completely, so their old contents may go; last frame's readers come first.
    memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, kCompute,
                  VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    imageBarrier(cmd, m_bloom.image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, kCompute, 0, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    imageBarrier(cmd, m_output.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, kCompute,
                 VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    if (!m_sunCleared) {
        vkCmdFillBuffer(cmd, m_sunBuffer.handle, 0, VK_WHOLE_SIZE, 0);
        memoryBarrier(cmd, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        m_sunCleared = true;
    }

    // --- bloom ------------------------------------------------------------------------------------------
    if (bloom) {
        prof::GpuZone z(profiler, cmd, "Bloom", kLabel);
        const auto level = [&](VkPipeline pipeline, VkDescriptorSet set, uint32_t mip) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_bloomLayout, 0, 1, &set, 0, nullptr);
            vkCmdPushConstants(cmd, m_bloomLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(float), &u.bloom.y);
            const uint32_t w = std::max(m_bloom.image.extent.width >> mip, 1u), h = std::max(m_bloom.image.extent.height >> mip, 1u);
            vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
            memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute,
                          VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        };
        for (uint32_t i = 0; i < m_bloom.down.size(); ++i) level(m_downPipeline, m_bloom.down[i], i);
        for (uint32_t i = static_cast<uint32_t>(m_bloom.up.size()); i-- > 0;) level(m_upPipeline, m_bloom.up[i], i);
    }

    // --- lens flare -------------------------------------------------------------------------------------
    imageBarrier(cmd, m_flare.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kCompute, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
    if (flare) {
        prof::GpuZone z(profiler, cmd, "Lens Flare", kLabel);
        const bool rays = in.rayTraced && m_sunRtPipeline;
        if (rays) {
            const VkDescriptorSet sets[4] = {in.frameSet, in.sceneSet, in.geometrySet, m_sets[slot]};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_sunRtPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_sunRtLayout, 0, 4, sets, 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
        } else {
            constexpr VkPipelineStageFlags2 depthStages = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
            imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, depthStages,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_sunPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
            vkCmdDispatch(cmd, 1, 1, 1);
            imageBarrier(cmd, m_depthImage, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, kCompute, 0, depthStages,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
        }
        memoryBarrier(cmd, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, kCompute | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    }
    {
        VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        color.imageView = m_flare.view;
        color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        const VkRect2D area{{0, 0}, m_flare.extent};
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = area;
        rendering.layerCount = 1;
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachments = &color;
        prof::GpuZone z(profiler, cmd, "Lens Flare Ghosts", kLabel);
        vkCmdBeginRendering(cmd, &rendering);
        if (ghosts) {
            const VkViewport viewport{0.0f, 0.0f, static_cast<float>(area.extent.width), static_cast<float>(area.extent.height), 0.0f, 1.0f};
            vkCmdSetViewport(cmd, 0, 1, &viewport);
            vkCmdSetScissor(cmd, 0, 1, &area);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_ghostPipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
            vkCmdDraw(cmd, kGhostVertices, m_ghostCount * 3, 0, 0);
        }
        vkCmdEndRendering(cmd);
    }
    imageBarrier(cmd, m_flare.handle, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, kCompute, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

    // --- composite --------------------------------------------------------------------------------------
    {
        prof::GpuZone z(profiler, cmd, "Optics Composite", kLabel);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_compositePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_layout, 0, 1, &m_sets[slot], 0, nullptr);
        vkCmdDispatch(cmd, (m_extent.width + 7) / 8, (m_extent.height + 7) / 8, 1);
    }
    imageBarrier(cmd, m_output.handle, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kCompute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

} // namespace gfx
