#include "renderer/fire_simulation.h"

#include "core/log.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace gfx {

namespace {

// Mirrors 'Sim' in shaders/fire_sim.comp (std140).
struct SimUniforms {
    glm::mat4 localToWorld;
    glm::vec4 grid;
    glm::vec4 time;
    glm::vec4 burner;
    glm::vec4 combustion;
    glm::vec4 flow;
    glm::vec4 wind;
    glm::vec4 misc;
};
static_assert(sizeof(SimUniforms) == 64 + 7 * 16);

constexpr uint32_t kBindings = 16;
constexpr uint32_t kTlasBinding = 15;
const glm::vec4 kLabelFire{1.0f, 0.55f, 0.15f, 1.0f};

VkDescriptorType bindingType(uint32_t b) {
    if (b == 0) return VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    if (b == kTlasBinding) return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    return b <= 10 && b % 2 == 1 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
}

void barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    memory.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memory.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    memory.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    memory.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

uint64_t hashBytes(const void* data, size_t size, uint64_t hash) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}

} // namespace

Image createVolumeImage(VulkanContext& context, const glm::uvec3& size, VkFormat format, const std::string& name) {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_3D;
    info.format = format;
    info.extent = {size.x, size.y, size.z};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    Image image;
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateImage(context.allocator, &info, &allocInfo, &image.handle, &image.allocation, &result));
    image.format = format;
    image.extent = {size.x, size.y};
    image.sizeBytes = result.size;
    vmaSetAllocationName(context.allocator, image.allocation, name.c_str());
    dbg::setObjectName(VK_OBJECT_TYPE_IMAGE, image.handle, name);
    try {
        image.view = createImageView(context, image, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, name + " (view)");
    } catch (...) {
        vmaDestroyImage(context.allocator, image.handle, image.allocation);
        throw;
    }
    return image;
}

// --- pipelines --------------------------------------------------------------------------------

void FireSimulationPipelines::init(VulkanContext& context, const std::filesystem::path& shaderDirectory) {
    VkDevice device = context.device;
    std::array<VkDescriptorSetLayoutBinding, kBindings> bindings{};
    uint32_t count = 0;
    for (uint32_t b = 0; b < kBindings; ++b) {
        if (b == kTlasBinding && !context.rayTracingEnabled) continue;
        bindings[count++] = {b, bindingType(b), 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    layoutInfo.bindingCount = count;
    layoutInfo.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &setLayout));
    const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pipelineInfo.setLayoutCount = 1;
    pipelineInfo.pSetLayouts = &setLayout;
    pipelineInfo.pushConstantRangeCount = 1;
    pipelineInfo.pPushConstantRanges = &push;
    VK_CHECK(vkCreatePipelineLayout(device, &pipelineInfo, nullptr, &layout));
    VkSamplerCreateInfo samplerInfo{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    samplerInfo.magFilter = samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.addressModeU = samplerInfo.addressModeV = samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VK_CHECK(vkCreateSampler(device, &samplerInfo, nullptr, &sampler));

    static constexpr const char* kFiles[kPassCount] = {"clear", "solid", "advect_vel", "advect_scl", "maccormack", "maccormack_vel",
                                                       "react", "curl", "confine", "divergence", "pressure", "project"};
    for (uint32_t i = 0; i < kPassCount; ++i) {
        if (i == Solid && !context.rayTracingEnabled) continue;
        VkShaderModule module = loadShaderModule(context, shaderDirectory / std::format("fire_sim_{}.comp.spv", kFiles[i]));
        try {
            passes[i] = createComputePipeline(context, module, layout, std::format("Fire Simulation ({})", kFiles[i]));
        } catch (...) {
            vkDestroyShaderModule(device, module, nullptr);
            throw;
        }
        vkDestroyShaderModule(device, module, nullptr);
    }
}

void FireSimulationPipelines::shutdown(VulkanContext& context) {
    for (VkPipeline& pipeline : passes)
        if (pipeline) vkDestroyPipeline(context.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(context.device, layout, nullptr);
    if (setLayout) vkDestroyDescriptorSetLayout(context.device, setLayout, nullptr);
    if (sampler) vkDestroySampler(context.device, sampler, nullptr);
    *this = {};
}

// --- one simulation -----------------------------------------------------------------------------

glm::uvec3 FireSimulation::gridFor(const glm::vec3& size, uint32_t resolution) {
    const float longest = std::max({size.x, size.y, size.z, 0.01f});
    // Cells under 7.5 mm cost a torch as much as a bonfire and show nothing more.
    resolution = std::max(std::min(resolution, static_cast<uint32_t>(std::ceil(longest / 0.0075f))), 32u);
    glm::uvec3 grid;
    for (int i = 0; i < 3; ++i) {
        const auto cells = static_cast<uint32_t>(std::ceil(size[i] / longest * static_cast<float>(resolution) / 4.0f)) * 4u;
        grid[i] = std::clamp(cells, 16u, 512u);
    }
    return grid;
}

uint64_t FireSimulation::bytesFor(const glm::uvec3& grid) {
    return static_cast<uint64_t>(grid.x) * grid.y * grid.z * (6 * 8 + 3 * 4); // six RGBA16F, three 32-bit
}

void FireSimulation::create(VulkanContext& context, const FireSimulationPipelines& pipelines, const glm::vec3& size, uint32_t resolution,
                            const std::string& name) {
    destroy(context);
    m_grid = gridFor(size, resolution);
    m_cellSize = std::max({size.x, size.y, size.z, 0.01f}) / static_cast<float>(std::max({m_grid.x, m_grid.y, m_grid.z}));
    try {
        const auto make = [&](Image& image, VkFormat format, const char* what) {
            image = createVolumeImage(context, m_grid, format, std::format("Fire '{}' {}", name, what));
        };
        make(m_velocity, VK_FORMAT_R16G16B16A16_SFLOAT, "velocity");
        make(m_velocityTmp, VK_FORMAT_R16G16B16A16_SFLOAT, "velocity (advected)");
        make(m_scalars, VK_FORMAT_R16G16B16A16_SFLOAT, "temperature / fuel / smoke / flame");
        make(m_scalarsHat, VK_FORMAT_R16G16B16A16_SFLOAT, "scalars (predicted)");
        make(m_scalarsTmp, VK_FORMAT_R16G16B16A16_SFLOAT, "scalars (advected)");
        make(m_curl, VK_FORMAT_R16G16B16A16_SFLOAT, "vorticity");
        make(m_pressure, VK_FORMAT_R32_SFLOAT, "pressure");
        make(m_divergence, VK_FORMAT_R32_SFLOAT, "divergence");
        make(m_solid, VK_FORMAT_R32_UINT, "obstacles");
        for (size_t i = 0; i < m_uniforms.size(); ++i)
            m_uniforms[i] = createBuffer(context, sizeof(SimUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, BufferMemory::CpuToGpu,
                                         std::format("Fire Simulation Uniforms {}", i));

        const VkDescriptorPoolSize sizes[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
                                               {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 10},
                                               {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 18},
                                               {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 2}};
        VkDescriptorPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        poolInfo.maxSets = 2;
        poolInfo.poolSizeCount = context.rayTracingEnabled ? 4 : 3;
        poolInfo.pPoolSizes = sizes;
        VK_CHECK(vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &m_pool));
        const VkDescriptorSetLayout layouts[2] = {pipelines.setLayout, pipelines.setLayout};
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = m_pool;
        allocate.descriptorSetCount = 2;
        allocate.pSetLayouts = layouts;
        VK_CHECK(vkAllocateDescriptorSets(context.device, &allocate, m_sets.data()));

        // Binding order of fire_sim.comp: sampled / storage pairs, then the storage-only images.
        const VkImageView views[14] = {VK_NULL_HANDLE, m_velocity.view, m_velocity.view, m_velocityTmp.view, m_velocityTmp.view,
                                       m_scalars.view, m_scalars.view, m_scalarsHat.view, m_scalarsHat.view, m_scalarsTmp.view,
                                       m_scalarsTmp.view, m_pressure.view, m_divergence.view, m_solid.view};
        for (uint32_t s = 0; s < 2; ++s) {
            const VkDescriptorBufferInfo buffer{m_uniforms[s].handle, 0, VK_WHOLE_SIZE};
            std::array<VkDescriptorImageInfo, 15> images{};
            std::array<VkWriteDescriptorSet, 15> writes{};
            for (uint32_t b = 0; b < 15; ++b) {
                writes[b] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                writes[b].dstSet = m_sets[s];
                writes[b].dstBinding = b;
                writes[b].descriptorCount = 1;
                writes[b].descriptorType = bindingType(b);
                if (b == 0) {
                    writes[b].pBufferInfo = &buffer;
                } else {
                    images[b] = {pipelines.sampler, b == 14 ? m_curl.view : views[b], VK_IMAGE_LAYOUT_GENERAL};
                    writes[b].pImageInfo = &images[b];
                }
            }
            vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    } catch (...) {
        destroy(context);
        throw;
    }
    LOG_INFO("fire", "Simulation '{}': {} x {} x {} cells of {:.1f} cm, {:.0f} MiB", name, m_grid.x, m_grid.y, m_grid.z, m_cellSize * 100.0f,
             static_cast<double>(memoryBytes()) / 1048576.0);
}

void FireSimulation::destroy(VulkanContext& context) {
    for (Image* image : {&m_velocity, &m_velocityTmp, &m_scalars, &m_scalarsHat, &m_scalarsTmp, &m_curl, &m_pressure, &m_divergence, &m_solid})
        destroyImage(context, *image);
    for (Buffer& buffer : m_uniforms) destroyBuffer(context, buffer);
    if (m_pool) vkDestroyDescriptorPool(context.device, m_pool, nullptr);
    *this = {};
}

uint64_t FireSimulation::memoryBytes() const {
    uint64_t bytes = 0;
    for (const Image* image : {&m_velocity, &m_velocityTmp, &m_scalars, &m_scalarsHat, &m_scalarsTmp, &m_curl, &m_pressure, &m_divergence, &m_solid})
        bytes += image->sizeBytes;
    return bytes;
}

void FireSimulation::record(VkCommandBuffer cmd, uint32_t slot, const FireSimulationPipelines& pipelines, const fire::FireEmitter& e,
                            const fire::FireSettings& settings, const glm::mat4& localToWorld, VkAccelerationStructureKHR tlas,
                            uint64_t sceneVersion, VulkanContext& context, prof::GpuProfiler& profiler) {
    if (!valid()) return;
    slot &= 1u;
    const uint32_t substeps = std::clamp(settings.simSubsteps, 1u, 4u);
    // A stable step: at most 1/30 s per frame, so a hitch slows the fire instead of blowing it up.
    const float frameStep = settings.paused ? 0.0f : std::clamp(settings.deltaTime * e.animationSpeed, 0.0f, 1.0f / 30.0f);
    const float dt = frameStep / static_cast<float>(substeps);

    const glm::vec3 box = boxSize();
    SimUniforms u{};
    u.localToWorld = localToWorld;
    u.grid = glm::vec4(glm::vec3(m_grid), m_cellSize);
    u.time = glm::vec4(dt, static_cast<float>(std::fmod(m_time, 4096.0)), static_cast<float>(e.seed % 8192u), 1.0f);
    u.burner = glm::vec4(box.x * 0.5f, box.z * 0.5f, e.burnerRadius, e.fuelRate);
    u.combustion = glm::vec4(std::max(e.flameTemperature - e.ambientTemperature, 1.0f), e.burnRate, e.coolingRate, e.smokeYield);
    u.flow = glm::vec4(e.buoyancy, e.expansion, e.vorticity, e.turbulence);
    // Wind is given in world directions; the solver works in the volume's frame.
    const glm::mat3 axes(glm::normalize(glm::vec3(localToWorld[0])), glm::normalize(glm::vec3(localToWorld[1])), glm::normalize(glm::vec3(localToWorld[2])));
    u.wind = glm::vec4(glm::transpose(axes) * e.wind, e.smokeDissipation);
    u.misc = glm::vec4(e.ambientTemperature, 1.75f, 0.0f, 0.0f);
    std::memcpy(m_uniforms[slot].mapped, &u, sizeof(u));
    VK_CHECK(vmaFlushAllocation(context.allocator, m_uniforms[slot].allocation, 0, VK_WHOLE_SIZE));

    if (tlas && context.rayTracingEnabled) {
        VkWriteDescriptorSetAccelerationStructureKHR accel{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
        accel.accelerationStructureCount = 1;
        accel.pAccelerationStructures = &tlas;
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.pNext = &accel;
        write.dstSet = m_sets[slot];
        write.dstBinding = kTlasBinding;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
    }

    if (!m_layoutsReady) {
        for (Image* image : {&m_velocity, &m_velocityTmp, &m_scalars, &m_scalarsHat, &m_scalarsTmp, &m_curl, &m_pressure, &m_divergence, &m_solid})
            imageBarrier(cmd, image->handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        m_layoutsReady = true;
    }
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.layout, 0, 1, &m_sets[slot], 0, nullptr);
    const auto run = [&](FireSimulationPipelines::Pass pass, uint32_t parity = 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.passes[pass]);
        vkCmdPushConstants(cmd, pipelines.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parity), &parity);
        const uint32_t width = pass == FireSimulationPipelines::Pressure ? (m_grid.x + 1) / 2 : m_grid.x; // one colour of the checkerboard
        vkCmdDispatch(cmd, (width + 3) / 4, (m_grid.y + 3) / 4, (m_grid.z + 3) / 4);
        barrier(cmd);
    };
    using P = FireSimulationPipelines;

    barrier(cmd); // last frame's passes, and the ray march that sampled the fields
    if (!m_cleared) {
        run(P::Clear);
        m_cleared = true;
        m_time = 0.0;
        m_solidKey = 0;
    }
    uint64_t key = hashBytes(&localToWorld, sizeof(localToWorld), 1469598103934665603ull);
    key = hashBytes(&sceneVersion, sizeof(sceneVersion), key) | 1u;
    if (key != m_solidKey && tlas && pipelines.passes[P::Solid]) {
        prof::GpuZone zone(profiler, cmd, "Fire Obstacles", kLabelFire);
        run(P::Solid);
        m_solidKey = key;
    }
    if (dt <= 0.0f) return;

    prof::GpuZone zone(profiler, cmd, "Fire Simulation", kLabelFire);
    const uint32_t iterations = std::clamp(settings.pressureIterations, 4u, 200u);
    for (uint32_t s = 0; s < substeps; ++s) {
        run(P::AdvectVelocity);
        run(P::AdvectScalars);
        run(P::MacCormack);
        run(P::MacCormackVelocity);
        run(P::React);
        if (e.vorticity > 0.0f) {
            run(P::Curl);
            run(P::Confine);
        }
        run(P::Divergence);
        for (uint32_t i = 0; i < iterations; ++i) {
            run(P::Pressure, 0);
            run(P::Pressure, 1);
        }
        run(P::Project);
        m_time += dt;
    }
}

} // namespace gfx
