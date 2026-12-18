// GPU combustion and smoke simulation of one fire volume (shaders/fire_sim.comp): a dense staggered
// grid solved with compute shaders every frame. The scene's geometry is an obstacle: cell faces
// blocked by it are found once with ray queries.
#pragma once

#include "fire/fire_params.h"
#include "renderer/gpu_resources.h"

#include <glm/glm.hpp>

#include <array>
#include <filesystem>

namespace prof {
class GpuProfiler;
}

namespace gfx {

class VulkanContext;

Image createVolumeImage(VulkanContext& context, const glm::uvec3& size, VkFormat format, const std::string& name);

// The pipelines, shared by every simulation.
class FireSimulationPipelines {
public:
    enum Pass : uint32_t { Clear, Solid, AdvectVelocity, AdvectScalars, MacCormack, MacCormackVelocity, React, Curl, Confine, Divergence, Pressure, Project, kPassCount };

    void init(VulkanContext& context, const std::filesystem::path& shaderDirectory);
    void shutdown(VulkanContext& context);

    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::array<VkPipeline, kPassCount> passes{}; // Solid is null without ray tracing
    VkSampler sampler = VK_NULL_HANDLE;
};

class FireSimulation {
public:
    // Grid for a box of 'size' metres with 'resolution' cells along its longest side.
    static glm::uvec3 gridFor(const glm::vec3& size, uint32_t resolution);
    static uint64_t bytesFor(const glm::uvec3& grid);

    void create(VulkanContext& context, const FireSimulationPipelines& pipelines, const glm::vec3& size, uint32_t resolution,
                const std::string& name);
    void destroy(VulkanContext& context);
    bool valid() const { return m_scalars.handle != VK_NULL_HANDLE; }

    // Advances the simulation. 'localToWorld' maps metres in the box (origin at its minimum corner)
    // to the world; a change of it or of 'sceneVersion' finds the obstacles again.
    void record(VkCommandBuffer cmd, uint32_t slot, const FireSimulationPipelines& pipelines, const fire::FireEmitter& emitter,
                const fire::FireSettings& settings, const glm::mat4& localToWorld, VkAccelerationStructureKHR tlas, uint64_t sceneVersion,
                VulkanContext& context, prof::GpuProfiler& profiler);
    void restart() { m_cleared = false; }

    const glm::uvec3& grid() const { return m_grid; }
    float cellSize() const { return m_cellSize; }
    glm::vec3 boxSize() const { return glm::vec3(m_grid) * m_cellSize; }
    const Image& scalars() const { return m_scalars; }
    const Image& velocity() const { return m_velocity; }
    uint64_t memoryBytes() const;
    float simulatedSeconds() const { return static_cast<float>(m_time); }

private:
    glm::uvec3 m_grid{0};
    float m_cellSize = 0.0f;
    Image m_velocity, m_velocityTmp, m_scalars, m_scalarsHat, m_scalarsTmp, m_curl, m_pressure, m_divergence, m_solid;
    std::array<Buffer, 2> m_uniforms;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_sets{};
    bool m_cleared = false;
    bool m_layoutsReady = false;
    double m_time = 0.0;
    uint64_t m_solidKey = 0;
};

} // namespace gfx
