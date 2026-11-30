// Ray tracing acceleration structures for a static scene.
//
// Instance structure (taken from the scene graph, not from the flattened draw list):
//
//   BLAS   one per glTF mesh, with one triangle geometry per primitive. The geometries read the
//          renderer's shared vertex/index buffers directly - no geometry is duplicated.
//   TLAS   one instance per scene-graph node that references a mesh, carrying that node's world
//          transform. Meshes referenced by several nodes share their BLAS.
//
// Material lookup: instanceCustomIndex holds the mesh's first primitive, so
// 'instanceCustomIndex + geometryIndex' is the scene primitive index. It indexes the geometry
// table (GpuRtGeometry) that gives hit shaders and ray queries the primitive's index/vertex
// ranges and its material.
//
// Opaque materials set VK_GEOMETRY_OPAQUE_BIT_KHR, so no any-hit shader runs and ray queries
// commit their hits without shader involvement. Alpha-masked and blended materials leave it
// clear and are resolved by the any-hit shader / the ray query candidate loop.
//
// Builds are batched through one scratch buffer, measured with GPU timestamps, and the BLASes
// are compacted afterwards. Nothing is rebuilt per frame: the scene is static.
#pragma once

#include "renderer/gpu_resources.h"

#include <vector>

namespace scene {
struct Scene;
}

namespace gfx {

class VulkanContext;
class GpuScene;

// Mirrors 'RtGeometry' in shaders/rt_scene.glsl (std430).
struct GpuRtGeometry {
    uint32_t firstIndex;   // into the scene index buffer
    uint32_t vertexOffset; // added to every index
    uint32_t material;     // index into the material buffer (0 = default material)
    uint32_t flags;        // kRtGeometry*
};
static_assert(sizeof(GpuRtGeometry) == 16);

enum GpuRtGeometryFlags : uint32_t {
    kRtGeometryAlphaMask = 1u,
    kRtGeometryAlphaBlend = 2u,
    kRtGeometryDoubleSided = 4u,
    kRtGeometryTransmissive = 8u, // mirrored by RT_GEOMETRY_TRANSMISSIVE in rt_scene.glsl
    // Bits 8-15: 1 + index of the point light whose fixture (glass, bulb) the primitive is part
    // of. Built non-opaque so the any-hit shader can let that light's shadow rays through.
    kRtGeometryFixtureShift = 8u,
};

struct AccelerationStats {
    uint32_t blasCount = 0;
    uint32_t geometryCount = 0;          // triangle geometries in all BLASes (= scene primitives used)
    uint32_t nonOpaqueGeometryCount = 0; // geometries that need any-hit handling (alpha, light fixtures)
    uint32_t fixtureGeometryCount = 0;   // of which light fixtures
    uint32_t instanceCount = 0;          // TLAS instances (scene nodes with a mesh)
    uint64_t blasTriangles = 0;          // unique triangles stored in BLASes
    uint64_t instancedTriangles = 0;     // triangles reachable through the TLAS
    uint64_t blasBytesUncompacted = 0;
    uint64_t blasBytes = 0;              // after compaction (equal to the above if not compacted)
    uint64_t tlasBytes = 0;
    uint64_t scratchBytes = 0;           // build-time only, freed afterwards
    uint64_t instanceBufferBytes = 0;
    uint64_t geometryTableBytes = 0;
    uint32_t buildBatches = 0;           // vkCmdBuildAccelerationStructuresKHR calls for the BLASes
    bool compacted = false;
    bool gpuTimingsValid = false;        // false when the queue has no timestamp support
    double blasBuildGpuMs = 0.0;         // GPU timestamps around the build commands
    double compactionGpuMs = 0.0;
    double tlasBuildGpuMs = 0.0;
    double blasBuildCpuMs = 0.0;         // wall clock: record + submit + wait
    double compactionCpuMs = 0.0;
    double tlasBuildCpuMs = 0.0;
    double totalCpuMs = 0.0;

    uint64_t residentBytes() const { return blasBytes + tlasBytes + instanceBufferBytes + geometryTableBytes; }
};

class AccelerationStructures {
public:
    // The scene's CPU geometry is not needed: only its mesh/primitive/instance description and
    // the GPU buffers. Blocks until the structures are built. The device must support ray tracing.
    // 'primitiveFixtureLight' (per scene primitive, may be empty): 1 + the point light whose
    // fixture the primitive belongs to, 0 = none.
    void build(VulkanContext& context, const scene::Scene& scene, const GpuScene& gpuScene,
               const std::vector<uint32_t>& primitiveFixtureLight = {});
    void destroy(VulkanContext& context);

    bool valid() const { return m_tlas != VK_NULL_HANDLE; }
    VkAccelerationStructureKHR tlas() const { return m_tlas; }
    const Buffer& geometryTable() const { return m_geometryTable; }
    const AccelerationStats& stats() const { return m_stats; }

private:
    std::vector<VkAccelerationStructureKHR> m_blas; // one per mesh, VK_NULL_HANDLE for empty meshes
    Buffer m_blasBuffer;                             // backing storage of every BLAS
    VkAccelerationStructureKHR m_tlas = VK_NULL_HANDLE;
    Buffer m_tlasBuffer;
    Buffer m_instanceBuffer;                         // kept: a TLAS refit would reuse it
    Buffer m_geometryTable;
    AccelerationStats m_stats;
};

} // namespace gfx
