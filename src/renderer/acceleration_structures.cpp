#include "renderer/acceleration_structures.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_markers.h"
#include "renderer/gpu_scene.h"
#include "renderer/vulkan_context.h"
#include "scene/scene.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace gfx {

namespace {

using Clock = std::chrono::steady_clock;

double millisecondsSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr VkDeviceSize kAccelerationStructureAlignment = 256; // required offset alignment in a buffer
// Upper bound for the scratch memory of one build batch. A single BLAS that needs more than
// this still builds (in a batch of its own).
constexpr VkDeviceSize kScratchBudget = 64ull << 20;
// Compaction is only worth a second copy pass if it frees a meaningful amount of memory.
constexpr double kMinCompactionSaving = 0.05;

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// A scratch buffer whose usable range starts at an address with the required alignment.
struct Scratch {
    Buffer buffer;
    VkDeviceAddress address = 0; // aligned
    VkDeviceSize size = 0;       // usable bytes from 'address'
};

Scratch createScratch(VulkanContext& context, VkDeviceSize size) {
    const VkDeviceSize alignment = context.accelerationScratchAlignment;
    Scratch scratch;
    scratch.buffer = createBuffer(context, size + alignment,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                  BufferMemory::GpuOnly, "Acceleration Structure Scratch");
    scratch.address = alignUp(bufferDeviceAddress(context, scratch.buffer), alignment);
    scratch.size = size;
    return scratch;
}

VkAccelerationStructureKHR createAccelerationStructure(VulkanContext& context, const Buffer& buffer,
                                                       VkDeviceSize offset, VkDeviceSize size,
                                                       VkAccelerationStructureTypeKHR type, const std::string& name) {
    VkAccelerationStructureCreateInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    info.buffer = buffer.handle;
    info.offset = offset;
    info.size = size;
    info.type = type;
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VK_CHECK(vkCreateAccelerationStructureKHR(context.device, &info, nullptr, &handle));
    dbg::setObjectName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, handle, name);
    return handle;
}

// Everything needed to build one mesh's BLAS.
struct MeshBuild {
    uint32_t mesh = 0;
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    VkDeviceSize offset = 0; // in the uncompacted BLAS buffer
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
};

constexpr VkBuildAccelerationStructureFlagsKHR kBlasFlags =
    VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;

VkAccelerationStructureBuildGeometryInfoKHR blasBuildInfo(const MeshBuild& build) {
    VkAccelerationStructureBuildGeometryInfoKHR info{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = kBlasFlags;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = static_cast<uint32_t>(build.geometries.size());
    info.pGeometries = build.geometries.data();
    return info;
}

void buildBarrier(VkCommandBuffer cmd) {
    // Later commands read what the builds wrote (and reuse the scratch memory).
    VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

VkTransformMatrixKHR toTransform(const glm::mat4& m) {
    // glm is column-major; VkTransformMatrixKHR is a row-major 3x4.
    VkTransformMatrixKHR out{};
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 4; ++column) out.matrix[row][column] = m[column][row];
    return out;
}

} // namespace

void AccelerationStructures::build(VulkanContext& context, const scene::Scene& scene, const GpuScene& gpuScene,
                                   const std::vector<uint32_t>& primitiveFixtureLight) {
    SPZ_ASSERT(context.rayTracingEnabled);
    SPZ_ASSERT(!valid());
    CPU_PROFILE_SCOPE("Build Acceleration Structures");
    const Clock::time_point totalStart = Clock::now();
    VkDevice device = context.device;
    m_stats = {};

    VkQueryPool timestampPool = VK_NULL_HANDLE;
    VkQueryPool compactionPool = VK_NULL_HANDLE;
    Scratch scratch;
    Buffer uncompactedBuffer;
    std::vector<MeshBuild> builds;

    const auto cleanupTemporaries = [&] {
        if (timestampPool) vkDestroyQueryPool(device, timestampPool, nullptr);
        if (compactionPool) vkDestroyQueryPool(device, compactionPool, nullptr);
        timestampPool = compactionPool = VK_NULL_HANDLE;
        destroyBuffer(context, scratch.buffer);
        // Uncompacted structures that were replaced (or never adopted).
        for (MeshBuild& build : builds)
            if (build.handle) vkDestroyAccelerationStructureKHR(device, build.handle, nullptr);
        builds.clear();
        destroyBuffer(context, uncompactedBuffer);
    };

    try {
        const VkDeviceAddress vertexAddress = bufferDeviceAddress(context, gpuScene.vertexBuffer);
        const VkDeviceAddress indexAddress = bufferDeviceAddress(context, gpuScene.indexBuffer);

        // --- geometry table: one entry per scene primitive -----------------------------------
        std::vector<GpuRtGeometry> table(std::max<size_t>(scene.primitives.size(), 1));
        for (size_t i = 0; i < scene.primitives.size(); ++i) {
            const scene::Primitive& prim = scene.primitives[i];
            const scene::Material* material = prim.material >= 0 ? &scene.materials[prim.material] : nullptr;
            GpuRtGeometry& entry = table[i];
            entry.firstIndex = prim.firstIndex;
            entry.vertexOffset = prim.vertexOffset;
            entry.material = static_cast<uint32_t>(prim.material + 1);
            entry.flags = 0;
            if (material && material->alphaMode == scene::AlphaMode::Mask) entry.flags |= kRtGeometryAlphaMask;
            if (material && material->alphaMode == scene::AlphaMode::Blend) entry.flags |= kRtGeometryAlphaBlend;
            if (material && material->doubleSided) entry.flags |= kRtGeometryDoubleSided;
            if (material && material->transmission > 0.0f) entry.flags |= kRtGeometryTransmissive;
            if (i < primitiveFixtureLight.size() && primitiveFixtureLight[i] != 0)
                entry.flags |= std::min(primitiveFixtureLight[i], 255u) << kRtGeometryFixtureShift;
        }
        m_geometryTable = createBufferWithData(context, table.data(), table.size() * sizeof(GpuRtGeometry),
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "RT Geometry Table");
        m_stats.geometryTableBytes = m_geometryTable.size;

        // --- BLAS inputs: one per mesh, one geometry per primitive ---------------------------
        builds.reserve(scene.meshes.size());
        VkDeviceSize uncompactedSize = 0;
        VkDeviceSize maxScratch = 0;
        for (uint32_t meshIndex = 0; meshIndex < scene.meshes.size(); ++meshIndex) {
            const scene::Mesh& mesh = scene.meshes[meshIndex];
            if (mesh.primitiveCount == 0) continue;

            MeshBuild build;
            build.mesh = meshIndex;
            std::vector<uint32_t> triangleCounts;
            for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
                const uint32_t primitiveIndex = mesh.firstPrimitive + p;
                const scene::Primitive& prim = scene.primitives[primitiveIndex];
                const uint32_t flags = table[primitiveIndex].flags;
                const bool fixture = (flags >> kRtGeometryFixtureShift) != 0;
                // Transmissive geometry runs the any-hit shader: shadow rays pass thin glass, filtered.
                const bool opaque = (flags & (kRtGeometryAlphaMask | kRtGeometryAlphaBlend | kRtGeometryTransmissive)) == 0 && !fixture;
                if (fixture) ++m_stats.fixtureGeometryCount;

                VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                // Non-opaque geometry reports each candidate exactly once to the any-hit shader.
                geometry.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
                VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
                triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT; // position is the first vertex attribute
                triangles.vertexData.deviceAddress = vertexAddress + prim.vertexOffset * sizeof(scene::Vertex);
                triangles.vertexStride = sizeof(scene::Vertex);
                triangles.maxVertex = prim.vertexCount > 0 ? prim.vertexCount - 1 : 0;
                triangles.indexType = VK_INDEX_TYPE_UINT32;
                triangles.indexData.deviceAddress = indexAddress + prim.firstIndex * sizeof(uint32_t);
                build.geometries.push_back(geometry);

                VkAccelerationStructureBuildRangeInfoKHR range{};
                range.primitiveCount = prim.indexCount / 3;
                build.ranges.push_back(range);
                triangleCounts.push_back(range.primitiveCount);

                m_stats.blasTriangles += range.primitiveCount;
                ++m_stats.geometryCount;
                if (!opaque) ++m_stats.nonOpaqueGeometryCount;
            }

            const VkAccelerationStructureBuildGeometryInfoKHR info = blasBuildInfo(build);
            vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                                    triangleCounts.data(), &build.sizes);
            build.offset = uncompactedSize;
            uncompactedSize += alignUp(build.sizes.accelerationStructureSize, kAccelerationStructureAlignment);
            maxScratch = std::max(maxScratch, build.sizes.buildScratchSize);
            builds.push_back(std::move(build));
        }
        if (builds.empty()) SPZ_FATAL("The scene has no geometry to build acceleration structures from");
        m_stats.blasCount = static_cast<uint32_t>(builds.size());
        m_stats.blasBytesUncompacted = uncompactedSize;

        // --- query pools ---------------------------------------------------------------------
        const bool timestamps = context.timestampValidBits > 0 && context.properties.limits.timestampPeriod > 0.0f;
        if (timestamps) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = 6;
            VK_CHECK(vkCreateQueryPool(device, &info, nullptr, &timestampPool));
        }
        {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
            info.queryCount = m_stats.blasCount;
            VK_CHECK(vkCreateQueryPool(device, &info, nullptr, &compactionPool));
        }
        const auto writeTimestamp = [&](VkCommandBuffer cmd, uint32_t query) {
            if (timestampPool) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timestampPool, query);
        };

        // --- build every BLAS ----------------------------------------------------------------
        uncompactedBuffer = createBuffer(context, uncompactedSize,
                                         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                         BufferMemory::GpuOnly, "BLAS Storage (uncompacted)");
        for (MeshBuild& build : builds)
            build.handle = createAccelerationStructure(context, uncompactedBuffer, build.offset,
                                                       build.sizes.accelerationStructureSize,
                                                       VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                                       std::format("BLAS '{}' (uncompacted)", scene.meshes[build.mesh].name));

        const VkDeviceSize scratchAlignment = context.accelerationScratchAlignment;
        VkDeviceSize totalScratch = 0;
        for (const MeshBuild& build : builds) totalScratch += alignUp(build.sizes.buildScratchSize, scratchAlignment);
        scratch = createScratch(context, std::min(totalScratch, std::max(alignUp(maxScratch, scratchAlignment), kScratchBudget)));
        m_stats.scratchBytes = scratch.buffer.size;

        Clock::time_point start = Clock::now();
        {
            CPU_PROFILE_SCOPE("Build BLAS");
            context.immediateSubmit([&](VkCommandBuffer cmd) {
                dbg::ScopedLabel label(cmd, "Build BLAS");
                if (timestampPool) vkCmdResetQueryPool(cmd, timestampPool, 0, 6);
                vkCmdResetQueryPool(cmd, compactionPool, 0, m_stats.blasCount);
                writeTimestamp(cmd, 0);

                // Builds that fit into the scratch buffer together go into one command; each
                // gets its own scratch range. The scratch buffer is reused between batches.
                std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
                std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
                VkDeviceSize scratchUsed = 0;
                const auto flush = [&] {
                    if (infos.empty()) return;
                    vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(infos.size()), infos.data(),
                                                        ranges.data());
                    buildBarrier(cmd);
                    ++m_stats.buildBatches;
                    infos.clear();
                    ranges.clear();
                    scratchUsed = 0;
                };
                for (const MeshBuild& build : builds) {
                    const VkDeviceSize needed = alignUp(build.sizes.buildScratchSize, scratchAlignment);
                    if (scratchUsed + needed > scratch.size) flush();
                    VkAccelerationStructureBuildGeometryInfoKHR info = blasBuildInfo(build);
                    info.dstAccelerationStructure = build.handle;
                    info.scratchData.deviceAddress = scratch.address + scratchUsed;
                    scratchUsed += needed;
                    infos.push_back(info);
                    ranges.push_back(build.ranges.data());
                }
                flush();
                writeTimestamp(cmd, 1);

                std::vector<VkAccelerationStructureKHR> handles;
                for (const MeshBuild& build : builds) handles.push_back(build.handle);
                vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, static_cast<uint32_t>(handles.size()), handles.data(),
                                                              VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                              compactionPool, 0);
            });
        }
        m_stats.blasBuildCpuMs = millisecondsSince(start);

        // --- compaction ----------------------------------------------------------------------
        std::vector<VkDeviceSize> compactedSizes(m_stats.blasCount, 0);
        VK_CHECK(vkGetQueryPoolResults(device, compactionPool, 0, m_stats.blasCount,
                                       compactedSizes.size() * sizeof(VkDeviceSize), compactedSizes.data(),
                                       sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        VkDeviceSize compactedTotal = 0;
        for (const VkDeviceSize size : compactedSizes) compactedTotal += alignUp(size, kAccelerationStructureAlignment);
        const double saving = 1.0 - static_cast<double>(compactedTotal) / static_cast<double>(uncompactedSize);

        m_blas.assign(scene.meshes.size(), VK_NULL_HANDLE);
        if (saving >= kMinCompactionSaving) {
            CPU_PROFILE_SCOPE("Compact BLAS");
            start = Clock::now();
            m_blasBuffer = createBuffer(context, compactedTotal,
                                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                        BufferMemory::GpuOnly, "BLAS Storage");
            VkDeviceSize offset = 0;
            for (size_t i = 0; i < builds.size(); ++i) {
                m_blas[builds[i].mesh] =
                    createAccelerationStructure(context, m_blasBuffer, offset, compactedSizes[i],
                                                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                                std::format("BLAS '{}'", scene.meshes[builds[i].mesh].name));
                offset += alignUp(compactedSizes[i], kAccelerationStructureAlignment);
            }
            context.immediateSubmit([&](VkCommandBuffer cmd) {
                dbg::ScopedLabel label(cmd, "Compact BLAS");
                writeTimestamp(cmd, 2);
                for (const MeshBuild& build : builds) {
                    VkCopyAccelerationStructureInfoKHR copy{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                    copy.src = build.handle;
                    copy.dst = m_blas[build.mesh];
                    copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                    vkCmdCopyAccelerationStructureKHR(cmd, &copy);
                }
                writeTimestamp(cmd, 3);
            });
            m_stats.compactionCpuMs = millisecondsSince(start);
            m_stats.compacted = true;
            m_stats.blasBytes = compactedTotal;
            // The uncompacted structures and their buffer are released in cleanupTemporaries().
        } else {
            // Not worth it: adopt the structures as built.
            for (MeshBuild& build : builds) {
                m_blas[build.mesh] = build.handle;
                build.handle = VK_NULL_HANDLE;
            }
            m_blasBuffer = uncompactedBuffer;
            uncompactedBuffer = {};
            m_stats.blasBytes = uncompactedSize;
        }

        // --- TLAS: one instance per scene node with a mesh -----------------------------------
        std::vector<VkAccelerationStructureInstanceKHR> instances;
        instances.reserve(scene.meshInstances.size());
        for (const scene::MeshInstance& node : scene.meshInstances) {
            const VkAccelerationStructureKHR blas = m_blas[node.mesh];
            if (!blas) continue;
            const scene::Mesh& mesh = scene.meshes[node.mesh];
            SPZ_ASSERT(mesh.firstPrimitive < (1u << 24));

            VkAccelerationStructureDeviceAddressInfoKHR addressInfo{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            addressInfo.accelerationStructure = blas;

            VkAccelerationStructureInstanceKHR instance{};
            instance.transform = toTransform(node.world);
            instance.instanceCustomIndex = mesh.firstPrimitive; // + geometry index = scene primitive
            instance.mask = 0xFF;
            instance.instanceShaderBindingTableRecordOffset = 0;
            // Shading decides about sidedness (most of Sponza is single sided but closed), and
            // mirrored node transforms must not turn surfaces invisible to rays.
            instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            instance.accelerationStructureReference = vkGetAccelerationStructureDeviceAddressKHR(device, &addressInfo);
            instances.push_back(instance);

            for (uint32_t p = 0; p < mesh.primitiveCount; ++p)
                m_stats.instancedTriangles += scene.primitives[mesh.firstPrimitive + p].indexCount / 3;
        }
        if (instances.empty()) SPZ_FATAL("The scene graph places no mesh in the world");
        m_stats.instanceCount = static_cast<uint32_t>(instances.size());

        start = Clock::now();
        {
            CPU_PROFILE_SCOPE("Build TLAS");
            m_instanceBuffer = createBufferWithData(context, instances.data(),
                                                    instances.size() * sizeof(VkAccelerationStructureInstanceKHR),
                                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                                    "TLAS Instances");
            m_stats.instanceBufferBytes = m_instanceBuffer.size;

            VkAccelerationStructureGeometryKHR geometry{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
            geometry.geometry.instances.arrayOfPointers = VK_FALSE;
            geometry.geometry.instances.data.deviceAddress = bufferDeviceAddress(context, m_instanceBuffer);

            VkAccelerationStructureBuildGeometryInfoKHR info{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
            info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.geometryCount = 1;
            info.pGeometries = &geometry;

            VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
            vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                                    &m_stats.instanceCount, &sizes);
            m_tlasBuffer = createBuffer(context, sizes.accelerationStructureSize,
                                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                        BufferMemory::GpuOnly, "TLAS Storage");
            m_tlas = createAccelerationStructure(context, m_tlasBuffer, 0, sizes.accelerationStructureSize,
                                                 VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, "Scene TLAS");
            m_stats.tlasBytes = sizes.accelerationStructureSize;

            // The BLAS builds have completed (immediateSubmit waits), so their scratch memory is free.
            if (sizes.buildScratchSize > scratch.size) {
                destroyBuffer(context, scratch.buffer);
                scratch = createScratch(context, sizes.buildScratchSize);
                m_stats.scratchBytes = std::max<uint64_t>(m_stats.scratchBytes, scratch.buffer.size);
            }
            info.dstAccelerationStructure = m_tlas;
            info.scratchData.deviceAddress = scratch.address;

            VkAccelerationStructureBuildRangeInfoKHR range{};
            range.primitiveCount = m_stats.instanceCount;
            const VkAccelerationStructureBuildRangeInfoKHR* rangePtr = &range;
            context.immediateSubmit([&](VkCommandBuffer cmd) {
                dbg::ScopedLabel label(cmd, "Build TLAS");
                writeTimestamp(cmd, 4);
                vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &rangePtr);
                writeTimestamp(cmd, 5);
            });
        }
        m_stats.tlasBuildCpuMs = millisecondsSince(start);

        // --- GPU timings ---------------------------------------------------------------------
        if (timestampPool) {
            uint64_t ticks[6] = {};
            const uint32_t count = m_stats.compacted ? 6u : 2u;
            VkResult result = vkGetQueryPoolResults(device, timestampPool, 0, count, count * sizeof(uint64_t), ticks,
                                                    sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            if (result == VK_SUCCESS && !m_stats.compacted) {
                // Queries 2 and 3 were never written; read the TLAS pair separately.
                result = vkGetQueryPoolResults(device, timestampPool, 4, 2, 2 * sizeof(uint64_t), ticks + 4,
                                               sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
            if (result == VK_SUCCESS) {
                const uint64_t mask = context.timestampValidBits >= 64 ? ~0ull : ((1ull << context.timestampValidBits) - 1);
                const double nsPerTick = static_cast<double>(context.properties.limits.timestampPeriod);
                const auto elapsedMs = [&](int begin, int end) {
                    return static_cast<double>((ticks[end] - ticks[begin]) & mask) * nsPerTick * 1e-6;
                };
                m_stats.blasBuildGpuMs = elapsedMs(0, 1);
                m_stats.compactionGpuMs = m_stats.compacted ? elapsedMs(2, 3) : 0.0;
                m_stats.tlasBuildGpuMs = elapsedMs(4, 5);
                m_stats.gpuTimingsValid = true;
            }
        }
    } catch (...) {
        cleanupTemporaries();
        destroy(context);
        throw;
    }
    cleanupTemporaries();
    m_stats.totalCpuMs = millisecondsSince(totalStart);

    const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
    LOG_INFO("rt", "Acceleration structures: {} BLAS ({} geometries, {} non-opaque, {:.2f}M triangles) in {} build "
             "batches; TLAS with {} instances ({:.2f}M triangles)",
             m_stats.blasCount, m_stats.geometryCount, m_stats.nonOpaqueGeometryCount, m_stats.blasTriangles / 1e6,
             m_stats.buildBatches, m_stats.instanceCount, m_stats.instancedTriangles / 1e6);
    LOG_INFO("rt", "Acceleration structure memory: BLAS {:.1f} MiB{}, TLAS {:.2f} MiB, instances + geometry table "
             "{:.1f} KiB, build scratch {:.1f} MiB (freed)",
             mib(m_stats.blasBytes),
             m_stats.compacted ? std::format(" (compacted from {:.1f} MiB, {:.0f}% saved)", mib(m_stats.blasBytesUncompacted),
                                             100.0 * (1.0 - static_cast<double>(m_stats.blasBytes) /
                                                                static_cast<double>(m_stats.blasBytesUncompacted)))
                               : std::string(" (compaction skipped: saving too small)"),
             mib(m_stats.tlasBytes), (m_stats.instanceBufferBytes + m_stats.geometryTableBytes) / 1024.0,
             mib(m_stats.scratchBytes));
    if (m_stats.gpuTimingsValid)
        LOG_INFO("rt", "Acceleration structure build (GPU timestamps): BLAS {:.2f} ms, compaction {:.2f} ms, TLAS {:.3f} ms; "
                 "wall clock incl. submission: BLAS {:.1f} ms, compaction {:.1f} ms, TLAS {:.1f} ms, total {:.1f} ms",
                 m_stats.blasBuildGpuMs, m_stats.compactionGpuMs, m_stats.tlasBuildGpuMs, m_stats.blasBuildCpuMs,
                 m_stats.compactionCpuMs, m_stats.tlasBuildCpuMs, m_stats.totalCpuMs);
    else
        LOG_INFO("rt", "Acceleration structure build (wall clock, no GPU timestamps): BLAS {:.1f} ms, compaction {:.1f} ms, "
                 "TLAS {:.1f} ms, total {:.1f} ms",
                 m_stats.blasBuildCpuMs, m_stats.compactionCpuMs, m_stats.tlasBuildCpuMs, m_stats.totalCpuMs);
}

void AccelerationStructures::destroy(VulkanContext& context) {
    VkDevice device = context.device;
    if (m_tlas) vkDestroyAccelerationStructureKHR(device, m_tlas, nullptr);
    m_tlas = VK_NULL_HANDLE;
    for (VkAccelerationStructureKHR blas : m_blas)
        if (blas) vkDestroyAccelerationStructureKHR(device, blas, nullptr);
    m_blas.clear();
    destroyBuffer(context, m_blasBuffer);
    destroyBuffer(context, m_tlasBuffer);
    destroyBuffer(context, m_instanceBuffer);
    destroyBuffer(context, m_geometryTable);
}

} // namespace gfx
