#include "renderer/shadow_maps.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_markers.h"
#include "debug/gpu_profiler.h"
#include "renderer/gpu_scene.h"
#include "renderer/pipeline.h"
#include "renderer/vulkan_context.h"
#include "scene/scene.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace gfx {

namespace {

constexpr VkFormat kShadowFormat = VK_FORMAT_D16_UNORM;
const char* const kCascadeNames[kMaxShadowCascades] = {"Cascade 0", "Cascade 1", "Cascade 2", "Cascade 3"};
const glm::vec4 kLabelShadow{0.35f, 0.35f, 0.45f, 1.0f};

struct ShadowPush {
    uint32_t drawIndex;
    uint32_t cascadeIndex;
};

} // namespace

void ShadowMaps::init(VulkanContext& context, const std::filesystem::path& shaderDirectory,
                      VkPipelineLayout sceneLayout, uint32_t resolution) {
    SPZ_ASSERT(!m_context);
    m_context = &context;
    m_shaderDirectory = shaderDirectory;
    m_layout = sceneLayout;

    // Comparison sampler: hardware PCF (each tap is a bilinearly filtered 2x2 comparison).
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = VK_FILTER_LINEAR;
    info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE; // outside the map = lit
    info.compareEnable = VK_TRUE;
    info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;            // lit when receiver depth <= stored depth
    VK_CHECK(vkCreateSampler(context.device, &info, nullptr, &m_compareSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_compareSampler, "Shadow Compare Sampler");

    info.compareEnable = VK_FALSE;
    info.magFilter = info.minFilter = VK_FILTER_NEAREST;
    VK_CHECK(vkCreateSampler(context.device, &info, nullptr, &m_depthSampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, m_depthSampler, "Shadow Preview Sampler");

    createImage(resolution);
    createPipelines(sceneLayout);
}

void ShadowMaps::createPipelines(VkPipelineLayout sceneLayout) {
    VulkanContext& context = *m_context;
    VkShaderModule vert = VK_NULL_HANDLE, maskedVert = VK_NULL_HANDLE, frag = VK_NULL_HANDLE;
    try {
        vert = loadShaderModule(context, m_shaderDirectory / "shadow.vert.spv");
        maskedVert = loadShaderModule(context, m_shaderDirectory / "shadow_masked.vert.spv");
        frag = loadShaderModule(context, m_shaderDirectory / "shadow_masked.frag.spv");

        GraphicsPipelineDesc desc;
        desc.vertexShader = vert;
        desc.layout = sceneLayout;
        desc.vertexBindings = {{0, sizeof(scene::Vertex), VK_VERTEX_INPUT_RATE_VERTEX}};
        desc.vertexAttributes = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(scene::Vertex, position)},
            {3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(scene::Vertex, uv)},
        };
        // No culling: Sponza has open, single-sided walls that must still block the sun.
        desc.cullMode = VK_CULL_MODE_NONE;
        desc.depthTest = true;
        desc.depthWrite = true;
        desc.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
        desc.dynamicDepthBias = true;
        // Casters between the light and the near plane are clamped instead of clipped.
        desc.depthClamp = context.depthClampEnabled;
        desc.depthFormat = kShadowFormat;

        desc.name = "Shadow Depth Pipeline";
        m_opaquePipeline = createGraphicsPipeline(context, desc);

        // Alpha-tested casters also read the vertex colour: its alpha is part of the material alpha.
        desc.name = "Shadow Depth Pipeline (alpha tested)";
        desc.vertexShader = maskedVert;
        desc.vertexAttributes.push_back({4, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(scene::Vertex, color)});
        desc.fragmentShader = frag;
        m_maskedPipeline = createGraphicsPipeline(context, desc);
    } catch (...) {
        if (vert) vkDestroyShaderModule(context.device, vert, nullptr);
        if (maskedVert) vkDestroyShaderModule(context.device, maskedVert, nullptr);
        if (frag) vkDestroyShaderModule(context.device, frag, nullptr);
        throw;
    }
    vkDestroyShaderModule(context.device, vert, nullptr);
    vkDestroyShaderModule(context.device, maskedVert, nullptr);
    vkDestroyShaderModule(context.device, frag, nullptr);
}

void ShadowMaps::createImage(uint32_t resolution) {
    VulkanContext& context = *m_context;
    ImageDesc desc;
    desc.name = "Shadow Cascades";
    desc.width = desc.height = resolution;
    desc.format = kShadowFormat;
    desc.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                 VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    desc.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    desc.layers = kMaxShadowCascades;
    m_image = gfx::createImage(context, desc);
    for (uint32_t i = 0; i < kMaxShadowCascades; ++i)
        m_layerViews[i] = createImageView(context, m_image, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, i, 1,
                                          std::format("Shadow Cascade {} (attachment)", i));
    m_resolution = resolution;

    // The scene shader references the map even when shadows are off, so it must always be in
    // a sampleable layout. Start it out cleared to "far" (fully lit).
    context.immediateSubmit([&](VkCommandBuffer cmd) {
        imageBarrier(cmd, m_image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
        const VkClearDepthStencilValue clear{1.0f, 0};
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, kMaxShadowCascades};
        vkCmdClearDepthStencilImage(cmd, m_image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
        imageBarrier(cmd, m_image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                     VK_IMAGE_ASPECT_DEPTH_BIT);
    });
    LOG_INFO("shadows", "Shadow maps: {} cascades of {}x{} D16 ({:.0f} MiB)", kMaxShadowCascades, resolution, resolution,
             m_image.sizeBytes / (1024.0 * 1024.0));
}

void ShadowMaps::destroyImage() {
    if (!m_context) return;
    for (VkImageView& view : m_layerViews) {
        if (view) vkDestroyImageView(m_context->device, view, nullptr);
        view = VK_NULL_HANDLE;
    }
    gfx::destroyImage(*m_context, m_image);
}

bool ShadowMaps::setResolution(uint32_t resolution) {
    resolution = std::clamp(resolution, 256u, 8192u);
    if (resolution == m_resolution) return false;
    destroyImage();
    createImage(resolution);
    return true;
}

void ShadowMaps::shutdown() {
    if (!m_context) return;
    VkDevice device = m_context->device;
    destroyImage();
    for (VkPipeline* pipeline : {&m_opaquePipeline, &m_maskedPipeline}) {
        if (*pipeline) vkDestroyPipeline(device, *pipeline, nullptr);
        *pipeline = VK_NULL_HANDLE;
    }
    if (m_compareSampler) vkDestroySampler(device, m_compareSampler, nullptr);
    if (m_depthSampler) vkDestroySampler(device, m_depthSampler, nullptr);
    m_compareSampler = m_depthSampler = VK_NULL_HANDLE;
    m_context = nullptr;
}

void ShadowMaps::update(const ShadowCameraInfo& camera, const ShadowSettings& settings, const glm::vec3& towardsSun,
                        const core::AABB& sceneBounds) {
    m_cascadeCount = std::clamp(settings.cascadeCount, 1u, kMaxShadowCascades);
    const float nearZ = camera.nearZ;
    const float farZ = std::max(std::min(settings.maxDistance, camera.farZ), nearZ * 2.0f);
    const float lambda = std::clamp(settings.splitLambda, 0.0f, 1.0f);

    const glm::mat4 cameraToWorld = glm::inverse(camera.view);
    const float tanHalfFov = std::tan(camera.fovY * 0.5f);
    const glm::vec3 lightDir = glm::normalize(towardsSun);
    const glm::vec3 up = std::fabs(lightDir.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);

    float splitStart = nearZ;
    for (uint32_t i = 0; i < m_cascadeCount; ++i) {
        // Practical split scheme (Zhang et al.): blend of logarithmic and uniform splits.
        const float t = static_cast<float>(i + 1) / static_cast<float>(m_cascadeCount);
        const float logSplit = nearZ * std::pow(farZ / nearZ, t);
        const float uniformSplit = nearZ + (farZ - nearZ) * t;
        const float splitEnd = lambda * logSplit + (1.0f - lambda) * uniformSplit;

        // Corners of this slice of the camera frustum, in world space.
        glm::vec3 corners[8];
        glm::vec3 center(0.0f);
        for (int c = 0; c < 8; ++c) {
            const float z = (c & 4) ? splitEnd : splitStart;
            const float halfHeight = z * tanHalfFov;
            const float halfWidth = halfHeight * camera.aspect;
            const glm::vec3 viewSpace((c & 1) ? halfWidth : -halfWidth, (c & 2) ? halfHeight : -halfHeight, -z);
            corners[c] = glm::vec3(cameraToWorld * glm::vec4(viewSpace, 1.0f));
            center += corners[c];
        }
        center /= 8.0f;

        // A bounding sphere keeps the projection size constant while the camera rotates.
        float radius = 0.0f;
        for (const glm::vec3& corner : corners) radius = std::max(radius, glm::length(corner - center));
        radius = std::ceil(radius * 16.0f) / 16.0f;

        // Light space: looking along the light's travel direction, centred on the slice.
        const glm::mat4 lightView = glm::lookAtRH(center, center - lightDir, up);

        // Depth range: from the sun-most point of the scene (so every caster is included)
        // to the far side of the sphere (nothing beyond it receives shadows).
        float sceneMaxZ = -radius;
        for (int c = 0; c < 8; ++c) {
            const glm::vec3 p((c & 1) ? sceneBounds.max.x : sceneBounds.min.x, (c & 2) ? sceneBounds.max.y : sceneBounds.min.y,
                              (c & 4) ? sceneBounds.max.z : sceneBounds.min.z);
            sceneMaxZ = std::max(sceneMaxZ, (lightView * glm::vec4(p, 1.0f)).z);
        }
        const float zNear = std::min(-sceneMaxZ, -radius) - 0.5f;
        const float zFar = radius;
        glm::mat4 lightProj = glm::orthoRH_ZO(-radius, radius, -radius, radius, zNear, zFar);

        if (settings.stabilize) {
            // Snap the projection so world-space texel boundaries stay fixed (no shimmering).
            const glm::vec4 origin = lightProj * lightView * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            const float texelsPerUnit = static_cast<float>(m_resolution) * 0.5f;
            const glm::vec2 scaled = glm::vec2(origin) * texelsPerUnit;
            const glm::vec2 offset = (glm::round(scaled) - scaled) / texelsPerUnit;
            lightProj[3][0] += offset.x;
            lightProj[3][1] += offset.y;
        }

        ShadowCascade& cascade = m_cascades[i];
        cascade.viewProj = lightProj * lightView;
        cascade.splitNear = splitStart;
        cascade.splitFar = splitEnd;
        cascade.radius = radius;
        cascade.texelWorld = 2.0f * radius / static_cast<float>(m_resolution);
        splitStart = splitEnd;
    }
}

void ShadowMaps::record(VkCommandBuffer cmd, const GpuScene& scene, const VkDescriptorSet sets[2],
                        const ShadowSettings& settings, prof::GpuProfiler& profiler, uint32_t& drawCalls,
                        uint64_t& triangles) {
    CPU_PROFILE_SCOPE("Record Shadow Passes");
    prof::GpuZone zone(profiler, cmd, "Shadows", kLabelShadow);
    const VkPipelineStageFlags2 depthStages =
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    // Previous frame's scene pass sampled the map (write-after-read): wait for it, discard.
    imageBarrier(cmd, m_image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0, depthStages,
                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                 VK_IMAGE_ASPECT_DEPTH_BIT);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_layout, 0, 2, sets, 0, nullptr);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &scene.vertexBuffer.handle, &offset);
    vkCmdBindIndexBuffer(cmd, scene.indexBuffer.handle, 0, VK_INDEX_TYPE_UINT32);

    const VkExtent2D extent{m_resolution, m_resolution};
    const VkViewport viewport{0.0f, 0.0f, static_cast<float>(m_resolution), static_cast<float>(m_resolution), 0.0f, 1.0f};
    const VkRect2D scissor{{0, 0}, extent};

    for (uint32_t c = 0; c < m_cascadeCount; ++c) {
        // Culling against the cascade's light-space box. Its near plane reaches the sun-most
        // point of the scene, so casters outside the camera view are kept.
        m_visible.clear();
        {
            const core::Frustum frustum = core::Frustum::fromViewProjection(m_cascades[c].viewProj);
            for (const DrawItem& item : scene.opaqueDraws)
                if (!settings.cullCasters || frustum.intersects(item.bounds)) m_visible.push_back(&item);
        }

        VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        depth.imageView = m_layerViews[c];
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendering.renderArea = scissor;
        rendering.layerCount = 1;
        rendering.pDepthAttachment = &depth;

        prof::GpuZone cascadeZone(profiler, cmd, kCascadeNames[c], kLabelShadow);
        vkCmdBeginRendering(cmd, &rendering);
        vkCmdSetViewport(cmd, 0, 1, &viewport);
        vkCmdSetScissor(cmd, 0, 1, &scissor);
        vkCmdSetDepthBias(cmd, settings.depthBiasConstant, 0.0f, settings.depthBiasSlope);

        // Draws are sorted with alpha-masked materials last: switch pipeline once.
        bool masked = false;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_opaquePipeline);
        for (const DrawItem* item : m_visible) {
            if (item->alphaMasked != masked) {
                masked = item->alphaMasked;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, masked ? m_maskedPipeline : m_opaquePipeline);
            }
            const ShadowPush push{item->drawIndex, c};
            vkCmdPushConstants(cmd, m_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push),
                               &push);
            vkCmdDrawIndexed(cmd, item->indexCount, 1, item->firstIndex, item->vertexOffset, 0);
            ++drawCalls;
            triangles += item->indexCount / 3;
        }
        vkCmdEndRendering(cmd);
    }

    imageBarrier(cmd, m_image.handle, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 depthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_DEPTH_BIT);
}

} // namespace gfx
