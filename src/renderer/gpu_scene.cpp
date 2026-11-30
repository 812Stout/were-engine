#include "renderer/gpu_scene.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_markers.h"
#include "renderer/vulkan_context.h"
#include "scene/scene.h"

#include <algorithm>
#include <chrono>

namespace gfx {

namespace {

using Clock = std::chrono::steady_clock;

VkSamplerAddressMode toAddressMode(scene::WrapMode mode) {
    switch (mode) {
    case scene::WrapMode::ClampToEdge: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case scene::WrapMode::MirroredRepeat: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

VkSampler createSampler(VulkanContext& context, const scene::SamplerDesc& desc) {
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = desc.nearestMag ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.addressModeU = toAddressMode(desc.wrapU);
    info.addressModeV = toAddressMode(desc.wrapV);
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    info.maxLod = VK_LOD_CLAMP_NONE;
    if (context.anisotropyEnabled) {
        info.anisotropyEnable = VK_TRUE;
        info.maxAnisotropy = std::min(16.0f, context.properties.limits.maxSamplerAnisotropy);
    }
    VkSampler sampler = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSampler(context.device, &info, nullptr, &sampler));
    dbg::setObjectName(VK_OBJECT_TYPE_SAMPLER, sampler, "Scene Sampler");
    return sampler;
}

VkFormat toVkFormat(const scene::Image& image) {
    switch (image.format) {
    case scene::TextureFormat::BC7: return image.srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
    case scene::TextureFormat::BC5: return VK_FORMAT_BC5_UNORM_BLOCK;
    case scene::TextureFormat::BC1: return image.srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case scene::TextureFormat::BC3: return image.srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
    default: return image.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    }
}

} // namespace

void GpuScene::create(VulkanContext& context, const scene::Scene& scene) {
    SPZ_ASSERT(!valid());
    CPU_PROFILE_SCOPE("Create GPU Scene");
    const auto start = Clock::now();

    // --- geometry ---------------------------------------------------------------------------
    {
        CPU_PROFILE_SCOPE("Upload Geometry");
        VkBufferUsageFlags extraUsage = 0;
        if (context.bufferDeviceAddressEnabled) extraUsage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        // Ray tracing reads the same buffers: as BLAS build input, and from hit shaders / ray
        // queries (interpolating UVs and normals) as storage buffers. Nothing is duplicated.
        if (context.rayTracingEnabled)
            extraUsage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const VkDeviceSize vertexBytes = scene.vertices.size() * sizeof(scene::Vertex);
        const VkDeviceSize indexBytes = scene.indices.size() * sizeof(uint32_t);
        vertexBuffer = createBufferWithData(context, scene.vertices.data(), vertexBytes,
                                            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | extraUsage, "Scene Vertex Buffer");
        indexBuffer = createBufferWithData(context, scene.indices.data(), indexBytes,
                                           VK_BUFFER_USAGE_INDEX_BUFFER_BIT | extraUsage, "Scene Index Buffer");
        geometryBytes = vertexBytes + indexBytes;
    }

    createTexturesAndMaterials(context, scene);

    // --- draws ------------------------------------------------------------------------------
    std::vector<GpuDrawData> drawData(scene.instances.size());
    for (size_t i = 0; i < scene.instances.size(); ++i) {
        const scene::Instance& inst = scene.instances[i];
        const scene::Primitive& prim = scene.primitives[inst.primitive];
        const scene::Material* material = prim.material >= 0 ? &scene.materials[prim.material] : nullptr;

        GpuDrawData& data = drawData[i];
        data.model = inst.world;
        data.normalMatrix = glm::mat4(glm::transpose(glm::inverse(glm::mat3(inst.world))));
        data.material = static_cast<uint32_t>(prim.material + 1);
        data.pad[0] = data.pad[1] = data.pad[2] = 0;

        DrawItem item;
        item.firstIndex = prim.firstIndex;
        item.indexCount = prim.indexCount;
        item.vertexOffset = static_cast<int32_t>(prim.vertexOffset);
        item.drawIndex = static_cast<uint32_t>(i);
        item.bounds = inst.worldBounds;
        item.doubleSided = material && material->doubleSided;
        item.flipWinding = inst.flipWinding;
        item.alphaMasked = material && material->alphaMode == scene::AlphaMode::Mask;
        triangleCount += prim.indexCount / 3;

        // Transmissive surfaces are blended in the rasterizer (an approximation: the path tracer
        // refracts and filters light through them).
        if (material && (material->alphaMode == scene::AlphaMode::Blend || material->transmission > 0.0f))
            blendDraws.push_back(item);
        else
            opaqueDraws.push_back(item);
    }
    // Group draws that share rasterizer state so the dynamic state rarely changes.
    std::stable_sort(opaqueDraws.begin(), opaqueDraws.end(), [](const DrawItem& a, const DrawItem& b) {
        const int ka = (a.alphaMasked ? 4 : 0) + (a.doubleSided ? 2 : 0) + (a.flipWinding ? 1 : 0);
        const int kb = (b.alphaMasked ? 4 : 0) + (b.doubleSided ? 2 : 0) + (b.flipWinding ? 1 : 0);
        return ka < kb;
    });
    drawBuffer = createBufferWithData(context, drawData.data(), drawData.size() * sizeof(GpuDrawData),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "Scene Draw Data Buffer");

    meshCount = static_cast<uint32_t>(scene.meshes.size());
    primitiveCount = static_cast<uint32_t>(scene.primitives.size());
    materialCount = static_cast<uint32_t>(scene.materials.size());

    const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
    LOG_INFO("gpu", "Scene uploaded in {:.2f} s: {:.0f} MiB geometry, {} opaque + {} blended draws", seconds,
             geometryBytes / (1024.0 * 1024.0), opaqueDraws.size(), blendDraws.size());
}

void GpuScene::createTexturesAndMaterials(VulkanContext& context, const scene::Scene& scene) {
    CPU_PROFILE_SCOPE("Upload Textures");
    const auto start = Clock::now();

    // --- textures ---------------------------------------------------------------------------
    // Slots 0 and 1 are 1x1 defaults; the scene's images follow in one batched upload.
    static const uint8_t white[4] = {255, 255, 255, 255};
    static const uint8_t flatNormal[4] = {128, 128, 255, 255};
    std::vector<TextureUpload> uploads;
    uploads.push_back({"Default White Texture", VK_FORMAT_R8G8B8A8_UNORM, white, {{1, 1, 0, 4}}});
    uploads.push_back({"Default Normal Texture", VK_FORMAT_R8G8B8A8_UNORM, flatNormal, {{1, 1, 0, 4}}});

    // Scene image index -> index into 'images', or -1 when the image is unused / failed to load.
    std::vector<int> imageToGpu(scene.images.size(), -1);
    textureCount = compressedTextureCount = maxTextureDimension = 0;
    for (size_t i = 0; i < scene.images.size(); ++i) {
        const scene::Image& src = scene.images[i];
        if (!src.loaded || src.data.empty() || src.mips.empty()) continue;
        TextureUpload upload;
        upload.name = src.name;
        upload.format = toVkFormat(src);
        upload.data = src.data.data();
        for (const scene::MipLevel& mip : src.mips) upload.mips.push_back({mip.width, mip.height, mip.offset, mip.size});
        imageToGpu[i] = static_cast<int>(uploads.size());
        uploads.push_back(std::move(upload));
        ++textureCount;
        if (src.format != scene::TextureFormat::RGBA8) ++compressedTextureCount;
        maxTextureDimension = std::max({maxTextureDimension, src.width, src.height});
    }
    images = createTexturesBatched(context, uploads);
    textureBytes = 0;
    for (size_t i = kTextureSlotFirstScene; i < images.size(); ++i) textureBytes += images[i].sizeBytes;

    // One combined image sampler per scene texture; samplers are shared between textures and
    // survive texture reloads.
    if (samplers.empty()) {
        m_samplerDescs.push_back(scene::SamplerDesc{});
        samplers.push_back(createSampler(context, scene::SamplerDesc{}));
    }
    std::vector<scene::SamplerDesc>& samplerDescs = m_samplerDescs;
    const auto samplerFor = [&](const scene::SamplerDesc& desc) {
        for (size_t i = 0; i < samplerDescs.size(); ++i)
            if (samplerDescs[i] == desc) return samplers[i];
        samplerDescs.push_back(desc);
        samplers.push_back(createSampler(context, desc));
        return samplers.back();
    };
    const VkSampler defaultSampler = samplers[0];

    textureDescriptors.assign(kTextureSlotFirstScene + scene.textures.size(), VkDescriptorImageInfo{});
    textureDescriptors[kTextureSlotWhite] = {defaultSampler, images[0].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    textureDescriptors[kTextureSlotFlatNormal] = {defaultSampler, images[1].view,
                                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    std::vector<bool> textureValid(scene.textures.size(), false);
    for (size_t i = 0; i < scene.textures.size(); ++i) {
        const scene::Texture& texture = scene.textures[i];
        const int gpuImage = texture.image >= 0 ? imageToGpu[texture.image] : -1;
        textureValid[i] = gpuImage >= 0;
        // Slots of missing textures still get a valid descriptor (white).
        textureDescriptors[kTextureSlotFirstScene + i] = {samplerFor(texture.sampler),
                                                          images[gpuImage >= 0 ? gpuImage : 0].view,
                                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }

    // --- materials --------------------------------------------------------------------------
    const auto slotFor = [&](int texture, uint32_t fallback) {
        if (texture < 0 || !textureValid[texture]) return fallback;
        return kTextureSlotFirstScene + static_cast<uint32_t>(texture);
    };

    // Slot 0 of the material buffer is a neutral default for primitives without a material.
    std::vector<GpuMaterial>& materials = gpuMaterials; // the member keeps the CPU copy
    materials.assign(scene.materials.size() + 1, GpuMaterial{});
    {
        GpuMaterial& def = materials[0];
        def = {};
        def.baseColorFactor = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        def.alphaCutoff = 0.5f;
        def.metallicFactor = 0.0f;
        def.roughnessFactor = 0.8f;
        def.normalScale = 1.0f;
        def.occlusionStrength = 1.0f;
        def.baseColorTexture = kTextureSlotWhite;
        def.normalTexture = kTextureSlotFlatNormal;
        def.metallicRoughnessTexture = kTextureSlotWhite;
        def.emissiveTexture = kTextureSlotWhite;
        def.occlusionTexture = kTextureSlotWhite;
        def.heightTexture = kTextureSlotWhite;
    }
    heightMappedMaterialCount = 0;
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        const scene::Material& src = scene.materials[i];
        GpuMaterial& dst = materials[i + 1];
        dst = {};
        dst.baseColorFactor = src.baseColorFactor;
        dst.emissiveFactor = src.emissiveFactor * src.emissiveStrength;
        dst.alphaCutoff = src.alphaCutoff;
        dst.metallicFactor = src.metallicFactor;
        dst.roughnessFactor = src.roughnessFactor;
        dst.normalScale = src.normalScale;
        dst.occlusionStrength = src.occlusionStrength;
        dst.baseColorTexture = slotFor(src.baseColorTexture, kTextureSlotWhite);
        dst.normalTexture = slotFor(src.normalTexture, kTextureSlotFlatNormal);
        dst.metallicRoughnessTexture = slotFor(src.metallicRoughnessTexture, kTextureSlotWhite);
        dst.emissiveTexture = slotFor(src.emissiveTexture, kTextureSlotWhite);
        dst.occlusionTexture = slotFor(src.occlusionTexture, kTextureSlotWhite);
        if (src.alphaMode == scene::AlphaMode::Mask) dst.flags |= kMaterialAlphaMask;
        if (src.alphaMode == scene::AlphaMode::Blend) dst.flags |= kMaterialAlphaBlend;
        if (dst.normalTexture != kTextureSlotFlatNormal) dst.flags |= kMaterialHasNormalMap;
        if (dst.occlusionTexture != kTextureSlotWhite) dst.flags |= kMaterialHasOcclusionMap;
        if (dst.emissiveTexture != kTextureSlotWhite) dst.flags |= kMaterialHasEmissiveMap;
        dst.transmission = glm::vec4(src.transmission, src.ior, src.thinWalled ? 0.0f : std::max(src.thickness, 1e-3f),
                                     src.attenuationDistance);
        dst.attenuation = glm::vec4(src.attenuationColor, 0.0f);
        if (src.transmission > 0.0f) dst.flags |= kMaterialTransmissive;
        if (src.thinWalled) dst.flags |= kMaterialThinWalled;
        // Height maps: only explicit assignments reach this point (see scene::Material).
        dst.heightTexture = slotFor(src.heightTexture, kTextureSlotWhite);
        if (dst.heightTexture != kTextureSlotWhite) {
            dst.flags |= kMaterialHasHeightMap;
            dst.heightScale = src.heightScale / std::max(src.uvWorldScale, 1e-4f);
            ++heightMappedMaterialCount;
            const scene::SamplerDesc& sampler = scene.textures[src.heightTexture].sampler;
            if (sampler.wrapU == scene::WrapMode::ClampToEdge || sampler.wrapV == scene::WrapMode::ClampToEdge)
                dst.flags |= kMaterialUvClamp;
        }
    }
    destroyBuffer(context, materialBuffer);
    materialBuffer = createBufferWithData(context, materials.data(), materials.size() * sizeof(GpuMaterial),
                                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "Scene Material Buffer");

    textureUploadSeconds = std::chrono::duration<double>(Clock::now() - start).count();
    LOG_INFO("gpu", "Textures uploaded in {:.2f} s: {} textures ({} block compressed, up to {} px), {:.0f} MiB of VRAM",
             textureUploadSeconds, textureCount, compressedTextureCount, maxTextureDimension,
             textureBytes / (1024.0 * 1024.0));
}

void GpuScene::destroyTextures(VulkanContext& context) {
    for (Image& image : images) destroyImage(context, image);
    images.clear();
    textureDescriptors.clear();
}

void GpuScene::recreateTextures(VulkanContext& context, const scene::Scene& scene) {
    SPZ_ASSERT(valid());
    destroyTextures(context);
    createTexturesAndMaterials(context, scene);
}

void GpuScene::destroy(VulkanContext& context) {
    destroyTextures(context);
    for (VkSampler sampler : samplers) vkDestroySampler(context.device, sampler, nullptr);
    samplers.clear();
    m_samplerDescs.clear();
    opaqueDraws.clear();
    blendDraws.clear();
    destroyBuffer(context, vertexBuffer);
    destroyBuffer(context, indexBuffer);
    destroyBuffer(context, materialBuffer);
    destroyBuffer(context, drawBuffer);
    meshCount = primitiveCount = materialCount = textureCount = compressedTextureCount = 0;
    triangleCount = textureBytes = geometryBytes = 0;
}

} // namespace gfx
