#include "renderer/gpu_resources.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gfx {

uint32_t mipLevelCount(uint32_t width, uint32_t height) {
    return static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1;
}

Buffer createBuffer(VulkanContext& context, VkDeviceSize size, VkBufferUsageFlags usage, BufferMemory memory,
                    const std::string& name) {
    SPZ_ASSERT(size > 0);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    switch (memory) {
    case BufferMemory::GpuOnly:
        allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        break;
    case BufferMemory::CpuToGpu:
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        // Per-frame data (frame / weather uniforms, hydrology staging) is written through the
        // mapping with a plain memcpy and never flushed: the memory must be host-coherent, which
        // HOST_ACCESS_SEQUENTIAL_WRITE alone does not guarantee. Every implementation offers a
        // host-visible + host-coherent type for buffers.
        allocInfo.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        break;
    case BufferMemory::GpuToCpu:
        allocInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
        break;
    }

    Buffer buffer;
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateBuffer(context.allocator, &info, &allocInfo, &buffer.handle, &buffer.allocation, &result));
    buffer.size = size;
    buffer.mapped = result.pMappedData;
    vmaSetAllocationName(context.allocator, buffer.allocation, name.c_str());
    dbg::setObjectName(VK_OBJECT_TYPE_BUFFER, buffer.handle, name);
    return buffer;
}

void destroyBuffer(VulkanContext& context, Buffer& buffer) {
    if (buffer.handle) vmaDestroyBuffer(context.allocator, buffer.handle, buffer.allocation);
    buffer = {};
}

VkDeviceAddress bufferDeviceAddress(VulkanContext& context, const Buffer& buffer) {
    VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    info.buffer = buffer.handle;
    return vkGetBufferDeviceAddress(context.device, &info);
}

Buffer createBufferWithData(VulkanContext& context, const void* data, VkDeviceSize size,
                            VkBufferUsageFlags usage, const std::string& name) {
    Buffer staging = createBuffer(context, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu,
                                  name + " (staging)");
    Buffer buffer{};
    try {
        std::memcpy(staging.mapped, data, static_cast<size_t>(size));
        VK_CHECK(vmaFlushAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));
        buffer = createBuffer(context, size, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, BufferMemory::GpuOnly, name);
        context.immediateSubmit([&](VkCommandBuffer cmd) {
            const VkBufferCopy region{0, 0, size};
            vkCmdCopyBuffer(cmd, staging.handle, buffer.handle, 1, &region);
        });
    } catch (...) {
        destroyBuffer(context, staging);
        destroyBuffer(context, buffer);
        throw;
    }
    destroyBuffer(context, staging);
    return buffer;
}

Image createImage(VulkanContext& context, const ImageDesc& desc) {
    SPZ_ASSERT(desc.width > 0 && desc.height > 0 && desc.mipLevels > 0 && desc.layers > 0);
    SPZ_ASSERT(!desc.cube || desc.layers == 6);
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.flags = desc.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = desc.format;
    info.extent = {desc.width, desc.height, 1};
    info.mipLevels = desc.mipLevels;
    info.arrayLayers = desc.layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = desc.usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocInfo{};
    allocInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    Image image;
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateImage(context.allocator, &info, &allocInfo, &image.handle, &image.allocation, &result));
    image.format = desc.format;
    image.extent = {desc.width, desc.height};
    image.mipLevels = desc.mipLevels;
    image.layers = desc.layers;
    image.sizeBytes = result.size;
    vmaSetAllocationName(context.allocator, image.allocation, desc.name.c_str());
    dbg::setObjectName(VK_OBJECT_TYPE_IMAGE, image.handle, desc.name);

    const VkImageViewType type = desc.cube         ? VK_IMAGE_VIEW_TYPE_CUBE
                                 : desc.layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                   : VK_IMAGE_VIEW_TYPE_2D;
    try {
        image.view = createImageView(context, image, type, desc.aspect, 0, desc.mipLevels, 0, desc.layers,
                                     desc.name + " (view)");
    } catch (...) {
        vmaDestroyImage(context.allocator, image.handle, image.allocation);
        throw;
    }
    return image;
}

VkImageView createImageView(VulkanContext& context, const Image& image, VkImageViewType type,
                            VkImageAspectFlags aspect, uint32_t baseMip, uint32_t mipCount, uint32_t baseLayer,
                            uint32_t layerCount, const std::string& name) {
    VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    info.image = image.handle;
    info.viewType = type;
    info.format = image.format;
    info.subresourceRange = {aspect, baseMip, mipCount, baseLayer, layerCount};
    VkImageView view = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(context.device, &info, nullptr, &view));
    dbg::setObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, view, name);
    return view;
}

Image createImage2D(VulkanContext& context, uint32_t width, uint32_t height, VkFormat format,
                    VkImageUsageFlags usage, VkImageAspectFlags aspect, uint32_t mipLevels,
                    const std::string& name) {
    ImageDesc desc;
    desc.name = name;
    desc.width = width;
    desc.height = height;
    desc.format = format;
    desc.usage = usage;
    desc.aspect = aspect;
    desc.mipLevels = mipLevels;
    return createImage(context, desc);
}

void destroyImage(VulkanContext& context, Image& image) {
    if (image.view) vkDestroyImageView(context.device, image.view, nullptr);
    if (image.handle) vmaDestroyImage(context.allocator, image.handle, image.allocation);
    image = {};
}

void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                  VkAccessFlags2 dstAccess, VkImageAspectFlags aspect, uint32_t baseMip, uint32_t mipCount) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, baseMip, mipCount, 0, VK_REMAINING_ARRAY_LAYERS};

    VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dependency.imageMemoryBarrierCount = 1;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

std::vector<Image> createTexturesBatched(VulkanContext& context, const std::vector<TextureUpload>& uploads,
                                         VkDeviceSize stagingBudget) {
    // Buffer offsets of compressed data must be multiples of the block size (16 bytes for BC).
    const auto aligned = [](VkDeviceSize size) { return (size + 15) & ~VkDeviceSize(15); };
    const auto stagingSize = [&](const TextureUpload& upload) {
        VkDeviceSize bytes = 0;
        for (const TextureMip& mip : upload.mips) bytes += aligned(mip.size);
        return bytes;
    };

    std::vector<Image> images(uploads.size());
    Buffer staging{};
    try {
        size_t first = 0;
        while (first < uploads.size()) {
            // Take as many textures as fit the budget (always at least one).
            size_t last = first;
            VkDeviceSize bytes = 0;
            while (last < uploads.size()) {
                const VkDeviceSize size = stagingSize(uploads[last]);
                if (last > first && bytes + size > stagingBudget) break;
                bytes += size;
                ++last;
            }

            staging = createBuffer(context, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu,
                                   "Texture Staging");
            std::vector<std::vector<VkBufferImageCopy>> regions(last - first);
            VkDeviceSize offset = 0;
            for (size_t i = first; i < last; ++i) {
                const TextureUpload& upload = uploads[i];
                SPZ_ASSERT(!upload.mips.empty() && upload.data);
                images[i] = createImage2D(context, upload.mips[0].width, upload.mips[0].height, upload.format,
                                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                          VK_IMAGE_ASPECT_COLOR_BIT, static_cast<uint32_t>(upload.mips.size()),
                                          upload.name);
                for (uint32_t level = 0; level < upload.mips.size(); ++level) {
                    const TextureMip& mip = upload.mips[level];
                    std::memcpy(static_cast<uint8_t*>(staging.mapped) + offset, upload.data + mip.offset,
                                static_cast<size_t>(mip.size));
                    VkBufferImageCopy region{};
                    region.bufferOffset = offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                    region.imageExtent = {mip.width, mip.height, 1};
                    regions[i - first].push_back(region);
                    offset += aligned(mip.size);
                }
            }
            VK_CHECK(vmaFlushAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));

            context.immediateSubmit([&](VkCommandBuffer cmd) {
                for (size_t i = first; i < last; ++i) {
                    imageBarrier(cmd, images[i].handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT);
                    const std::vector<VkBufferImageCopy>& copies = regions[i - first];
                    vkCmdCopyBufferToImage(cmd, staging.handle, images[i].handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(copies.size()), copies.data());
                    imageBarrier(cmd, images[i].handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                }
            });
            destroyBuffer(context, staging);
            first = last;
        }
    } catch (...) {
        destroyBuffer(context, staging);
        for (Image& image : images) destroyImage(context, image);
        throw;
    }
    return images;
}

Image createTextureFromPixels(VulkanContext& context, const void* pixels, uint32_t width, uint32_t height,
                              VkFormat format, uint32_t bytesPerPixel, bool generateMips,
                              const std::string& name) {
    uint32_t mipLevels = generateMips ? mipLevelCount(width, height) : 1;
    if (mipLevels > 1) {
        // Mips are produced with linear blits; fall back to a single level if unsupported.
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(context.physicalDevice, format, &props);
        const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                            VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
        if ((props.optimalTilingFeatures & needed) != needed) {
            LOG_WARN("gpu", "Format {} cannot be blitted; '{}' gets no mip chain", static_cast<int>(format), name);
            mipLevels = 1;
        }
    }

    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * bytesPerPixel;
    Buffer staging = createBuffer(context, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BufferMemory::CpuToGpu,
                                  name + " (staging)");
    Image image{};
    try {
        std::memcpy(staging.mapped, pixels, static_cast<size_t>(byteSize));
        VK_CHECK(vmaFlushAllocation(context.allocator, staging.allocation, 0, VK_WHOLE_SIZE));

        VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (mipLevels > 1) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        image = createImage2D(context, width, height, format, usage, VK_IMAGE_ASPECT_COLOR_BIT, mipLevels, name);

        context.immediateSubmit([&](VkCommandBuffer cmd) {
            imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT);

            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {width, height, 1};
            vkCmdCopyBufferToImage(cmd, staging.handle, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &region);

            int32_t mipWidth = static_cast<int32_t>(width);
            int32_t mipHeight = static_cast<int32_t>(height);
            for (uint32_t level = 1; level < mipLevels; ++level) {
                // Previous level becomes the blit source.
                imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 1);

                const int32_t nextWidth = std::max(mipWidth / 2, 1);
                const int32_t nextHeight = std::max(mipHeight / 2, 1);
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1};
                blit.srcOffsets[1] = {mipWidth, mipHeight, 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                blit.dstOffsets[1] = {nextWidth, nextHeight, 1};
                vkCmdBlitImage(cmd, image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image.handle,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
                mipWidth = nextWidth;
                mipHeight = nextHeight;
            }

            // Levels 0..n-2 are TRANSFER_SRC, the last one is still TRANSFER_DST.
            if (mipLevels > 1) {
                imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels - 1);
            }
            imageBarrier(cmd, image.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_ASPECT_COLOR_BIT, mipLevels - 1, 1);
        });
    } catch (...) {
        destroyBuffer(context, staging);
        destroyImage(context, image);
        throw;
    }
    destroyBuffer(context, staging);
    return image;
}

} // namespace gfx
