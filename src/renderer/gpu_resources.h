// Buffers and images allocated through VMA, plus upload helpers.
#pragma once

#include "renderer/vk_common.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gfx {

class VulkanContext;

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr; // non-null for host-visible buffers (persistently mapped)
};

struct Image {
    VkImage handle = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    uint32_t mipLevels = 1;
    uint32_t layers = 1;
    VkDeviceSize sizeBytes = 0; // size of the backing allocation
};

struct ImageDesc {
    std::string name;
    uint32_t width = 1;
    uint32_t height = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageUsageFlags usage = 0;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t mipLevels = 1;
    uint32_t layers = 1; // 6 for a cube map
    bool cube = false;
};

enum class BufferMemory {
    GpuOnly,    // device-local, filled through a staging copy
    CpuToGpu,   // host-visible and persistently mapped (per-frame data, staging)
    GpuToCpu,   // host-visible readback
};

Buffer createBuffer(VulkanContext& context, VkDeviceSize size, VkBufferUsageFlags usage, BufferMemory memory,
                    const std::string& name);
void destroyBuffer(VulkanContext& context, Buffer& buffer);
// The buffer must have been created with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT.
VkDeviceAddress bufferDeviceAddress(VulkanContext& context, const Buffer& buffer);

// Creates a device-local buffer and fills it via a staging buffer (blocks until done).
Buffer createBufferWithData(VulkanContext& context, const void* data, VkDeviceSize size,
                            VkBufferUsageFlags usage, const std::string& name);

// Creates an image and a view of all of it: 2D, 2D array (layers > 1) or cube.
Image createImage(VulkanContext& context, const ImageDesc& desc);
// Additional view of part of an image (one array layer, one mip, ...). The caller destroys it.
VkImageView createImageView(VulkanContext& context, const Image& image, VkImageViewType type,
                            VkImageAspectFlags aspect, uint32_t baseMip, uint32_t mipCount, uint32_t baseLayer,
                            uint32_t layerCount, const std::string& name);

Image createImage2D(VulkanContext& context, uint32_t width, uint32_t height, VkFormat format,
                    VkImageUsageFlags usage, VkImageAspectFlags aspect, uint32_t mipLevels,
                    const std::string& name);
void destroyImage(VulkanContext& context, Image& image);

// Creates a sampled texture from tightly packed pixels (bytesPerPixel * width * height) and
// optionally generates the full mip chain on the GPU (blocks until done).
Image createTextureFromPixels(VulkanContext& context, const void* pixels, uint32_t width, uint32_t height,
                              VkFormat format, uint32_t bytesPerPixel, bool generateMips,
                              const std::string& name);

// One texture with a ready-made mip chain (largest level first), possibly block compressed.
struct TextureMip {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t offset = 0; // into TextureUpload::data
    uint64_t size = 0;
};
struct TextureUpload {
    std::string name;
    VkFormat format = VK_FORMAT_UNDEFINED;
    const uint8_t* data = nullptr;
    std::vector<TextureMip> mips;
};

// Creates one sampled image per entry. Textures are packed into shared staging buffers of up
// to 'stagingBudget' bytes and each buffer is copied with a single submission, instead of one
// staging buffer and one blocking submit per texture.
std::vector<Image> createTexturesBatched(VulkanContext& context, const std::vector<TextureUpload>& uploads,
                                         VkDeviceSize stagingBudget = 256ull << 20);

// Layout transition with explicit synchronization scopes (synchronization2).
void imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                  VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
                  VkAccessFlags2 dstAccess, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                  uint32_t baseMip = 0, uint32_t mipCount = VK_REMAINING_MIP_LEVELS);

uint32_t mipLevelCount(uint32_t width, uint32_t height);

} // namespace gfx
