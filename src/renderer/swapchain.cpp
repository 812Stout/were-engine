#include "renderer/swapchain.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "renderer/vulkan_context.h"

#include <algorithm>

namespace gfx {

const char* presentModeName(VkPresentModeKHR mode) {
    switch (mode) {
    case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
    case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
    case VK_PRESENT_MODE_FIFO_KHR: return "fifo (vsync)";
    case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "fifo relaxed";
    default: return "other";
    }
}

void Swapchain::create(VulkanContext& context, uint32_t width, uint32_t height, bool vsync) {
    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(context.physicalDevice, context.surface, &caps));

    uint32_t formatCount = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(context.physicalDevice, context.surface, &formatCount, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(context.physicalDevice, context.surface, &formatCount,
                                                  formats.data()));
    if (formats.empty()) SPZ_FATAL("The surface reports no supported formats");

    // The shaders output linear colour, so an sRGB swapchain format does the encoding.
    VkSurfaceFormatKHR chosen = formats[0];
    for (const VkFormat wanted : {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB}) {
        const auto it = std::find_if(formats.begin(), formats.end(), [wanted](const VkSurfaceFormatKHR& f) {
            return f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        });
        if (it != formats.end()) {
            chosen = *it;
            break;
        }
    }
    if (chosen.format != VK_FORMAT_B8G8R8A8_SRGB && chosen.format != VK_FORMAT_R8G8B8A8_SRGB)
        LOG_WARN("swapchain", "No sRGB surface format available; colours will look too dark (format {})",
                 static_cast<int>(chosen.format));

    uint32_t modeCount = 0;
    VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(context.physicalDevice, context.surface, &modeCount, nullptr));
    std::vector<VkPresentModeKHR> modes(modeCount);
    VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(context.physicalDevice, context.surface, &modeCount,
                                                       modes.data()));
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR; // always available
    if (!vsync) {
        for (const VkPresentModeKHR wanted : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
            if (std::find(modes.begin(), modes.end(), wanted) != modes.end()) {
                mode = wanted;
                break;
            }
        }
    }

    VkExtent2D newExtent = caps.currentExtent;
    if (newExtent.width == UINT32_MAX) {
        newExtent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        newExtent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    SPZ_ASSERT_MSG(newExtent.width > 0 && newExtent.height > 0, "swapchain created while minimized");

    uint32_t imageCount = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount > 0) imageCount = std::min(imageCount, caps.maxImageCount);

    supportsTransferSrc = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;

    VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    info.surface = context.surface;
    info.minImageCount = imageCount;
    info.imageFormat = chosen.format;
    info.imageColorSpace = chosen.colorSpace;
    info.imageExtent = newExtent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (supportsTransferSrc) info.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                              ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                              : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    info.presentMode = mode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = handle;

    VkSwapchainKHR newHandle = VK_NULL_HANDLE;
    VK_CHECK(vkCreateSwapchainKHR(context.device, &info, nullptr, &newHandle));

    // The old swapchain is retired by the call above; its views and handle can go now.
    destroyViews(context);
    if (handle) vkDestroySwapchainKHR(context.device, handle, nullptr);

    handle = newHandle;
    format = chosen.format;
    colorSpace = chosen.colorSpace;
    presentMode = mode;
    extent = newExtent;

    uint32_t actualCount = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(context.device, handle, &actualCount, nullptr));
    images.resize(actualCount);
    VK_CHECK(vkGetSwapchainImagesKHR(context.device, handle, &actualCount, images.data()));

    views.resize(actualCount);
    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo viewInfo{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        viewInfo.image = images[i];
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(context.device, &viewInfo, nullptr, &views[i]));
        dbg::setObjectName(VK_OBJECT_TYPE_IMAGE, images[i], std::format("Swapchain Image {}", i));
        dbg::setObjectName(VK_OBJECT_TYPE_IMAGE_VIEW, views[i], std::format("Swapchain View {}", i));
    }
    dbg::setObjectName(VK_OBJECT_TYPE_SWAPCHAIN_KHR, handle, "Swapchain");

    LOG_INFO("swapchain", "Swapchain {}x{}, {} images, format {}, present mode {}", extent.width, extent.height,
             actualCount, static_cast<int>(format), presentModeName(presentMode));
}

void Swapchain::destroyViews(VulkanContext& context) {
    for (VkImageView view : views)
        if (view) vkDestroyImageView(context.device, view, nullptr);
    views.clear();
    images.clear();
}

void Swapchain::destroy(VulkanContext& context) {
    if (!context.device) return;
    destroyViews(context);
    if (handle) vkDestroySwapchainKHR(context.device, handle, nullptr);
    handle = VK_NULL_HANDLE;
}

} // namespace gfx
