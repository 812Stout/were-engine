// Swapchain creation and recreation.
#pragma once

#include "renderer/vk_common.h"

#include <vector>

namespace gfx {

class VulkanContext;

class Swapchain {
public:
    // Creates the swapchain, or replaces the current one (resize, vsync change). The caller
    // must make sure the device is idle before recreating.
    void create(VulkanContext& context, uint32_t width, uint32_t height, bool vsync);
    void destroy(VulkanContext& context);

    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    VkExtent2D extent{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    bool supportsTransferSrc = false; // needed for screenshots

private:
    void destroyViews(VulkanContext& context);
};

const char* presentModeName(VkPresentModeKHR mode);

} // namespace gfx
