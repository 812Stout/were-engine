// Vulkan instance, physical device selection, logical device, queues and the VMA allocator.
#pragma once

#include "renderer/vk_common.h"

#include <atomic>
#include <functional>
#include <string>
#include <vector>

struct GLFWwindow;

namespace gfx {

struct ContextDesc {
    bool gpuDiagnostics = false;
    bool enableValidation = false;
    bool validationSync = false;       // + synchronization validation (hazards between commands; CPU cost)
    bool validationGpuAssisted = false; // + GPU-assisted validation (out-of-bounds descriptor / buffer access; slow)
    int preferredGpuIndex = -1;       // -1 = pick the best device automatically
    std::string layerSearchPath;      // directory holding VkLayer_khronos_validation.json (optional)
    bool enableRayTracing = true;     // use hardware ray tracing when the device supports it
    bool enableInvocationReorder = true; // shader execution reordering in the path tracer, if supported
    // Optional extensions a vendor library needs (e.g. NGX for DLSS Ray Reconstruction): enabled
    // when the instance / the chosen device offers them, skipped (and logged) otherwise.
    std::vector<std::string> extraInstanceExtensions;
    std::function<std::vector<std::string>(VkInstance, VkPhysicalDevice)> extraDeviceExtensions;
};

struct GpuMemoryStats {
    uint64_t usedBytes = 0;           // process-wide usage of device-local heaps (VK_EXT_memory_budget)
    uint64_t budgetBytes = 0;         // what the OS currently lets this process use
    uint64_t allocatedBytes = 0;      // bytes in live VMA allocations
    uint64_t reservedBytes = 0;       // bytes in VkDeviceMemory blocks owned by VMA
    bool budgetAvailable = false;
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext() { shutdown(); }
    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    void init(GLFWwindow* window, const ContextDesc& desc);
    void shutdown();

    // Records commands into a temporary command buffer, submits and waits. Loading-time only.
    void immediateSubmit(const std::function<void(VkCommandBuffer)>& record);

    GpuMemoryStats queryMemoryStats() const;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;

    uint32_t graphicsQueueFamily = 0;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    uint32_t timestampValidBits = 0;  // of the graphics queue family; 0 = timestamps unsupported

    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    std::string deviceName;

    bool validationEnabled = false;
    bool gpuDiagnostics = false;
    bool debugUtilsEnabled = false;
    bool memoryBudgetEnabled = false;
    bool bufferMarkersEnabled = false; // VK_AMD_buffer_marker: GPU breadcrumbs (gpu_breadcrumbs.h)
    bool anisotropyEnabled = false;
    bool wireframeSupported = false;
    bool bufferDeviceAddressEnabled = false;
    bool bc7Supported = false;               // BC7 UNORM + SRGB, sampled with linear filtering
    bool bc5Supported = false;               // BC5 UNORM (two-channel normal maps)
    bool depthClampEnabled = false;
    bool pipelineStatisticsEnabled = false;

    // Hardware ray tracing: true when VK_KHR_acceleration_structure, VK_KHR_ray_query,
    // VK_KHR_ray_tracing_pipeline and VK_KHR_deferred_host_operations plus their features are
    // all present and enabled. Ray-traced shadows and the path tracer both require it.
    bool rayTracingEnabled = false;
    // VK_EXT_ray_tracing_invocation_reorder (shader execution reordering in the path tracer).
    bool invocationReorderEnabled = false;
    bool invocationReorderActive = false;          // the implementation actually reorders (hint REORDER)
    std::string rayTracingStatus;                  // why it is on or off, for the log and UI
    std::vector<std::string> enabledInstanceExtensions;
    std::vector<std::string> enabledDeviceExtensions;
    bool hasDeviceExtension(const char* name) const;
    uint32_t shaderGroupHandleSize = 0;
    uint32_t shaderGroupHandleAlignment = 1;
    uint32_t shaderGroupBaseAlignment = 1;
    uint32_t maxRayRecursionDepth = 0;
    uint32_t accelerationScratchAlignment = 1;

    // Counted in the debug messenger callback.
    std::atomic<uint32_t> validationErrors{0};
    std::atomic<uint32_t> validationWarnings{0};

private:
    void createInstance(const ContextDesc& desc);
    void pickPhysicalDevice(const ContextDesc& desc);
    void createDevice();

    bool m_rayTracingRequested = true;
    bool m_invocationReorderRequested = true;
    std::function<std::vector<std::string>(VkInstance, VkPhysicalDevice)> m_extraDeviceExtensions;
    VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
    VkCommandPool m_uploadPool = VK_NULL_HANDLE;
    VkFence m_uploadFence = VK_NULL_HANDLE;
};

} // namespace gfx
