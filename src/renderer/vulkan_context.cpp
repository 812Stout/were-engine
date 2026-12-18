#include "renderer/vulkan_context.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <string_view>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace gfx {

namespace {

constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

VKAPI_ATTR VkBool32 VKAPI_CALL debugMessengerCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    auto* context = static_cast<VulkanContext*>(userData);

    core::LogLevel level = core::LogLevel::Debug;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        level = core::LogLevel::Error;
        if (context) context->validationErrors.fetch_add(1, std::memory_order_relaxed);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        level = core::LogLevel::Warn;
        if (context) context->validationWarnings.fetch_add(1, std::memory_order_relaxed);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
        level = core::LogLevel::Info;
    }

    const char* kind = (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT)    ? "validation"
                       : (types & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) ? "performance"
                                                                                   : "general";
    if (core::logEnabled(level)) {
        core::logWrite(level, "vulkan", nullptr, 0,
                       std::format("[{}] {}: {}", kind,
                                   data && data->pMessageIdName ? data->pMessageIdName : "-",
                                   data && data->pMessage ? data->pMessage : "(no message)"));
    }
    return VK_FALSE; // never abort the call that triggered the message
}

VkDebugUtilsMessengerCreateInfoEXT makeMessengerInfo(VulkanContext* context) {
    VkDebugUtilsMessengerCreateInfoEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugMessengerCallback;
    info.pUserData = context;
    return info;
}

bool hasExtension(const std::vector<VkExtensionProperties>& list, const char* name) {
    return std::any_of(list.begin(), list.end(), [name](const VkExtensionProperties& e) {
        return std::strcmp(e.extensionName, name) == 0;
    });
}

const char* deviceTypeName(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

struct RequiredFeatures {
    VkPhysicalDeviceFeatures2 core{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};

    void link() {
        core.pNext = &v12;
        v12.pNext = &v13;
        v13.pNext = nullptr;
    }
};

// Returns an empty string when every feature the renderer depends on is present.
std::string missingFeatures(const RequiredFeatures& f) {
    std::string missing;
    const auto need = [&missing](VkBool32 value, const char* name) {
        if (!value) {
            if (!missing.empty()) missing += ", ";
            missing += name;
        }
    };
    need(f.v13.dynamicRendering, "dynamicRendering");
    need(f.v13.synchronization2, "synchronization2");
    need(f.v13.shaderDemoteToHelperInvocation, "shaderDemoteToHelperInvocation");
    need(f.v12.descriptorIndexing, "descriptorIndexing");
    need(f.v12.runtimeDescriptorArray, "runtimeDescriptorArray");
    need(f.v12.shaderSampledImageArrayNonUniformIndexing, "shaderSampledImageArrayNonUniformIndexing");
    need(f.v12.descriptorBindingPartiallyBound, "descriptorBindingPartiallyBound");
    need(f.v12.descriptorBindingVariableDescriptorCount, "descriptorBindingVariableDescriptorCount");
    return missing;
}

} // namespace

bool VulkanContext::hasDeviceExtension(const char* name) const {
    return std::find(enabledDeviceExtensions.begin(), enabledDeviceExtensions.end(), name) != enabledDeviceExtensions.end();
}

void VulkanContext::init(GLFWwindow* window, const ContextDesc& desc) {
    gpuDiagnostics = desc.gpuDiagnostics;
    SPZ_ASSERT(instance == VK_NULL_HANDLE);
    m_rayTracingRequested = desc.enableRayTracing;
    m_invocationReorderRequested = desc.enableInvocationReorder;
    m_extraDeviceExtensions = desc.extraDeviceExtensions;
    createInstance(desc);

    VK_CHECK(glfwCreateWindowSurface(instance, window, nullptr, &surface));

    pickPhysicalDevice(desc);
    createDevice();
}

void VulkanContext::createInstance(const ContextDesc& desc) {
    const VkResult loaderResult = volkInitialize();
    if (loaderResult != VK_SUCCESS)
        SPZ_FATAL("Could not load the Vulkan loader (vulkan-1.dll): {}", vkResultToString(loaderResult));

    const uint32_t instanceVersion = volkGetInstanceVersion();
    LOG_INFO("vulkan", "Vulkan loader instance version {}.{}.{}", VK_API_VERSION_MAJOR(instanceVersion),
             VK_API_VERSION_MINOR(instanceVersion), VK_API_VERSION_PATCH(instanceVersion));
    if (instanceVersion < VK_API_VERSION_1_3)
        SPZ_FATAL("Vulkan 1.3 is required but the installed loader only supports {}.{}",
                  VK_API_VERSION_MAJOR(instanceVersion), VK_API_VERSION_MINOR(instanceVersion));

    std::vector<const char*> layers;
    std::vector<const char*> extensions;

    uint32_t glfwCount = 0;
    const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwCount);
    if (!glfwExtensions) SPZ_FATAL("GLFW could not determine the Vulkan surface extensions");
    extensions.assign(glfwExtensions, glfwExtensions + glfwCount);

    // --- validation layer ---------------------------------------------------------------
    if (desc.enableValidation) {
        if (!desc.layerSearchPath.empty()) {
            // No system-wide SDK: point the loader at the layer shipped next to the executable.
            std::string value = desc.layerSearchPath;
            if (const char* existing = std::getenv("VK_ADD_LAYER_PATH"); existing && *existing)
                value = value + ";" + existing;
            _putenv_s("VK_ADD_LAYER_PATH", value.c_str());
        }
        uint32_t layerCount = 0;
        VK_CHECK(vkEnumerateInstanceLayerProperties(&layerCount, nullptr));
        std::vector<VkLayerProperties> available(layerCount);
        VK_CHECK(vkEnumerateInstanceLayerProperties(&layerCount, available.data()));
        const bool found = std::any_of(available.begin(), available.end(), [](const VkLayerProperties& l) {
            return std::strcmp(l.layerName, kValidationLayer) == 0;
        });
        if (found) {
            layers.push_back(kValidationLayer);
            validationEnabled = true;
        } else {
            LOG_WARN("vulkan", "Validation was requested but {} is not available; continuing without it",
                     kValidationLayer);
        }
    }

    // --- debug utils (object names, command labels, messenger) --------------------------
    uint32_t extCount = 0;
    VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr));
    std::vector<VkExtensionProperties> available(extCount);
    VK_CHECK(vkEnumerateInstanceExtensionProperties(nullptr, &extCount, available.data()));
    if (validationEnabled) {
        uint32_t layerExtCount = 0;
        vkEnumerateInstanceExtensionProperties(kValidationLayer, &layerExtCount, nullptr);
        std::vector<VkExtensionProperties> layerExts(layerExtCount);
        vkEnumerateInstanceExtensionProperties(kValidationLayer, &layerExtCount, layerExts.data());
        available.insert(available.end(), layerExts.begin(), layerExts.end());
    }
    if (hasExtension(available, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        debugUtilsEnabled = true;
    } else {
        LOG_WARN("vulkan", "VK_EXT_debug_utils is not available: no object names or GPU markers");
    }
    for (const std::string& name : desc.extraInstanceExtensions) {
        const bool present = std::any_of(extensions.begin(), extensions.end(),
                                         [&](const char* e) { return name == e; });
        if (present) continue;
        if (hasExtension(available, name.c_str()))
            extensions.push_back(name.c_str());
        else
            LOG_WARN("vulkan", "Optional instance extension {} is not available", name);
    }
    enabledInstanceExtensions.assign(extensions.begin(), extensions.end());

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "Sponza Renderer";
    app.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app.pEngineName = "sponza_renderer";
    app.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    info.enabledLayerCount = static_cast<uint32_t>(layers.size());
    info.ppEnabledLayerNames = layers.data();
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    // Chained so that problems during instance creation/destruction are reported too.
    VkDebugUtilsMessengerCreateInfoEXT messengerInfo = makeMessengerInfo(this);
    if (debugUtilsEnabled) info.pNext = &messengerInfo;
    // Optional validation modes (GPU timeout investigation, 2026-11-15): synchronization validation
    // finds missing barriers / hazards; GPU-assisted validation finds out-of-bounds descriptor and
    // buffer accesses in shaders. Core validation alone checks neither.
    std::vector<VkValidationFeatureEnableEXT> validationModes;
    if (validationEnabled && desc.validationSync) validationModes.push_back(VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);
    if (validationEnabled && desc.validationGpuAssisted) {
        validationModes.push_back(VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_EXT);
        validationModes.push_back(VK_VALIDATION_FEATURE_ENABLE_GPU_ASSISTED_RESERVE_BINDING_SLOT_EXT);
    }
    VkValidationFeaturesEXT validationFeatures{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    if (!validationModes.empty()) {
        if (hasExtension(available, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) &&
            std::none_of(extensions.begin(), extensions.end(),
                         [](const char* e) { return std::string_view(e) == VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME; })) {
            extensions.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
            enabledInstanceExtensions.assign(extensions.begin(), extensions.end());
            info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
            info.ppEnabledExtensionNames = extensions.data();
        }
        validationFeatures.enabledValidationFeatureCount = static_cast<uint32_t>(validationModes.size());
        validationFeatures.pEnabledValidationFeatures = validationModes.data();
        validationFeatures.pNext = info.pNext;
        info.pNext = &validationFeatures;
    }

    VK_CHECK(vkCreateInstance(&info, nullptr, &instance));
    volkLoadInstance(instance);

    if (debugUtilsEnabled)
        VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &messengerInfo, nullptr, &m_messenger));

    LOG_INFO("vulkan", "Instance created (validation: {}{}{}, debug utils: {})", validationEnabled ? "on" : "off",
             validationEnabled && desc.validationSync ? " + synchronization" : "",
             validationEnabled && desc.validationGpuAssisted ? " + GPU-assisted" : "", debugUtilsEnabled ? "on" : "off");
}

void VulkanContext::pickPhysicalDevice(const ContextDesc& desc) {
    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    if (count == 0) SPZ_FATAL("No Vulkan physical devices found");
    std::vector<VkPhysicalDevice> devices(count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));

    int bestIndex = -1;
    int64_t bestScore = -1;
    uint32_t bestQueueFamily = 0;

    for (uint32_t i = 0; i < count; ++i) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(devices[i], &props);

        std::string rejection;

        if (props.apiVersion < VK_API_VERSION_1_3)
            rejection = std::format("only supports Vulkan {}.{}", VK_API_VERSION_MAJOR(props.apiVersion),
                                    VK_API_VERSION_MINOR(props.apiVersion));

        // A queue family that can both render and present to our surface.
        uint32_t queueFamily = UINT32_MAX;
        if (rejection.empty()) {
            uint32_t familyCount = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &familyCount, nullptr);
            std::vector<VkQueueFamilyProperties> families(familyCount);
            vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &familyCount, families.data());
            for (uint32_t f = 0; f < familyCount; ++f) {
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(devices[i], f, surface, &present);
                if ((families[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                    queueFamily = f;
                    break;
                }
            }
            if (queueFamily == UINT32_MAX) rejection = "no queue family with graphics + present support";
        }

        if (rejection.empty()) {
            uint32_t extCount = 0;
            vkEnumerateDeviceExtensionProperties(devices[i], nullptr, &extCount, nullptr);
            std::vector<VkExtensionProperties> exts(extCount);
            vkEnumerateDeviceExtensionProperties(devices[i], nullptr, &extCount, exts.data());
            if (!hasExtension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) rejection = "VK_KHR_swapchain missing";
        }

        if (rejection.empty()) {
            RequiredFeatures features;
            features.link();
            vkGetPhysicalDeviceFeatures2(devices[i], &features.core);
            if (const std::string missing = missingFeatures(features); !missing.empty())
                rejection = "missing features: " + missing;
        }

        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(devices[i], &mem);
        uint64_t localBytes = 0;
        for (uint32_t h = 0; h < mem.memoryHeapCount; ++h)
            if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) localBytes += mem.memoryHeaps[h].size;

        int64_t score = -1;
        if (rejection.empty()) {
            switch (props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: score = 100000; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: score = 10000; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: score = 1000; break;
            default: score = 100; break;
            }
            score += static_cast<int64_t>(localBytes >> 20); // tie-break on VRAM (MiB)
        }

        LOG_INFO("vulkan", "GPU {}: {} ({}, Vulkan {}.{}.{}, {} MiB device-local){}", i, props.deviceName,
                 deviceTypeName(props.deviceType), VK_API_VERSION_MAJOR(props.apiVersion),
                 VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
                 localBytes >> 20, rejection.empty() ? "" : " - unsuitable: " + rejection);

        if (score < 0) continue;
        const bool preferred = desc.preferredGpuIndex == static_cast<int>(i);
        if (preferred) score = INT64_MAX;
        if (score > bestScore) {
            bestScore = score;
            bestIndex = static_cast<int>(i);
            bestQueueFamily = queueFamily;
        }
    }

    if (bestIndex < 0)
        SPZ_FATAL("No suitable GPU: Vulkan 1.3 with dynamic rendering, synchronization2 and descriptor "
                  "indexing is required");
    if (desc.preferredGpuIndex >= 0 && desc.preferredGpuIndex != bestIndex)
        LOG_WARN("vulkan", "Requested GPU {} is unavailable or unsuitable; using GPU {}", desc.preferredGpuIndex,
                 bestIndex);

    physicalDevice = devices[bestIndex];
    graphicsQueueFamily = bestQueueFamily;
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    vkGetPhysicalDeviceMemoryProperties(physicalDevice, &memoryProperties);
    deviceName = properties.deviceName;
    LOG_INFO("vulkan", "Selected GPU {}: {} (driver {:#x}, queue family {})", bestIndex, deviceName,
             properties.driverVersion, graphicsQueueFamily);
}

void VulkanContext::createDevice() {
    RequiredFeatures supported;
    supported.link();
    vkGetPhysicalDeviceFeatures2(physicalDevice, &supported.core);

    // Enable exactly what is used: the required set plus a few optional conveniences.
    RequiredFeatures enabled;
    enabled.link();
    enabled.v13.dynamicRendering = VK_TRUE;
    // The overdraw pass shares the mesh vertex shader and consumes only its position.
    enabled.v13.maintenance4 = supported.v13.maintenance4;
    enabled.v13.synchronization2 = VK_TRUE;
    // 'discard' compiles to OpDemoteToHelperInvocation when targeting Vulkan 1.3.
    enabled.v13.shaderDemoteToHelperInvocation = VK_TRUE;
    enabled.v12.descriptorIndexing = VK_TRUE;
    enabled.v12.runtimeDescriptorArray = VK_TRUE;
    enabled.v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    enabled.v12.descriptorBindingPartiallyBound = VK_TRUE;
    enabled.v12.descriptorBindingVariableDescriptorCount = VK_TRUE;

    anisotropyEnabled = supported.core.features.samplerAnisotropy == VK_TRUE;
    wireframeSupported = supported.core.features.fillModeNonSolid == VK_TRUE;
    // Not used by the rasterizer; enabled so vertex/index buffers can later feed acceleration
    // structure builds without recreating them.
    bufferDeviceAddressEnabled = supported.v12.bufferDeviceAddress == VK_TRUE;
    enabled.core.features.samplerAnisotropy = anisotropyEnabled;

    // Block-compressed textures: the feature bit plus a per-format check, because a driver may
    // expose the feature without linear filtering on every format.
    const auto sampleable = [this](VkFormat format) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(physicalDevice, format, &props);
        const VkFormatFeatureFlags needed =
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        return (props.optimalTilingFeatures & needed) == needed;
    };
    const bool bcFeature = supported.core.features.textureCompressionBC == VK_TRUE;
    bc7Supported = bcFeature && sampleable(VK_FORMAT_BC7_UNORM_BLOCK) && sampleable(VK_FORMAT_BC7_SRGB_BLOCK);
    bc5Supported = bcFeature && sampleable(VK_FORMAT_BC5_UNORM_BLOCK);
    enabled.core.features.textureCompressionBC = bcFeature;

    depthClampEnabled = supported.core.features.depthClamp == VK_TRUE;
    pipelineStatisticsEnabled = supported.core.features.pipelineStatisticsQuery == VK_TRUE;
    enabled.core.features.depthClamp = depthClampEnabled;
    enabled.core.features.pipelineStatisticsQuery = pipelineStatisticsEnabled;
    enabled.core.features.fillModeNonSolid = wireframeSupported;
    // The scene pass writes the raster G-buffer next to the HDR target: its attachments have their
    // own blend state (the HDR target blends transparent surfaces, the G-buffer never blends).
    // Supported by every desktop GPU this engine targets.
    if (supported.core.features.independentBlend != VK_TRUE)
        SPZ_FATAL("The GPU does not support independentBlend (needed by the raster G-buffer)");
    enabled.core.features.independentBlend = VK_TRUE;
    enabled.v12.bufferDeviceAddress = bufferDeviceAddressEnabled;

    uint32_t extCount = 0;
    VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, nullptr));
    std::vector<VkExtensionProperties> available(extCount);
    VK_CHECK(vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, available.data()));

    std::vector<const char*> extensions{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    // Optional extensions requested by vendor libraries (see ContextDesc).
    std::vector<std::string> extraDevice;
    if (m_extraDeviceExtensions) extraDevice = m_extraDeviceExtensions(instance, physicalDevice);
    if (hasExtension(available, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        memoryBudgetEnabled = true;
    }
    // GPU breadcrumbs (gpu_breadcrumbs.h): markers written by the GPU into host memory name the
    // pass a hung frame stopped in. NVIDIA offers this AMD extension too.
    if (hasExtension(available, VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) {
        extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
        bufferMarkersEnabled = true;
    }

    // --- hardware ray tracing (optional) ---------------------------------------------------
    // Enabled as a unit: acceleration structures, ray queries (ray-traced shadows in the
    // rasterizer) and ray tracing pipelines (path tracer). Only the three feature bits that are
    // used are switched on; nothing else in those feature structs is requested.
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipelineFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT reorderFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT};
    {
        static const char* const kRayTracingExtensions[] = {
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
        std::string missing;
        for (const char* name : kRayTracingExtensions)
            if (!hasExtension(available, name)) missing += std::string(missing.empty() ? "" : ", ") + name;

        if (!m_rayTracingRequested) {
            rayTracingStatus = "disabled on the command line";
        } else if (!missing.empty()) {
            rayTracingStatus = "missing extensions: " + missing;
        } else if (!bufferDeviceAddressEnabled) {
            rayTracingStatus = "bufferDeviceAddress is not supported";
        } else {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            query.pNext = &asFeatures;
            asFeatures.pNext = &rtPipelineFeatures;
            rtPipelineFeatures.pNext = &rayQueryFeatures;
            vkGetPhysicalDeviceFeatures2(physicalDevice, &query);
            const bool ok = asFeatures.accelerationStructure && rtPipelineFeatures.rayTracingPipeline &&
                            rayQueryFeatures.rayQuery;
            if (!ok) {
                rayTracingStatus = std::format("missing features (accelerationStructure {}, rayTracingPipeline {}, "
                                               "rayQuery {})",
                                               asFeatures.accelerationStructure == VK_TRUE,
                                               rtPipelineFeatures.rayTracingPipeline == VK_TRUE,
                                               rayQueryFeatures.rayQuery == VK_TRUE);
            } else {
                // Request only the bits that are used.
                asFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
                asFeatures.accelerationStructure = VK_TRUE;
                rtPipelineFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
                rtPipelineFeatures.rayTracingPipeline = VK_TRUE;
                rayQueryFeatures = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
                rayQueryFeatures.rayQuery = VK_TRUE;
                enabled.v13.pNext = &asFeatures;
                asFeatures.pNext = &rtPipelineFeatures;
                rtPipelineFeatures.pNext = &rayQueryFeatures;
                for (const char* name : kRayTracingExtensions) extensions.push_back(name);

                VkPhysicalDeviceRayTracingPipelinePropertiesKHR pipelineProps{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
                VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
                VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                props2.pNext = &pipelineProps;
                pipelineProps.pNext = &asProps;
                vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
                shaderGroupHandleSize = pipelineProps.shaderGroupHandleSize;
                shaderGroupHandleAlignment = std::max(pipelineProps.shaderGroupHandleAlignment, 1u);
                shaderGroupBaseAlignment = std::max(pipelineProps.shaderGroupBaseAlignment, 1u);
                maxRayRecursionDepth = pipelineProps.maxRayRecursionDepth;
                accelerationScratchAlignment = std::max(asProps.minAccelerationStructureScratchOffsetAlignment, 1u);
                rayTracingEnabled = true;
                rayTracingStatus = "enabled (acceleration structures, ray queries, ray tracing pipelines)";

                // Shader execution reordering for the path tracer (optional, cross-vendor EXT).
                if (m_invocationReorderRequested && hasExtension(available, VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME)) {
                    VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT reorderSupported{
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT};
                    VkPhysicalDeviceFeatures2 reorderQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
                    reorderQuery.pNext = &reorderSupported;
                    vkGetPhysicalDeviceFeatures2(physicalDevice, &reorderQuery);
                    if (reorderSupported.rayTracingInvocationReorder) {
                        reorderFeatures.rayTracingInvocationReorder = VK_TRUE;
                        rayQueryFeatures.pNext = &reorderFeatures;
                        extensions.push_back(VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
                        invocationReorderEnabled = true;
                        VkPhysicalDeviceRayTracingInvocationReorderPropertiesEXT reorderProps{
                            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_EXT};
                        VkPhysicalDeviceProperties2 reorderProps2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
                        reorderProps2.pNext = &reorderProps;
                        vkGetPhysicalDeviceProperties2(physicalDevice, &reorderProps2);
                        invocationReorderActive = reorderProps.rayTracingInvocationReorderReorderingHint ==
                                                  VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT;
                        rayTracingStatus += std::format(", shader execution reordering ({})",
                                                        invocationReorderActive ? "reorders" : "accepted, no reordering");
                    }
                }
            }
        }
    }

    for (const std::string& name : extraDevice) {
        const bool present = std::any_of(extensions.begin(), extensions.end(),
                                         [&](const char* e) { return name == e; });
        if (present) continue;
        if (hasExtension(available, name.c_str()))
            extensions.push_back(name.c_str());
        else
            LOG_WARN("vulkan", "Optional device extension {} is not available", name);
    }
    // GPU fault reports (VK_EXT_device_fault): after a device loss, the driver says whether it was a
    // memory fault (invalid read / write / execute, with the address) or not, plus vendor data.
    VkPhysicalDeviceFaultFeaturesEXT faultFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    bool deviceFaultEnabled = false;
    if (hasExtension(available, VK_EXT_DEVICE_FAULT_EXTENSION_NAME)) {
        VkPhysicalDeviceFaultFeaturesEXT faultSupported{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 faultQuery{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        faultQuery.pNext = &faultSupported;
        vkGetPhysicalDeviceFeatures2(physicalDevice, &faultQuery);
        if (faultSupported.deviceFault) {
            faultFeatures.deviceFault = VK_TRUE;
            faultFeatures.pNext = enabled.core.pNext;
            enabled.core.pNext = &faultFeatures;
            extensions.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
            deviceFaultEnabled = true;
        }
    }
    // GPU hang diagnostics: names the pass that was executing when a device is lost.
    const bool checkpointsAvailable = hasExtension(available, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    if (checkpointsAvailable &&
        std::none_of(extensions.begin(), extensions.end(),
                     [](const char* e) { return std::string_view(e) == VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME; }))
        extensions.push_back(VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
    enabledDeviceExtensions.assign(extensions.begin(), extensions.end());

    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &familyCount, families.data());
    timestampValidBits = families[graphicsQueueFamily].timestampValidBits;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queueInfo.queueFamilyIndex = graphicsQueueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    info.pNext = &enabled.core;
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queueInfo;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    VK_CHECK(vkCreateDevice(physicalDevice, &info, nullptr, &device));
    volkLoadDevice(device);
    vkGetDeviceQueue(device, graphicsQueueFamily, 0, &graphicsQueue);
    if (checkpointsAvailable) enableGpuCheckpoints(graphicsQueue);
    enableDeviceFaultReports(device, deviceFaultEnabled);
    LOG_INFO("vulkan", "GPU hang diagnostics: {}; device fault reports {}",
             checkpointsAvailable ? "checkpoints enabled (a device loss names the pass that was executing)"
                                  : "VK_NV_device_diagnostic_checkpoints not available (a device loss is reported without the pass)",
             deviceFaultEnabled ? "enabled (VK_EXT_device_fault)" : "not available");

    dbg::initMarkers(device, debugUtilsEnabled);
    dbg::setObjectName(VK_OBJECT_TYPE_DEVICE, device, "Device");
    dbg::setObjectName(VK_OBJECT_TYPE_QUEUE, graphicsQueue, "Graphics Queue");

    VmaVulkanFunctions functions{};
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.instance = instance;
    allocatorInfo.physicalDevice = physicalDevice;
    allocatorInfo.device = device;
    allocatorInfo.vulkanApiVersion = VK_API_VERSION_1_3;
    allocatorInfo.pVulkanFunctions = &functions;
    if (memoryBudgetEnabled) allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    if (bufferDeviceAddressEnabled) allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    VK_CHECK(vmaCreateAllocator(&allocatorInfo, &allocator));

    VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = graphicsQueueFamily;
    VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &m_uploadPool));
    dbg::setObjectName(VK_OBJECT_TYPE_COMMAND_POOL, m_uploadPool, "Upload Command Pool");

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &m_uploadFence));

    LOG_INFO("vulkan",
             "Device created (anisotropy: {}, wireframe: {}, memory budget: {}, buffer device address: {}, "
             "timestamp bits: {}, timestamp period: {} ns)",
             anisotropyEnabled, wireframeSupported, memoryBudgetEnabled, bufferDeviceAddressEnabled,
             timestampValidBits, properties.limits.timestampPeriod);
    LOG_INFO("vulkan", "Hardware ray tracing: {}", rayTracingStatus);
    LOG_INFO("vulkan", "Texture compression: BC7 {}, BC5 {}; depth clamp: {}, pipeline statistics: {}",
             bc7Supported ? "supported" : "unsupported", bc5Supported ? "supported" : "unsupported",
             depthClampEnabled, pipelineStatisticsEnabled);
}

void VulkanContext::immediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
    VkCommandBufferAllocateInfo allocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocInfo.commandPool = m_uploadPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &cmd));

    try {
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
        record(cmd);
        VK_CHECK(vkEndCommandBuffer(cmd));

        VkCommandBufferSubmitInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        cmdInfo.commandBuffer = cmd;
        VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &cmdInfo;
        VK_CHECK(vkQueueSubmit2(graphicsQueue, 1, &submit, m_uploadFence));
        VK_CHECK(vkWaitForFences(device, 1, &m_uploadFence, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(device, 1, &m_uploadFence));
    } catch (...) {
        vkResetCommandPool(device, m_uploadPool, 0);
        throw;
    }
    VK_CHECK(vkResetCommandPool(device, m_uploadPool, 0));
}

GpuMemoryStats VulkanContext::queryMemoryStats() const {
    GpuMemoryStats stats;
    if (!allocator) return stats;
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(allocator, budgets);
    for (uint32_t i = 0; i < memoryProperties.memoryHeapCount; ++i) {
        if (!(memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        stats.usedBytes += budgets[i].usage;
        stats.budgetBytes += budgets[i].budget;
        stats.allocatedBytes += budgets[i].statistics.allocationBytes;
        stats.reservedBytes += budgets[i].statistics.blockBytes;
    }
    stats.budgetAvailable = memoryBudgetEnabled;
    return stats;
}

void VulkanContext::shutdown() {
    if (device) waitIdleForShutdown(device, "vkDeviceWaitIdle (device shutdown)"); // while checkpoints can still be reported
    disableGpuCheckpoints();
    if (device) {
        if (m_uploadFence) vkDestroyFence(device, m_uploadFence, nullptr);
        if (m_uploadPool) vkDestroyCommandPool(device, m_uploadPool, nullptr);
        m_uploadFence = VK_NULL_HANDLE;
        m_uploadPool = VK_NULL_HANDLE;
    }
    if (allocator) {
        vmaDestroyAllocator(allocator);
        allocator = VK_NULL_HANDLE;
    }
    dbg::initMarkers(VK_NULL_HANDLE, false);
    if (device) {
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance) {
        if (surface) vkDestroySurfaceKHR(instance, surface, nullptr);
        if (m_messenger) vkDestroyDebugUtilsMessengerEXT(instance, m_messenger, nullptr);
        vkDestroyInstance(instance, nullptr);
        surface = VK_NULL_HANDLE;
        m_messenger = VK_NULL_HANDLE;
        instance = VK_NULL_HANDLE;
    }
}

} // namespace gfx
