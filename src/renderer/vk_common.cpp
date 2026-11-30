// This translation unit holds the single-header implementations of volk and VMA.
#define VOLK_IMPLEMENTATION
#include <cstdlib>
#include <volk.h>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include "renderer/vk_common.h"

#include "core/assert.h"
#include "core/log.h"

#include <atomic>
#include <deque>
#include <format>
#include <mutex>
#include <string>
#include <unordered_map>

namespace gfx {

const char* vkResultToString(VkResult result) {
    switch (result) {
#define CASE(x) case x: return #x
        CASE(VK_SUCCESS);
        CASE(VK_NOT_READY);
        CASE(VK_TIMEOUT);
        CASE(VK_EVENT_SET);
        CASE(VK_EVENT_RESET);
        CASE(VK_INCOMPLETE);
        CASE(VK_ERROR_OUT_OF_HOST_MEMORY);
        CASE(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        CASE(VK_ERROR_INITIALIZATION_FAILED);
        CASE(VK_ERROR_DEVICE_LOST);
        CASE(VK_ERROR_MEMORY_MAP_FAILED);
        CASE(VK_ERROR_LAYER_NOT_PRESENT);
        CASE(VK_ERROR_EXTENSION_NOT_PRESENT);
        CASE(VK_ERROR_FEATURE_NOT_PRESENT);
        CASE(VK_ERROR_INCOMPATIBLE_DRIVER);
        CASE(VK_ERROR_TOO_MANY_OBJECTS);
        CASE(VK_ERROR_FORMAT_NOT_SUPPORTED);
        CASE(VK_ERROR_FRAGMENTED_POOL);
        CASE(VK_ERROR_UNKNOWN);
        CASE(VK_ERROR_OUT_OF_POOL_MEMORY);
        CASE(VK_ERROR_INVALID_EXTERNAL_HANDLE);
        CASE(VK_ERROR_FRAGMENTATION);
        CASE(VK_ERROR_SURFACE_LOST_KHR);
        CASE(VK_ERROR_NATIVE_WINDOW_IN_USE_KHR);
        CASE(VK_SUBOPTIMAL_KHR);
        CASE(VK_ERROR_OUT_OF_DATE_KHR);
        CASE(VK_ERROR_VALIDATION_FAILED_EXT);
        CASE(VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT);
#undef CASE
    default: return "VK_<unknown result>";
    }
}

namespace {

struct CheckpointState {
    std::atomic<bool> enabled{false};
    std::atomic<bool> reported{false};
    VkQueue queue = VK_NULL_HANDLE;
    VkDevice faultDevice = VK_NULL_HANDLE; // VK_EXT_device_fault enabled on this device
    std::mutex mutex;
    // Marker names are copied (the driver hands back the pointer after the fact, when the string
    // that named the zone may be gone). std::deque: element addresses are stable.
    std::deque<std::string> names;
    std::unordered_map<std::string, const std::string*> lookup;
};

CheckpointState& checkpoints() {
    static CheckpointState s;
    return s;
}

} // namespace

void enableGpuCheckpoints(VkQueue queue) {
    CheckpointState& s = checkpoints();
    s.queue = queue;
    s.enabled.store(queue != VK_NULL_HANDLE && vkCmdSetCheckpointNV && vkGetQueueCheckpointDataNV, std::memory_order_release);
}

void enableDeviceFaultReports(VkDevice device, bool enabled) {
    checkpoints().faultDevice = enabled && vkGetDeviceFaultInfoEXT ? device : VK_NULL_HANDLE;
}

namespace {

const char* faultAddressTypeName(VkDeviceFaultAddressTypeEXT type) {
    switch (type) {
    case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "none";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "invalid READ";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "invalid WRITE";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "invalid EXECUTE";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "instruction pointer (unknown)";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "instruction pointer (invalid)";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "instruction pointer (fault)";
    default: return "unknown";
    }
}

// What the driver knows about the device loss: a memory fault (with addresses) or something else.
void reportDeviceFault(VkDevice device) {
    VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    const VkResult first = vkGetDeviceFaultInfoEXT(device, &counts, nullptr);
    if (first != VK_SUCCESS && first != VK_INCOMPLETE) {
        LOG_ERROR("gpu", "Device fault report unavailable ({})", vkResultToString(first));
        return;
    }
    std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendor(counts.vendorInfoCount);
    VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addresses.empty() ? nullptr : addresses.data();
    info.pVendorInfos = vendor.empty() ? nullptr : vendor.data();
    counts.vendorBinarySize = 0; // the vendor binary dump is not requested
    const VkResult second = vkGetDeviceFaultInfoEXT(device, &counts, &info);
    if (second != VK_SUCCESS && second != VK_INCOMPLETE) {
        LOG_ERROR("gpu", "Device fault report unavailable ({})", vkResultToString(second));
        return;
    }
    LOG_ERROR("gpu", "Device fault report: '{}' ({} address records, {} vendor records)", info.description, counts.addressInfoCount,
              counts.vendorInfoCount);
    for (uint32_t i = 0; i < counts.addressInfoCount; ++i)
        LOG_ERROR("gpu", "  fault address: {} at 0x{:x} (+/- 0x{:x})", faultAddressTypeName(addresses[i].addressType),
                  static_cast<uint64_t>(addresses[i].reportedAddress), static_cast<uint64_t>(addresses[i].addressPrecision));
    for (uint32_t i = 0; i < counts.vendorInfoCount; ++i)
        LOG_ERROR("gpu", "  vendor: '{}' code 0x{:x} data 0x{:x}", vendor[i].description, static_cast<uint64_t>(vendor[i].vendorFaultCode),
                  static_cast<uint64_t>(vendor[i].vendorFaultData));
    if (counts.addressInfoCount == 0)
        LOG_ERROR("gpu", "  no fault address reported (consistent with a timeout / hang rather than an invalid memory access)");
}

} // namespace

void disableGpuCheckpoints() {
    CheckpointState& s = checkpoints();
    s.enabled.store(false, std::memory_order_release);
    s.queue = VK_NULL_HANDLE;
}

void gpuCheckpoint(VkCommandBuffer cmd, const char* name) {
    CheckpointState& s = checkpoints();
    if (!s.enabled.load(std::memory_order_acquire) || !name) return;
    const std::string* marker = nullptr;
    {
        std::lock_guard lock(s.mutex);
        auto it = s.lookup.find(name);
        if (it == s.lookup.end()) {
            if (s.names.size() >= 4096) return; // names are a small fixed set; never grow without bound
            s.names.emplace_back(name);
            it = s.lookup.emplace(s.names.back(), &s.names.back()).first;
        }
        marker = it->second;
    }
    vkCmdSetCheckpointNV(cmd, marker);
}

std::function<std::string()>& gpuHangDiagnostics() {
    static std::function<std::string()> diagnostics;
    return diagnostics;
}

void setGpuHangDiagnostics(std::function<std::string()> diagnostics) { gpuHangDiagnostics() = std::move(diagnostics); }

void reportGpuHang(const char* context, bool deviceLost) {
    CheckpointState& s = checkpoints();
    if (s.reported.exchange(true)) return;
    LOG_ERROR("gpu", "GPU HANG / DEVICE LOST ({}). The GPU stopped executing this program's work: a driver reset after a "
              "timeout (Windows resets a GPU whose job runs longer than about 2 s), a driver fault or a hardware problem.",
              context ? context : "unknown");
    if (!deviceLost) {
        // Checkpoint data and fault reports may only be queried once the device is lost; asking a
        // device that is merely stuck is invalid usage of the very driver that is misbehaving.
        LOG_ERROR("gpu", "The device was not reported lost (the hang was detected by a timeout): no checkpoint or fault "
                  "query is made.");
    } else if (!s.enabled.load(std::memory_order_acquire)) {
        LOG_ERROR("gpu", "No checkpoint data: VK_NV_device_diagnostic_checkpoints is not enabled on this device.");
    } else {
        // The device runs with synchronization2: checkpoint data must be read with the *2 query
        // (VkCheckpointData2NV, 64-bit stage masks). The first version used vkGetQueueCheckpointDataNV,
        // which returned nothing at the device loss of 2026-11-15 11:54.
        std::vector<std::pair<uint64_t, const void*>> found;
        if (vkGetQueueCheckpointData2NV) {
            uint32_t count = 0;
            vkGetQueueCheckpointData2NV(s.queue, &count, nullptr);
            std::vector<VkCheckpointData2NV> data(count, VkCheckpointData2NV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_2_NV});
            if (count > 0) vkGetQueueCheckpointData2NV(s.queue, &count, data.data());
            for (uint32_t i = 0; i < count; ++i) found.emplace_back(static_cast<uint64_t>(data[i].stage), data[i].pCheckpointMarker);
        }
        if (found.empty()) {
            uint32_t count = 0;
            vkGetQueueCheckpointDataNV(s.queue, &count, nullptr);
            std::vector<VkCheckpointDataNV> data(count, VkCheckpointDataNV{VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV});
            if (count > 0) vkGetQueueCheckpointDataNV(s.queue, &count, data.data());
            for (uint32_t i = 0; i < count; ++i) found.emplace_back(static_cast<uint64_t>(data[i].stage), data[i].pCheckpointMarker);
        }
        if (found.empty()) LOG_ERROR("gpu", "The driver returned no checkpoints.");
        std::lock_guard lock(s.mutex);
        for (const auto& [stage, marker] : found) {
            // Only pointers this program handed out are dereferenced.
            const char* name = "(unknown marker)";
            for (const std::string& known : s.names)
                if (&known == marker) name = known.c_str();
            LOG_ERROR("gpu", "  last checkpoint reached by pipeline stage 0x{:x}: '{}'", stage, name);
        }
        if (!found.empty())
            LOG_ERROR("gpu", "The checkpoints mark where the GPU was (start of a GPU profiler zone): the pass that hung is the one "
                      "named last or the one after it. This does not prove that pass caused the hang.");
    }
    if (deviceLost && s.faultDevice) reportDeviceFault(s.faultDevice);
    if (gpuHangDiagnostics()) {
        const std::string text = gpuHangDiagnostics()();
        LOG_ERROR("gpu", "GPU breadcrumbs (what the GPU had started and finished, from host memory): {}",
                  text.empty() ? "no frame recorded" : text);
    }
    core::logCommit();
}

void waitIdleForShutdown(VkDevice device, const char* what) {
    if (!device) return;
    const VkResult result = vkDeviceWaitIdle(device);
    if (result == VK_ERROR_DEVICE_LOST) throwVkError(result, what, __FILE__, __LINE__); // ends the process
    if (result != VK_SUCCESS) LOG_ERROR("gpu", "{}: vkDeviceWaitIdle returned {}", what, vkResultToString(result));
}

void exitAfterGpuHang(const char* context) {
    reportGpuHang(context, false);
    LOG_ERROR("gpu", "GPU hang ({}): ending the process now without releasing GPU objects through the driver (exit code 70); "
              "a normal shutdown would wait for the hung GPU forever.",
              context ? context : "unknown");
    core::logCommit();
    std::_Exit(70);
}

void throwVkError(VkResult result, const char* expression, const char* file, int line) {
    if (result == VK_ERROR_DEVICE_LOST) {
        reportGpuHang(expression, true);
        // After a device loss nothing more is asked of the driver. On 2026-11-15 11:54 the normal
        // shutdown that followed a device loss (destroying every Vulkan object, releasing vendor libraries)
        // crashed inside NVIDIA's user-mode driver (access violation in nvwgf2umx, dump
        // sponza_renderer.exe.2972.dmp). The process ends here instead; Windows releases its GPU
        // memory and driver state when the process exits. The log is complete and on disk, and the
        // .running marker stays, so the next start reports this run as one that did not shut down.
        LOG_ERROR("gpu", "Vulkan call failed: {} returned VK_ERROR_DEVICE_LOST ({}:{}). Ending the process now without "
                  "releasing GPU objects through the driver (exit code 70).",
                  expression, file, line);
        core::logCommit();
        std::_Exit(70);
    }
    core::logCommit();
    core::fatalError(file, line,
                     std::format("Vulkan call failed: {} returned {} ({})", expression,
                                 vkResultToString(result), static_cast<int>(result)));
}

} // namespace gfx
