// Common Vulkan includes and error handling. Vulkan entry points are loaded through volk, so
// no import library or system-wide SDK is needed (VK_NO_PROTOTYPES is set by the build).
#pragma once

#include <volk.h>

#include <vk_mem_alloc.h>

#include <functional>
#include <string>

namespace gfx {

const char* vkResultToString(VkResult result);

// Logs and throws std::runtime_error describing the failed call. VK_ERROR_DEVICE_LOST also
// writes the GPU hang report below.
[[noreturn]] void throwVkError(VkResult result, const char* expression, const char* file, int line);

// GPU hang diagnostics (VK_NV_device_diagnostic_checkpoints, when the driver offers it): every
// GPU zone of a frame leaves a named checkpoint in the command stream. After a device loss or a
// hang the driver reports the last checkpoints the GPU reached, which names the pass that was
// executing. Without the extension the report only says so.
void enableGpuCheckpoints(VkQueue queue);   // after device creation, if the extension was enabled
void disableGpuCheckpoints();               // before the device is destroyed
void gpuCheckpoint(VkCommandBuffer cmd, const char* name); // no-op unless enabled
// Logs what is known about a lost or hung device and commits the log to the disk. Once per run.
// 'deviceLost': a Vulkan call returned VK_ERROR_DEVICE_LOST. The checkpoint queries are only valid
// once the queue's device is in the lost state (their valid usage), so a hang detected by a
// timeout (device not reported lost) is logged without querying the driver.
void reportGpuHang(const char* context, bool deviceLost = true);
// A GPU that stopped making progress (a frame fence or a swapchain image not available within the
// watchdog's limit) without a device-loss result: reports it and ends the process like a device
// loss (exit code 70). Unwinding normally would destroy every object through the driver, starting
// with vkDeviceWaitIdle - an unbounded wait on the hung queue, i.e. a frozen process.
[[noreturn]] void exitAfterGpuHang(const char* context);
// VK_EXT_device_fault: reportGpuHang also asks the driver what faulted (call after device creation).
void enableDeviceFaultReports(VkDevice device, bool enabled);
// vkDeviceWaitIdle for teardown code (destructors, shutdown): a device loss first seen here takes
// the same exit as any other (throwVkError: report, exit code 70) instead of going on to destroy
// objects - and release DLSS / NGX - through a lost device, which crashed the NVIDIA driver on
// 2026-11-15. Other failures are logged, never thrown (callers may run during unwinding).
void waitIdleForShutdown(VkDevice device, const char* what);
// Extra text for every GPU hang report (the renderer's GPU breadcrumbs: gpu_breadcrumbs.h). Must read
// host memory only (it runs while the GPU is hung or lost). Empty function: none.
void setGpuHangDiagnostics(std::function<std::string()> diagnostics);

} // namespace gfx

#define VK_CHECK(expr)                                                                        \
    do {                                                                                      \
        const VkResult spz_vk_result_ = (expr);                                               \
        if (spz_vk_result_ != VK_SUCCESS) [[unlikely]]                                        \
            ::gfx::throwVkError(spz_vk_result_, #expr, __FILE__, __LINE__);                   \
    } while (0)
