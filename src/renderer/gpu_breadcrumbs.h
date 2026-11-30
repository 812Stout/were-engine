// GPU breadcrumbs: which GPU pass a hung frame was executing.
//
// Every GPU hang so far (2026-11-14 .. 2026-11-16, Sponza and Bistro, driver 610.88 and 621.24) ended
// with "The driver returned no checkpoints": VK_NV_device_diagnostic_checkpoints gave nothing back after
// the Windows timeout reset, so no log could say whether the path tracer, the denoiser, the weather passes or
// something else had stopped. Breadcrumbs do not depend on the driver after the fact: each profiler zone
// (GpuZone) makes the GPU write the frame's sequence number into host-visible memory when it reaches the
// zone (top of pipe) and again when all of the zone's work has completed (bottom of pipe), with
// VK_AMD_buffer_marker (offered by NVIDIA too). The memory is the CPU's, readable while the GPU is stuck
// and after the device is lost. The renderer reads it at the first 2 s frame-fence timeout (the GPU is
// still inside the hung pass then) and in the device-loss report.
#pragma once

#include "renderer/vk_common.h"
#include "renderer/gpu_resources.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gfx {

class VulkanContext;

// One recorded zone and what the GPU wrote for it. Pure data: describeBreadcrumbs is CPU-testable.
struct BreadcrumbZone {
    std::string name;
    uint16_t depth = 0;
    uint32_t begin = 0; // value the GPU wrote when it reached the zone
    uint32_t end = 0;   // value the GPU wrote when the zone's work completed
};
struct BreadcrumbFrame {
    uint64_t frameNumber = 0;
    uint32_t sequence = 0; // the value this frame's markers carry (never 0)
    std::vector<BreadcrumbZone> zones;
};
// "frame 77252: completed ...; STILL RUNNING 'Path Tracing' > 'Ray Dispatch'; not started ..." for frames
// with unfinished zones, or a one-line "completed" note. Empty input: empty string.
std::string describeBreadcrumbs(const std::vector<BreadcrumbFrame>& frames);

class GpuBreadcrumbs {
public:
    // Needs VK_AMD_buffer_marker (VulkanContext::bufferMarkersEnabled); otherwise stays disabled.
    void init(VulkanContext& context, uint32_t frameSlots, uint32_t maxZones = 192);
    void shutdown();
    bool enabled() const { return m_enabled; }

    // The slot's previous submission has finished (after its fence): start recording a new frame.
    void beginFrame(uint32_t slot, uint64_t frameNumber);
    // Returns a zone id, or -1 (disabled, or more zones than maxZones this frame).
    int beginZone(VkCommandBuffer cmd, const char* name);
    void endZone(VkCommandBuffer cmd, int id);

    // What the GPU wrote for the frames recorded in every slot (oldest first). Safe while the GPU is
    // hung and after a device loss (reads host memory only).
    std::vector<BreadcrumbFrame> snapshot() const;
    std::string report() const { return describeBreadcrumbs(snapshot()); }

private:
    struct SlotRecord {
        uint64_t frameNumber = 0;
        uint32_t sequence = 0;
        std::vector<std::pair<const char*, uint16_t>> zones; // name (string literal), depth
        bool active = false;
    };
    void writeMarker(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t slot, uint32_t index, bool end, uint32_t value);

    VulkanContext* m_context = nullptr;
    Buffer m_buffer;
    std::vector<SlotRecord> m_slots;
    uint32_t m_maxZones = 0;
    uint32_t m_current = 0;
    uint16_t m_depth = 0;
    bool m_enabled = false;
    bool m_recording = false;
};

// CPU-only test of describeBreadcrumbs (--gpu-breadcrumb-test). 0 = passed.
int runBreadcrumbTest();

} // namespace gfx
