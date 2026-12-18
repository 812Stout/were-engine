#include "renderer/gpu_breadcrumbs.h"

#include "core/log.h"
#include "debug/debug_markers.h"
#include "renderer/vulkan_context.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <format>

namespace gfx {

namespace {

constexpr VkDeviceSize kMarkerBytes = sizeof(uint32_t);

uint32_t sequenceFor(uint64_t frameNumber) { return static_cast<uint32_t>(frameNumber % 0xFFFFFFFEull) + 1u; }

} // namespace

std::string describeBreadcrumbs(const std::vector<BreadcrumbFrame>& input) {
    std::vector<BreadcrumbFrame> frames = input;
    std::sort(frames.begin(), frames.end(), [](const BreadcrumbFrame& a, const BreadcrumbFrame& b) { return a.frameNumber < b.frameNumber; });
    std::string text;
    for (const BreadcrumbFrame& frame : frames) {
        if (frame.zones.empty()) continue;
        std::vector<size_t> done, running, notStarted;
        for (size_t i = 0; i < frame.zones.size(); ++i) {
            const BreadcrumbZone& z = frame.zones[i];
            if (z.end == frame.sequence) done.push_back(i);
            else if (z.begin == frame.sequence) running.push_back(i);
            else notStarted.push_back(i);
        }
        if (!text.empty()) text += "\n";
        if (running.empty() && notStarted.empty()) {
            text += std::format("frame {}: all {} GPU passes completed", frame.frameNumber, frame.zones.size());
            continue;
        }
        // The pass most likely stuck: the first unfinished zone the GPU reached, descending into the
        // zones nested in it that it also reached (a parent zone stays open while its children run).
        std::string stuck = "(none reached)";
        if (!running.empty()) {
            size_t index = running.front();
            stuck = "'" + frame.zones[index].name + "'";
            for (size_t r = 1; r < running.size(); ++r) {
                const size_t next = running[r];
                if (frame.zones[next].depth <= frame.zones[index].depth) break;
                bool nested = true; // every zone between them must be deeper than the parent
                for (size_t k = index + 1; k < next; ++k)
                    if (frame.zones[k].depth <= frame.zones[index].depth) nested = false;
                if (!nested) break;
                index = next;
                stuck += " > '" + frame.zones[index].name + "'";
            }
        }
        const auto names = [&](const std::vector<size_t>& list, size_t limit) {
            std::string out;
            for (size_t i = 0; i < list.size() && i < limit; ++i) out += (i ? ", " : "") + frame.zones[list[i]].name;
            if (list.size() > limit) out += std::format(", ... ({} more)", list.size() - limit);
            return out.empty() ? std::string("none") : out;
        };
        text += std::format("frame {}: GPU STOPPED IN {} | still running: {} | completed: {} of {} | not started: {}", frame.frameNumber, stuck,
                            names(running, 8), done.size(), frame.zones.size(), names(notStarted, 12));
        text += " | completed passes: " + names(done, frame.zones.size());
    }
    return text;
}

void GpuBreadcrumbs::init(VulkanContext& context, uint32_t frameSlots, uint32_t maxZones) {
    m_context = &context;
    m_enabled = false;
    if (!context.bufferMarkersEnabled) {
        LOG_INFO("gpu", "GPU breadcrumbs unavailable (VK_AMD_buffer_marker not offered): a hang report cannot name the pass");
        return;
    }
    m_maxZones = maxZones;
    m_slots.assign(frameSlots, {});
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = static_cast<VkDeviceSize>(frameSlots) * maxZones * 2 * kMarkerBytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo alloc{};
    alloc.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    alloc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    // Host memory the CPU reads without a flush or invalidate, also after a device loss.
    alloc.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VmaAllocationInfo result{};
    if (vmaCreateBuffer(context.allocator, &info, &alloc, &m_buffer.handle, &m_buffer.allocation, &result) != VK_SUCCESS) {
        LOG_WARN("gpu", "GPU breadcrumbs: could not allocate the marker buffer; hang reports will not name the pass");
        m_buffer = {};
        return;
    }
    m_buffer.size = info.size;
    m_buffer.mapped = result.pMappedData;
    vmaSetAllocationName(context.allocator, m_buffer.allocation, "GPU Breadcrumbs");
    dbg::setObjectName(VK_OBJECT_TYPE_BUFFER, m_buffer.handle, "GPU Breadcrumbs");
    std::memset(m_buffer.mapped, 0, static_cast<size_t>(info.size));
    m_enabled = true;
    LOG_INFO("gpu", "GPU breadcrumbs enabled: every pass marks its start and completion in host memory ({} zones per frame, {} "
             "frames); a GPU hang report names the pass the GPU stopped in",
             maxZones, frameSlots);
}

void GpuBreadcrumbs::shutdown() {
    if (m_context && m_buffer.handle) destroyBuffer(*m_context, m_buffer);
    m_buffer = {};
    m_slots.clear();
    m_enabled = false;
    m_recording = false;
}

void GpuBreadcrumbs::beginFrame(uint32_t slot, uint64_t frameNumber) {
    m_recording = false;
    if (!m_enabled || slot >= m_slots.size()) return;
    m_current = slot;
    SlotRecord& record = m_slots[slot];
    record.frameNumber = frameNumber;
    record.sequence = sequenceFor(frameNumber);
    record.zones.clear();
    record.active = true;
    // The slot's previous submission has finished (its fence was waited on): its markers are free.
    std::memset(static_cast<uint32_t*>(m_buffer.mapped) + static_cast<size_t>(slot) * m_maxZones * 2, 0,
                static_cast<size_t>(m_maxZones) * 2 * kMarkerBytes);
    m_depth = 0;
    m_recording = true;
}

void GpuBreadcrumbs::writeMarker(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, uint32_t slot, uint32_t index, bool end,
                                 uint32_t value) {
    const VkDeviceSize offset = (static_cast<VkDeviceSize>(slot) * m_maxZones * 2 + (end ? m_maxZones : 0u) + index) * kMarkerBytes;
    if (vkCmdWriteBufferMarker2AMD) {
        vkCmdWriteBufferMarker2AMD(cmd, stage, m_buffer.handle, offset, value);
    } else {
        const VkPipelineStageFlagBits legacy =
            stage == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        vkCmdWriteBufferMarkerAMD(cmd, legacy, m_buffer.handle, offset, value);
    }
}

int GpuBreadcrumbs::beginZone(VkCommandBuffer cmd, const char* name) {
    if (!m_recording) return -1;
    SlotRecord& record = m_slots[m_current];
    if (record.zones.size() >= m_maxZones) return -1;
    const int id = static_cast<int>(record.zones.size());
    record.zones.emplace_back(name ? name : "?", m_depth);
    ++m_depth;
    // Written when the GPU's command processor reaches the zone.
    writeMarker(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_current, static_cast<uint32_t>(id), false, record.sequence);
    return id;
}

void GpuBreadcrumbs::endZone(VkCommandBuffer cmd, int id) {
    if (id < 0 || !m_recording) return;
    if (m_depth > 0) --m_depth;
    // Written once every command recorded before it has completed.
    writeMarker(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_current, static_cast<uint32_t>(id), true, m_slots[m_current].sequence);
}

std::vector<BreadcrumbFrame> GpuBreadcrumbs::snapshot() const {
    std::vector<BreadcrumbFrame> frames;
    if (!m_enabled || !m_buffer.mapped) return frames;
    const volatile uint32_t* markers = static_cast<const volatile uint32_t*>(m_buffer.mapped);
    for (uint32_t slot = 0; slot < m_slots.size(); ++slot) {
        const SlotRecord& record = m_slots[slot];
        if (!record.active || record.zones.empty()) continue;
        BreadcrumbFrame frame;
        frame.frameNumber = record.frameNumber;
        frame.sequence = record.sequence;
        const size_t base = static_cast<size_t>(slot) * m_maxZones * 2;
        for (size_t i = 0; i < record.zones.size(); ++i) {
            BreadcrumbZone zone;
            zone.name = record.zones[i].first;
            zone.depth = record.zones[i].second;
            zone.begin = markers[base + i];
            zone.end = markers[base + m_maxZones + i];
            frame.zones.push_back(std::move(zone));
        }
        frames.push_back(std::move(frame));
    }
    return frames;
}

// --- CPU-only test -------------------------------------------------------------------------------------
namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
}
BreadcrumbZone zone(const char* name, uint16_t depth, uint32_t begin, uint32_t end) { return {name, depth, begin, end}; }
} // namespace

int runBreadcrumbTest() {
    std::printf("GPU breadcrumb test (CPU only)\n");
    check(describeBreadcrumbs({}).empty(), "no frames: empty report");

    BreadcrumbFrame complete{100, 101, {zone("Frame", 0, 101, 101), zone("Path Tracing", 1, 101, 101), zone("DLSS Ray Reconstruction", 1, 101, 101)}};
    std::string r = describeBreadcrumbs({complete});
    check(r.find("all 3 GPU passes completed") != std::string::npos && r.find("STOPPED") == std::string::npos, "a finished frame: completed");

    // The shape of a hang inside the path tracer's ray dispatch (frame 77253, sequence 77254).
    BreadcrumbFrame hung{77253, 77254,
                         {zone("Weather Prepare", 0, 77254, 77254), zone("Path Tracing", 0, 77254, 0), zone("Ray Dispatch", 1, 77254, 0),
                          zone("DLSS Ray Reconstruction", 0, 0, 0), zone("Weather Composite", 0, 0, 0)}};
    r = describeBreadcrumbs({hung});
    check(r.find("GPU STOPPED IN 'Path Tracing' > 'Ray Dispatch'") != std::string::npos, "hung frame: names the stuck pass with its parent (" + r + ")");
    check(r.find("completed: 1 of 5") != std::string::npos && r.find("not started: DLSS Ray Reconstruction, Weather Composite") != std::string::npos,
          "hung frame: completed count and passes not started");

    // Stale markers of the slot's earlier frame (sequence 77252) are not this frame's.
    BreadcrumbFrame stale{77253, 77254, {zone("Weather Prepare", 0, 77252, 77252), zone("Path Tracing", 0, 77252, 77252)}};
    r = describeBreadcrumbs({stale});
    check(r.find("(none reached)") != std::string::npos && r.find("not started: Weather Prepare, Path Tracing") != std::string::npos,
          "markers from an earlier frame count as not started");

    // Two frames in flight: the older completed, the newer stuck; the report lists them oldest first.
    BreadcrumbFrame older{77252, 77253, {zone("Path Tracing", 0, 77253, 77253)}};
    r = describeBreadcrumbs({hung, older});
    check(r.find("frame 77252: all 1 GPU passes completed\nframe 77253: GPU STOPPED") == 0, "two frames: oldest first, stuck one identified");

    // Sibling passes both reached (no barrier between them): the first one is reported as stuck.
    BreadcrumbFrame siblings{5, 6, {zone("Sky View", 0, 6, 0), zone("Cloud Shadow Map", 0, 6, 0)}};
    r = describeBreadcrumbs({siblings});
    check(r.find("GPU STOPPED IN 'Sky View' |") != std::string::npos && r.find("still running: Sky View, Cloud Shadow Map") != std::string::npos,
          "overlapping siblings: the first reached is named, both listed as running");

    BreadcrumbFrame rr{8, 9, {zone("Ray Dispatch", 1, 9, 9), zone("DLSS Ray Reconstruction", 1, 9, 0),
        zone("RR Input Transitions", 2, 9, 9), zone("RR NGX Commands", 2, 9, 0), zone("RR Output Transition", 2, 0, 0)}};
    r = describeBreadcrumbs({rr});
    check(r.find("completed passes: Ray Dispatch, RR Input Transitions") != std::string::npos,
          "NGX region report preserves exact completed pre-NGX boundaries");
    rr.zones[2].end = 0;
    rr.zones[3].begin = 0;
    r = describeBreadcrumbs({rr});
    check(r.find("not started: RR NGX Commands, RR Output Transition") != std::string::npos,
          "pre-NGX transition stall distinguished from NGX commands");
    rr.zones[2].end = rr.zones[3].begin = rr.zones[3].end = rr.zones[4].begin = 9;
    r = describeBreadcrumbs({rr});
    check(r.find("completed passes: Ray Dispatch, RR Input Transitions, RR NGX Commands") != std::string::npos,
          "post-NGX transition stall retains NGX completion evidence");
    std::printf("GPU breadcrumb test: %d of %d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}

} // namespace gfx
