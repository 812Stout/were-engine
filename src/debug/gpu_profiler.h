// GPU timing with Vulkan timestamp queries, plus optional pipeline statistics.
//
// Each frame slot (frame in flight) owns its query pools. Scopes write a timestamp at begin
// and end; the values are read back the next time the same slot is used, i.e. after the
// renderer has already waited on that slot's fence for its own reasons. Reading never waits on
// the GPU (no VK_QUERY_RESULT_WAIT_BIT), so profiling cannot stall the frame; results are
// simply a couple of frames old. Availability is checked per query and unavailable scopes are
// dropped. Every scope keeps a frame-time history for graphs.
#pragma once

#include "renderer/vk_common.h"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace gfx {
class VulkanContext;
class GpuBreadcrumbs;
}

namespace prof {

constexpr size_t kGpuHistorySize = 240;

struct GpuScopeResult {
    const char* name = "";
    uint16_t depth = 0;
    float ms = 0.0f;
    float avgMs = 0.0f;     // exponential moving average
    uint32_t history = 0;   // index into GpuProfiler::histories()
};

struct GpuScopeHistory {
    const char* name = "";
    uint16_t depth = 0;
    float avgMs = 0.0f;
    std::array<float, kGpuHistorySize> samples{};
    size_t head = 0; // index of the oldest sample
};

// Counters from a VK_QUERY_TYPE_PIPELINE_STATISTICS query.
struct PipelineStatistics {
    uint64_t inputVertices = 0;       // input assembly vertices
    uint64_t inputPrimitives = 0;     // input assembly primitives
    uint64_t vertexInvocations = 0;   // vertex shader invocations (after post-transform cache)
    uint64_t clippingPrimitives = 0;  // primitives output by clipping (sent to the rasterizer)
    uint64_t fragmentInvocations = 0; // fragment shader invocations
    bool valid = false;
};

enum class StatsScope : uint32_t { Shadows, Scene, Count };
const char* statsScopeName(StatsScope scope);

class GpuProfiler {
public:
    void init(gfx::VulkanContext& context, uint32_t frameSlots, uint32_t maxScopesPerFrame = 64);
    void shutdown();

    // False when the device's graphics queue cannot write timestamps.
    bool supported() const { return m_supported; }
    bool statisticsSupported() const { return m_statsSupported; }
    void setEnabled(bool enabled) { m_enabled = enabled; }
    bool enabled() const { return m_enabled && m_supported; }
    void setStatisticsEnabled(bool enabled) { m_statsEnabled = enabled; }
    bool statisticsEnabled() const { return m_statsEnabled && m_statsSupported; }

    // Call once the slot's previous submission is known to have finished (after its fence).
    // Collects that submission's timings and starts a new set of scopes.
    void beginFrame(uint32_t slot);
    // First command of the frame's command buffer, outside of any render pass.
    void resetQueries(VkCommandBuffer cmd);
    // Returns a scope id, or -1 if the scope is not being recorded.
    int beginScope(VkCommandBuffer cmd, const char* name);
    void endScope(VkCommandBuffer cmd, int id);
    // Pipeline statistics around a group of passes; must be outside of rendering passes.
    void beginStatistics(VkCommandBuffer cmd, StatsScope scope);
    void endStatistics(VkCommandBuffer cmd, StatsScope scope);
    void endFrame();

    // Most recently collected results in begin order; depth gives the nesting.
    const std::vector<GpuScopeResult>& results() const { return m_results; }
    const std::vector<GpuScopeHistory>& histories() const { return m_histories; }
    const PipelineStatistics& statistics(StatsScope scope) const { return m_stats[static_cast<size_t>(scope)]; }
    // Sum of the top-level scopes of the most recently collected frame.
    float frameMs() const { return m_frameMs; }
    float averageFrameMs() const { return m_averageFrameMs; }
    // Average of a named scope (any depth), 0 if it did not run recently.
    float averageMs(const char* name) const;

    void dumpToLog(const char* title) const;

    // GPU breadcrumbs written by every GpuZone (null: none). Not owned.
    void setBreadcrumbs(gfx::GpuBreadcrumbs* breadcrumbs) { m_breadcrumbs = breadcrumbs; }
    gfx::GpuBreadcrumbs* breadcrumbs() const { return m_breadcrumbs; }

private:
    struct Scope {
        const char* name;
        uint16_t depth;
        uint32_t startQuery;
        uint32_t endQuery;
    };
    struct Slot {
        VkQueryPool pool = VK_NULL_HANDLE;
        VkQueryPool statsPool = VK_NULL_HANDLE;
        std::vector<Scope> scopes;
        uint32_t queryCount = 0;
        std::array<bool, static_cast<size_t>(StatsScope::Count)> statsWritten{};
        bool pending = false; // submitted with queries that have not been read yet
    };

    void collect(Slot& slot);
    uint32_t historyIndex(const char* name, uint16_t depth);

    VkDevice m_device = VK_NULL_HANDLE;
    std::vector<Slot> m_slots;
    std::vector<uint64_t> m_readback; // (value, availability) pairs
    uint32_t m_maxQueries = 0;
    uint32_t m_current = 0;
    uint16_t m_depth = 0;
    bool m_supported = false;
    bool m_statsSupported = false;
    bool m_enabled = true;
    bool m_statsEnabled = true;
    bool m_recording = false;
    double m_nsPerTick = 1.0;
    uint64_t m_timestampMask = ~0ull;

    std::vector<GpuScopeResult> m_results;
    std::vector<GpuScopeHistory> m_histories;
    std::array<PipelineStatistics, static_cast<size_t>(StatsScope::Count)> m_stats{};
    float m_frameMs = 0.0f;
    float m_averageFrameMs = 0.0f;
    gfx::GpuBreadcrumbs* m_breadcrumbs = nullptr;
};

// RAII GPU region: a debug-utils label (visible in RenderDoc) plus a timestamp scope.
class GpuZone {
public:
    GpuZone(GpuProfiler& profiler, VkCommandBuffer cmd, const char* name, const glm::vec4& color = glm::vec4(1.0f));
    ~GpuZone();
    GpuZone(const GpuZone&) = delete;
    GpuZone& operator=(const GpuZone&) = delete;

private:
    GpuProfiler& m_profiler;
    VkCommandBuffer m_cmd;
    int m_id;
    int m_breadcrumb = -1;
};

} // namespace prof
