#include "debug/gpu_profiler.h"

#include "core/assert.h"
#include "core/log.h"
#include "debug/debug_markers.h"
#include "renderer/gpu_breadcrumbs.h"
#include "renderer/vulkan_context.h"

#include <cstring>

namespace prof {

namespace {

constexpr VkQueryPipelineStatisticFlags kStatisticFlags =
    VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT | VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
    VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
constexpr uint32_t kStatisticCount = 5;
constexpr uint32_t kStatsScopes = static_cast<uint32_t>(StatsScope::Count);

} // namespace

const char* statsScopeName(StatsScope scope) {
    switch (scope) {
    case StatsScope::Shadows: return "Shadows";
    case StatsScope::Scene: return "Scene";
    default: return "?";
    }
}

void GpuProfiler::init(gfx::VulkanContext& context, uint32_t frameSlots, uint32_t maxScopesPerFrame) {
    SPZ_ASSERT(m_slots.empty());
    m_device = context.device;
    m_maxQueries = maxScopesPerFrame * 2;

    // timestampValidBits == 0 means the queue family cannot write timestamps at all.
    const uint32_t validBits = context.timestampValidBits;
    m_supported = validBits > 0 && context.properties.limits.timestampPeriod > 0.0f;
    m_statsSupported = context.pipelineStatisticsEnabled;
    if (!m_supported) LOG_WARN("profile", "GPU timestamps are not supported by this device/queue; GPU timings are disabled");
    if (!m_supported && !m_statsSupported) return;
    m_nsPerTick = static_cast<double>(context.properties.limits.timestampPeriod);
    m_timestampMask = validBits >= 64 ? ~0ull : ((1ull << validBits) - 1ull);

    m_slots.resize(frameSlots);
    for (uint32_t i = 0; i < frameSlots; ++i) {
        if (m_supported) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = m_maxQueries;
            VK_CHECK(vkCreateQueryPool(m_device, &info, nullptr, &m_slots[i].pool));
            dbg::setObjectName(VK_OBJECT_TYPE_QUERY_POOL, m_slots[i].pool, std::format("GPU Profiler Timestamps {}", i));
        }
        if (m_statsSupported) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            info.queryCount = kStatsScopes;
            info.pipelineStatistics = kStatisticFlags;
            VK_CHECK(vkCreateQueryPool(m_device, &info, nullptr, &m_slots[i].statsPool));
            dbg::setObjectName(VK_OBJECT_TYPE_QUERY_POOL, m_slots[i].statsPool, std::format("Pipeline Statistics {}", i));
        }
        m_slots[i].scopes.reserve(maxScopesPerFrame);
    }
    m_readback.resize(static_cast<size_t>(m_maxQueries) * 2);
    m_histories.reserve(maxScopesPerFrame);
    LOG_INFO("profile", "GPU profiler: {} timestamp queries per frame, {} valid bits, {} ns per tick, pipeline "
             "statistics {}",
             m_maxQueries, validBits, m_nsPerTick, m_statsSupported ? "available" : "unavailable");
}

void GpuProfiler::shutdown() {
    for (Slot& slot : m_slots) {
        if (slot.pool) vkDestroyQueryPool(m_device, slot.pool, nullptr);
        if (slot.statsPool) vkDestroyQueryPool(m_device, slot.statsPool, nullptr);
    }
    m_slots.clear();
    m_results.clear();
    m_histories.clear();
    m_supported = false;
    m_statsSupported = false;
    m_recording = false;
}

uint32_t GpuProfiler::historyIndex(const char* name, uint16_t depth) {
    // The scope set is small and stable; a linear search beats any map here.
    for (uint32_t i = 0; i < m_histories.size(); ++i)
        if (m_histories[i].name == name && m_histories[i].depth == depth) return i;
    GpuScopeHistory history;
    history.name = name;
    history.depth = depth;
    m_histories.push_back(history);
    return static_cast<uint32_t>(m_histories.size() - 1);
}

void GpuProfiler::collect(Slot& slot) {
    // --- timestamps ----------------------------------------------------------------------------
    if (slot.pool && slot.queryCount > 0) {
        // 64-bit results, each followed by a 64-bit availability word. No WAIT bit: never blocks.
        const VkResult result =
            vkGetQueryPoolResults(m_device, slot.pool, 0, slot.queryCount, slot.queryCount * 2 * sizeof(uint64_t),
                                  m_readback.data(), 2 * sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (result != VK_SUCCESS && result != VK_NOT_READY) {
            LOG_WARN("profile", "vkGetQueryPoolResults failed: {}", gfx::vkResultToString(result));
        } else {
            m_results.clear();
            float frameMs = 0.0f;
            for (const Scope& scope : slot.scopes) {
                const bool available = m_readback[scope.startQuery * 2 + 1] != 0 && m_readback[scope.endQuery * 2 + 1] != 0;
                if (!available) continue; // not finished yet (should not happen after the fence) - skip
                const uint64_t start = m_readback[scope.startQuery * 2] & m_timestampMask;
                const uint64_t end = m_readback[scope.endQuery * 2] & m_timestampMask;
                // Masked subtraction stays correct across one counter wrap.
                const uint64_t ticks = (end - start) & m_timestampMask;

                GpuScopeResult out;
                out.name = scope.name;
                out.depth = scope.depth;
                out.ms = static_cast<float>(static_cast<double>(ticks) * m_nsPerTick * 1e-6);
                out.history = historyIndex(scope.name, scope.depth);
                GpuScopeHistory& history = m_histories[out.history];
                history.avgMs = history.avgMs == 0.0f ? out.ms : history.avgMs + (out.ms - history.avgMs) * 0.08f;
                history.samples[history.head] = out.ms;
                history.head = (history.head + 1) % kGpuHistorySize;
                out.avgMs = history.avgMs;

                if (scope.depth == 0) frameMs += out.ms;
                m_results.push_back(out);
            }
            m_frameMs = frameMs;
            m_averageFrameMs =
                m_averageFrameMs == 0.0f ? frameMs : m_averageFrameMs + (frameMs - m_averageFrameMs) * 0.08f;
        }
    }

    // --- pipeline statistics --------------------------------------------------------------------
    if (slot.statsPool) {
        for (uint32_t s = 0; s < kStatsScopes; ++s) {
            if (!slot.statsWritten[s]) {
                m_stats[s].valid = false;
                continue;
            }
            uint64_t values[kStatisticCount + 1] = {};
            const VkResult result = vkGetQueryPoolResults(m_device, slot.statsPool, s, 1, sizeof(values), values,
                                                          sizeof(values),
                                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
            if ((result != VK_SUCCESS && result != VK_NOT_READY) || values[kStatisticCount] == 0) continue;
            // Results come in the order of the flag bits.
            PipelineStatistics& out = m_stats[s];
            out.inputVertices = values[0];
            out.inputPrimitives = values[1];
            out.vertexInvocations = values[2];
            out.clippingPrimitives = values[3];
            out.fragmentInvocations = values[4];
            out.valid = true;
        }
    }
}

float GpuProfiler::averageMs(const char* name) const {
    for (const GpuScopeResult& result : m_results)
        if (std::strcmp(result.name, name) == 0) return result.avgMs;
    return 0.0f;
}

void GpuProfiler::beginFrame(uint32_t slotIndex) {
    m_recording = false;
    if (m_slots.empty()) return;
    SPZ_ASSERT(slotIndex < m_slots.size());
    m_current = slotIndex;
    Slot& slot = m_slots[slotIndex];

    if (slot.pending) collect(slot);
    slot.pending = false;
    slot.scopes.clear();
    slot.queryCount = 0;
    slot.statsWritten.fill(false);
    m_depth = 0;
    m_recording = true;
    if (!enabled()) {
        m_results.clear();
        m_frameMs = 0.0f;
    }
    if (!statisticsEnabled())
        for (PipelineStatistics& stats : m_stats) stats.valid = false;
}

void GpuProfiler::resetQueries(VkCommandBuffer cmd) {
    if (!m_recording) return;
    const Slot& slot = m_slots[m_current];
    if (enabled()) vkCmdResetQueryPool(cmd, slot.pool, 0, m_maxQueries);
    if (statisticsEnabled()) vkCmdResetQueryPool(cmd, slot.statsPool, 0, kStatsScopes);
}

int GpuProfiler::beginScope(VkCommandBuffer cmd, const char* name) {
    if (!m_recording || !enabled()) return -1;
    Slot& slot = m_slots[m_current];
    if (slot.queryCount + 2 > m_maxQueries) return -1; // out of queries: silently drop the scope

    const int id = static_cast<int>(slot.scopes.size());
    slot.scopes.push_back({name, m_depth, slot.queryCount, slot.queryCount + 1});
    slot.queryCount += 2;
    ++m_depth;
    // BOTTOM_OF_PIPE: the timestamp is taken once all previously submitted commands completed.
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.pool, slot.scopes[id].startQuery);
    return id;
}

void GpuProfiler::endScope(VkCommandBuffer cmd, int id) {
    if (id < 0 || !m_recording) return;
    Slot& slot = m_slots[m_current];
    SPZ_ASSERT(id < static_cast<int>(slot.scopes.size()) && m_depth > 0);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot.pool, slot.scopes[id].endQuery);
    --m_depth;
}

void GpuProfiler::beginStatistics(VkCommandBuffer cmd, StatsScope scope) {
    if (!m_recording || !statisticsEnabled()) return;
    vkCmdBeginQuery(cmd, m_slots[m_current].statsPool, static_cast<uint32_t>(scope), 0);
}

void GpuProfiler::endStatistics(VkCommandBuffer cmd, StatsScope scope) {
    if (!m_recording || !statisticsEnabled()) return;
    vkCmdEndQuery(cmd, m_slots[m_current].statsPool, static_cast<uint32_t>(scope));
    m_slots[m_current].statsWritten[static_cast<size_t>(scope)] = true;
}

void GpuProfiler::endFrame() {
    if (!m_recording) return;
    SPZ_ASSERT_MSG(m_depth == 0, "unbalanced GPU profiler scopes");
    Slot& slot = m_slots[m_current];
    bool anyStats = false;
    for (bool written : slot.statsWritten) anyStats = anyStats || written;
    slot.pending = slot.queryCount > 0 || anyStats;
    m_recording = false;
}

void GpuProfiler::dumpToLog(const char* title) const {
    if (!m_supported) {
        LOG_INFO("profile", "---- GPU profile: {} - timestamps unsupported ----", title);
        return;
    }
    LOG_INFO("profile", "---- GPU profile: {} ({:.3f} ms) ----", title, m_frameMs);
    for (const GpuScopeResult& scope : m_results) {
        const std::string label = std::string(static_cast<size_t>(scope.depth) * 2 + 2, ' ') + scope.name;
        LOG_INFO("profile", "{:<44}{:>10.3f} ms  (avg {:.3f})", label, scope.ms, scope.avgMs);
    }
    for (uint32_t s = 0; s < kStatsScopes; ++s) {
        const PipelineStatistics& stats = m_stats[s];
        if (!stats.valid) continue;
        LOG_INFO("profile", "  pipeline statistics [{}]: {} IA vertices, {} IA primitives, {} VS invocations, {} "
                 "clipped primitives, {} FS invocations",
                 statsScopeName(static_cast<StatsScope>(s)), stats.inputVertices, stats.inputPrimitives,
                 stats.vertexInvocations, stats.clippingPrimitives, stats.fragmentInvocations);
    }
}

GpuZone::GpuZone(GpuProfiler& profiler, VkCommandBuffer cmd, const char* name, const glm::vec4& color)
    : m_profiler(profiler), m_cmd(cmd) {
    dbg::beginLabel(cmd, name, color);
    gfx::gpuCheckpoint(cmd, name); // GPU hang diagnostics: the last zone the GPU reached
    if (gfx::GpuBreadcrumbs* breadcrumbs = profiler.breadcrumbs()) m_breadcrumb = breadcrumbs->beginZone(cmd, name);
    m_id = profiler.beginScope(cmd, name);
}

GpuZone::~GpuZone() {
    m_profiler.endScope(m_cmd, m_id);
    if (gfx::GpuBreadcrumbs* breadcrumbs = m_profiler.breadcrumbs()) breadcrumbs->endZone(m_cmd, m_breadcrumb);
    dbg::endLabel(m_cmd);
}

} // namespace prof
