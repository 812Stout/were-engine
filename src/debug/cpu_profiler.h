// Hierarchical CPU profiler.
//
//   CPU_PROFILE_SCOPE("Name")       - times the enclosing block; scopes nest to form a tree
//   CPU_PROFILE_IDLE_SCOPE("Name")  - same, but marks the time as waiting (vsync, GPU fences)
//                                     so it can be separated from real CPU work
//   CPU_PROFILE_FUNCTION()          - scope named after the current function
//
// Every thread records into its own buffer (one uncontended lock per finished scope), so
// worker threads show up as separate trees. CpuProfiler::endFrame() is called once per frame
// on the main thread; it collects all threads' scopes into an aggregated snapshot that the
// overlay displays and that can be dumped to the log. Scope names must be string literals
// (or otherwise outlive the profiler): only the pointer is stored.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace prof {

// One row of a thread's aggregated scope tree (pre-order). Repeated scopes with the same name
// under the same parent are merged into a single row.
struct CpuScopeStat {
    const char* name = "";
    uint16_t depth = 0;
    bool idle = false;
    uint32_t calls = 0;
    float ms = 0.0f;     // this frame
    float avgMs = 0.0f;  // exponential moving average
    float maxMs = 0.0f;  // slowly decaying peak
};

struct CpuThreadFrame {
    std::string name;
    std::vector<CpuScopeStat> scopes;
    float totalMs = 0.0f; // sum of root scopes
    float idleMs = 0.0f;  // part of totalMs spent in idle scopes
};

struct CpuFrame {
    uint64_t index = 0;
    float frameMs = 0.0f; // wall time between the last two endFrame() calls
    std::vector<CpuThreadFrame> threads;
};

class CpuProfiler {
public:
    static constexpr size_t kHistorySize = 240;

    static CpuProfiler& get();

    void setEnabled(bool enabled);
    bool enabled() const;

    // Returns false if the scope was not recorded (profiler disabled); pass the result to endScope.
    bool beginScope(const char* name, bool idle = false);
    void endScope();

    // Main thread, once per frame (or once after a loading phase).
    void endFrame();
    // Forgets the frame-time history (e.g. after start-up, whose single long "frame" would
    // otherwise distort the average for the next few hundred frames).
    void resetFrameHistory();

    // The following are valid on the thread that calls endFrame().
    const CpuFrame& lastFrame() const { return m_frame; }
    const std::array<float, kHistorySize>& frameHistory() const { return m_history; }
    size_t historyHead() const { return m_historyHead; } // index of the oldest sample
    float averageFrameMs() const { return m_averageMs; }
    float minFrameMs() const { return m_minMs; }
    float maxFrameMs() const { return m_maxMs; }
    float fps() const { return m_averageMs > 0.0f ? 1000.0f / m_averageMs : 0.0f; }

    // Writes the last snapshot (all threads) to the log.
    void dumpToLog(const char* title) const;

private:
    CpuProfiler();

    CpuFrame m_frame;
    std::array<float, kHistorySize> m_history{};
    size_t m_historyHead = 0;
    size_t m_historyCount = 0;
    float m_averageMs = 0.0f;
    float m_minMs = 0.0f;
    float m_maxMs = 0.0f;
    uint64_t m_lastFrameEndNs = 0;
};

class CpuScope {
public:
    explicit CpuScope(const char* name, bool idle = false)
        : m_recorded(CpuProfiler::get().beginScope(name, idle)) {}
    ~CpuScope() {
        if (m_recorded) CpuProfiler::get().endScope();
    }
    CpuScope(const CpuScope&) = delete;
    CpuScope& operator=(const CpuScope&) = delete;

private:
    bool m_recorded;
};

} // namespace prof

#define SPZ_PROFILE_CONCAT_INNER(a, b) a##b
#define SPZ_PROFILE_CONCAT(a, b) SPZ_PROFILE_CONCAT_INNER(a, b)

#if SPZ_ENABLE_PROFILING
#define CPU_PROFILE_SCOPE(name) ::prof::CpuScope SPZ_PROFILE_CONCAT(spzCpuScope_, __LINE__)(name)
#define CPU_PROFILE_IDLE_SCOPE(name) ::prof::CpuScope SPZ_PROFILE_CONCAT(spzCpuScope_, __LINE__)(name, true)
#define CPU_PROFILE_FUNCTION() CPU_PROFILE_SCOPE(__FUNCTION__)
#else
#define CPU_PROFILE_SCOPE(name) ((void)0)
#define CPU_PROFILE_IDLE_SCOPE(name) ((void)0)
#define CPU_PROFILE_FUNCTION() ((void)0)
#endif
