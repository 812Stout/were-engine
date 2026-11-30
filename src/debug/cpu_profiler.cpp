#include "debug/cpu_profiler.h"

#include "core/log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace prof {

namespace {

constexpr uint32_t kMaxDepth = 64;

uint64_t nowNs() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count());
}

struct Event {
    const char* name;
    uint64_t startNs;
    uint64_t endNs;
    uint16_t depth;
    bool idle;
};

struct OpenScope {
    const char* name;
    uint64_t startNs;
    bool idle;
};

struct ThreadState {
    std::mutex mutex;            // guards 'events' (owner thread vs. endFrame)
    std::vector<Event> events;   // scopes finished since the last endFrame
    std::string name;
    std::atomic<bool> alive{true};
    // Only touched by the owning thread:
    std::array<OpenScope, kMaxDepth> stack{};
    uint32_t depth = 0;
};

struct SmoothedStat {
    float avgMs = 0.0f;
    float maxMs = 0.0f;
    uint64_t lastFrame = 0;
};

struct Registry {
    std::mutex mutex;
    std::vector<std::shared_ptr<ThreadState>> threads;
    std::atomic<bool> enabled{true};
    std::unordered_map<uint64_t, SmoothedStat> smoothed; // endFrame thread only
};

Registry& registry() {
    static Registry r;
    return r;
}

// Marks the thread's state as finished when the thread exits; the data it recorded is still
// collected by the next endFrame.
struct ThreadHandle {
    std::shared_ptr<ThreadState> state;
    ~ThreadHandle() {
        if (state) state->alive.store(false, std::memory_order_relaxed);
    }
};

ThreadState& localState() {
    thread_local ThreadHandle handle;
    if (!handle.state) {
        handle.state = std::make_shared<ThreadState>();
        handle.state->name = core::currentThreadName();
        handle.state->events.reserve(256);
        Registry& r = registry();
        std::lock_guard lock(r.mutex);
        r.threads.push_back(handle.state);
    }
    return *handle.state;
}

uint64_t hashCombine(uint64_t seed, uint64_t value) {
    return seed ^ (value + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2));
}

struct Node {
    const char* name;
    int parent;
    uint16_t depth;
    bool idle;
    uint32_t calls;
    uint64_t ns;
    uint64_t key;
};

void emitNode(const std::vector<Node>& nodes, int index, CpuThreadFrame& out) {
    const Node& node = nodes[index];
    CpuScopeStat stat;
    stat.name = node.name;
    stat.depth = node.depth;
    stat.idle = node.idle;
    stat.calls = node.calls;
    stat.ms = static_cast<float>(node.ns) * 1e-6f;
    out.scopes.push_back(stat);
    for (int child = index + 1; child < static_cast<int>(nodes.size()); ++child)
        if (nodes[child].parent == index) emitNode(nodes, child, out);
}

// Idle time of a subtree without double counting nested idle scopes.
uint64_t idleNs(const std::vector<Node>& nodes, int index) {
    if (nodes[index].idle) return nodes[index].ns;
    uint64_t total = 0;
    for (int child = index + 1; child < static_cast<int>(nodes.size()); ++child)
        if (nodes[child].parent == index) total += idleNs(nodes, child);
    return total;
}

// Turns a flat list of finished scopes into a merged tree in display order.
CpuThreadFrame buildThreadFrame(const std::string& threadName, std::vector<Event>& events) {
    // Sorted by start time a parent always precedes its children.
    std::sort(events.begin(), events.end(), [](const Event& a, const Event& b) {
        return a.startNs != b.startNs ? a.startNs < b.startNs : a.depth < b.depth;
    });

    const uint64_t threadKey = std::hash<std::string>{}(threadName);
    std::vector<Node> nodes;
    std::array<int, kMaxDepth> stack{};
    uint32_t validDepth = 0;

    for (const Event& e : events) {
        // A scope whose parent is still running (not finished this frame) is shown as a root.
        const bool hasParent = e.depth > 0 && e.depth <= validDepth;
        const int parent = hasParent ? stack[e.depth - 1] : -1;
        const uint16_t depth = hasParent ? static_cast<uint16_t>(nodes[parent].depth + 1) : 0;

        int index = -1;
        for (int i = parent + 1; i < static_cast<int>(nodes.size()); ++i) {
            if (nodes[i].parent == parent && nodes[i].name == e.name) {
                index = i;
                break;
            }
        }
        if (index < 0) {
            const uint64_t parentKey = parent >= 0 ? nodes[parent].key : threadKey;
            index = static_cast<int>(nodes.size());
            nodes.push_back({e.name, parent, depth, e.idle, 0, 0,
                             hashCombine(parentKey, reinterpret_cast<uintptr_t>(e.name))});
        }
        nodes[index].calls += 1;
        nodes[index].ns += e.endNs - e.startNs;

        if (e.depth < kMaxDepth) {
            stack[e.depth] = index;
            validDepth = e.depth + 1u;
        }
    }

    CpuThreadFrame frame;
    frame.name = threadName;
    frame.scopes.reserve(nodes.size());
    uint64_t totalNs = 0, totalIdleNs = 0;
    for (int i = 0; i < static_cast<int>(nodes.size()); ++i) {
        if (nodes[i].parent != -1) continue;
        emitNode(nodes, i, frame);
        totalNs += nodes[i].ns;
        totalIdleNs += idleNs(nodes, i);
    }
    frame.totalMs = static_cast<float>(totalNs) * 1e-6f;
    frame.idleMs = static_cast<float>(totalIdleNs) * 1e-6f;

    // Attach smoothed statistics. emitNode preserves the node order within each subtree, so
    // the keys are recomputed along the same path to find each row's history.
    Registry& r = registry();
    std::array<uint64_t, kMaxDepth + 1> keyStack{};
    keyStack[0] = threadKey;
    for (CpuScopeStat& stat : frame.scopes) {
        const uint64_t key = hashCombine(keyStack[stat.depth], reinterpret_cast<uintptr_t>(stat.name));
        keyStack[stat.depth + 1] = key;
        SmoothedStat& s = r.smoothed[key];
        s.avgMs = s.lastFrame == 0 ? stat.ms : s.avgMs + (stat.ms - s.avgMs) * 0.08f;
        s.maxMs = std::max(stat.ms, s.maxMs * 0.995f);
        s.lastFrame = 1;
        stat.avgMs = s.avgMs;
        stat.maxMs = s.maxMs;
    }
    return frame;
}

} // namespace

CpuProfiler::CpuProfiler() : m_lastFrameEndNs(nowNs()) {}

CpuProfiler& CpuProfiler::get() {
    static CpuProfiler instance;
    return instance;
}

void CpuProfiler::setEnabled(bool enabled) { registry().enabled.store(enabled, std::memory_order_relaxed); }
bool CpuProfiler::enabled() const { return registry().enabled.load(std::memory_order_relaxed); }

bool CpuProfiler::beginScope(const char* name, bool idle) {
    if (!registry().enabled.load(std::memory_order_relaxed)) return false;
    ThreadState& state = localState();
    if (state.depth < kMaxDepth) state.stack[state.depth] = {name, nowNs(), idle};
    ++state.depth;
    return true;
}

void CpuProfiler::endScope() {
    const uint64_t end = nowNs();
    ThreadState& state = localState();
    if (state.depth == 0) return;
    --state.depth;
    if (state.depth >= kMaxDepth) return; // deeper than we track
    const OpenScope& open = state.stack[state.depth];
    std::lock_guard lock(state.mutex);
    state.events.push_back({open.name, open.startNs, end, static_cast<uint16_t>(state.depth), open.idle});
}

void CpuProfiler::endFrame() {
    const uint64_t now = nowNs();
    const float frameMs = static_cast<float>(now - m_lastFrameEndNs) * 1e-6f;
    m_lastFrameEndNs = now;

    // Frame time history and statistics.
    m_history[m_historyHead] = frameMs;
    m_historyHead = (m_historyHead + 1) % kHistorySize;
    m_historyCount = std::min(m_historyCount + 1, kHistorySize);
    float sum = 0.0f, lo = frameMs, hi = frameMs;
    for (size_t i = 0; i < m_historyCount; ++i) {
        const float v = m_history[(m_historyHead + kHistorySize - 1 - i) % kHistorySize];
        sum += v;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    m_averageMs = sum / static_cast<float>(m_historyCount);
    m_minMs = lo;
    m_maxMs = hi;

    m_frame.index += 1;
    m_frame.frameMs = frameMs;
    m_frame.threads.clear();

    // Snapshot the thread list, then drain each thread's finished scopes.
    Registry& r = registry();
    std::vector<std::shared_ptr<ThreadState>> threads;
    {
        std::lock_guard lock(r.mutex);
        threads = r.threads;
    }
    std::vector<Event> events;
    for (const std::shared_ptr<ThreadState>& state : threads) {
        events.clear();
        {
            std::lock_guard lock(state->mutex);
            events.swap(state->events);
        }
        if (!events.empty()) m_frame.threads.push_back(buildThreadFrame(state->name, events));
        // Hand the allocation back so steady-state frames do not allocate.
        events.clear();
        std::lock_guard lock(state->mutex);
        if (state->events.empty()) state->events.swap(events);
    }

    // Forget threads that have exited and have nothing left to report.
    {
        std::lock_guard lock(r.mutex);
        std::erase_if(r.threads, [](const std::shared_ptr<ThreadState>& state) {
            if (state->alive.load(std::memory_order_relaxed)) return false;
            std::lock_guard stateLock(state->mutex);
            return state->events.empty();
        });
    }
}

void CpuProfiler::resetFrameHistory() {
    m_history.fill(0.0f);
    m_historyHead = 0;
    m_historyCount = 0;
    m_averageMs = m_minMs = m_maxMs = 0.0f;
    m_lastFrameEndNs = nowNs();
}

void CpuProfiler::dumpToLog(const char* title) const {
    LOG_INFO("profile", "---- CPU profile: {} (frame {}, {:.2f} ms wall) ----", title, m_frame.index, m_frame.frameMs);
    for (const CpuThreadFrame& thread : m_frame.threads) {
        LOG_INFO("profile", "[{}] total {:.2f} ms ({:.2f} ms idle)", thread.name, thread.totalMs, thread.idleMs);
        for (const CpuScopeStat& scope : thread.scopes) {
            const std::string label = std::string(static_cast<size_t>(scope.depth) * 2 + 2, ' ') + scope.name;
            LOG_INFO("profile", "{:<44}{:>10.3f} ms  x{}{}", label, scope.ms, scope.calls, scope.idle ? "  (idle)" : "");
        }
    }
}

} // namespace prof
