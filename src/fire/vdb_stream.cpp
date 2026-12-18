#include "fire/vdb_stream.h"

#include <algorithm>
#include <functional>
#include <string_view>

namespace fire {

uint64_t vdbSequenceHash(const FireEmitter& e) {
    uint64_t hash = 1469598103934665603ull; // FNV-1a
    const auto add = [&hash](const void* data, size_t size) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    };
    const auto text = [&add](const std::string& s) { add(s.c_str(), s.size() + 1); };
    const std::u8string path = e.path.u8string();
    add(path.data(), path.size() + 1);
    text(e.densityGrid);
    text(e.temperatureGrid);
    text(e.flameGrid);
    const float values[2] = {e.ambientTemperature, e.temperatureRange};
    add(values, sizeof(values));
    const unsigned char zUp = e.zUp ? 1 : 0;
    add(&zUp, 1);
    return hash;
}

VdbStream::~VdbStream() {
    {
        const std::lock_guard lock(m_mutex);
        m_stop = true;
        m_wanted.clear();
    }
    m_wake.notify_all();
    for (std::thread& thread : m_threads) thread.join();
}

void VdbStream::start() {
    // Two: one reads while the other converts; more would compete with the engine's own threads.
    for (int i = 0; i < 2; ++i) m_threads.emplace_back([this] { worker(); });
}

void VdbStream::want(std::vector<Request> requests) {
    {
        const std::lock_guard lock(m_mutex);
        if (m_threads.empty() && !requests.empty()) start();
        std::erase_if(m_finished, [&](const auto& entry) {
            return std::none_of(requests.begin(), requests.end(), [&](const Request& r) { return r.key == entry.first; });
        });
        std::erase_if(requests, [&](const Request& r) {
            return m_finished.contains(r.key) || std::find(m_loading.begin(), m_loading.end(), r.key) != m_loading.end();
        });
        m_wanted = std::move(requests);
        if (m_wanted.empty()) return;
    }
    m_wake.notify_all();
}

bool VdbStream::take(const VdbKey& key, Result& out) {
    const std::lock_guard lock(m_mutex);
    const auto it = m_finished.find(key);
    if (it == m_finished.end()) return false;
    out = std::move(it->second);
    m_finished.erase(it);
    return true;
}

size_t VdbStream::pendingBytes() const {
    const std::lock_guard lock(m_mutex);
    size_t bytes = 0;
    for (const auto& [key, result] : m_finished)
        if (result.frame) bytes += result.frame->bytes();
    return bytes;
}

bool VdbStream::idle() const {
    const std::lock_guard lock(m_mutex);
    return m_wanted.empty() && m_loading.empty();
}

void VdbStream::worker() {
    std::unique_lock lock(m_mutex);
    for (;;) {
        m_wake.wait(lock, [this] { return m_stop || !m_wanted.empty(); });
        if (m_stop) return;
        Request request = std::move(m_wanted.front());
        m_wanted.erase(m_wanted.begin());
        m_loading.push_back(request.key);
        lock.unlock();

        Result result;
        auto frame = std::make_shared<VdbFrame>();
        if (loadVdbFrame(request.file, request.emitter, *frame, result.error)) result.frame = std::move(frame);

        lock.lock();
        std::erase(m_loading, request.key);
        m_finished[request.key] = std::move(result);
    }
}

} // namespace fire
