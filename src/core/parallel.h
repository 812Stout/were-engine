// Minimal fork-join helper for loading-time work (texture decoding).
#pragma once

#include "core/log.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace core {

// Runs fn(index) for every index in [0, count) on up to 'threads' worker threads and waits.
// The first exception thrown by any call is rethrown on the calling thread.
template <typename Fn>
void parallelFor(size_t count, unsigned threads, Fn&& fn) {
    if (count == 0) return;
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = static_cast<unsigned>(std::min<size_t>(threads, count));

    std::atomic<size_t> next{0};
    std::exception_ptr firstError;
    std::mutex errorMutex;

    const auto work = [&](unsigned workerIndex) {
        setCurrentThreadName(std::format("worker-{}", workerIndex));
        for (;;) {
            const size_t index = next.fetch_add(1, std::memory_order_relaxed);
            if (index >= count) break;
            try {
                fn(index);
            } catch (...) {
                std::lock_guard lock(errorMutex);
                if (!firstError) firstError = std::current_exception();
            }
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (unsigned i = 0; i < threads; ++i) workers.emplace_back(work, i);
    for (std::thread& worker : workers) worker.join();
    if (firstError) std::rethrow_exception(firstError);
}

} // namespace core
