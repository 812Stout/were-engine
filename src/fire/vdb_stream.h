// Background loading of VDB sequences: worker threads read and convert the frames the renderer asks
// for, nearest to playback first. Conversion results wait here until the renderer uploads them, so
// neither disk nor conversion time ever stalls a frame.
#pragma once

#include "fire/vdb_frame.h"

#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fire {

// Identifies a frame: a hash of the sequence (files and conversion settings), and the frame number.
using VdbKey = std::pair<uint64_t, uint32_t>;

// Hash of everything that changes the converted frames of an emitter.
uint64_t vdbSequenceHash(const FireEmitter& emitter);

class VdbStream {
public:
    struct Request {
        VdbKey key;
        std::filesystem::path file;
        FireEmitter emitter; // conversion settings
    };
    struct Result {
        std::shared_ptr<const VdbFrame> frame; // null when loading failed
        std::string error;
    };

    ~VdbStream();

    // The frames wanted now, most urgent first. Replaces the previous list: queued frames that are
    // no longer wanted are dropped, and so are finished ones (the memory they hold is bounded by
    // the length of this list).
    void want(std::vector<Request> requests);
    // A finished frame, if there is one (removes it).
    bool take(const VdbKey& key, Result& out);
    // Host memory held by finished frames.
    size_t pendingBytes() const;
    bool idle() const;

private:
    void start();
    void worker();

    mutable std::mutex m_mutex;
    std::condition_variable m_wake;
    std::vector<std::thread> m_threads;
    bool m_stop = false;
    std::vector<Request> m_wanted;
    std::vector<VdbKey> m_loading;
    std::map<VdbKey, Result> m_finished;
};

} // namespace fire
