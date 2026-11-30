#include "core/log.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#endif

namespace core {
namespace {

struct LogState {
    std::mutex mutex;
    LogConfig config;
    FILE* file = nullptr;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    std::atomic<LogLevel> minLevel{LogLevel::Info};
    std::atomic<uint32_t> warnings{0};
    std::atomic<uint32_t> errors{0};
    std::string markerPath;        // exists while the program runs
    std::string previousCrashLog;  // preserved log of a run that did not shut down
};

// Caller holds the mutex.
void commitLocked(LogState& s) {
    if (!s.file) return;
    std::fflush(s.file);
#ifdef _WIN32
    _commit(_fileno(s.file));
#endif
}

std::string timeStamp(const char* format) {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char text[64];
    std::strftime(text, sizeof(text), format, &local);
    return text;
}

// Keeps the previous logs. Never throws: logging must not stop the program from starting.
void rotateLogs(LogState& s, const std::string& filePath) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path path(filePath);
    const fs::path stem = path.parent_path() / path.stem();
    const std::string extension = path.extension().string();
    s.markerPath = filePath + ".running";
    const bool crashed = fs::exists(s.markerPath, ec);
    if (fs::exists(path, ec)) {
        if (crashed) {
            // The run that wrote this log never shut down: keep it for good.
            const fs::path kept = stem.string() + ".crash-" + timeStamp("%Y%m%d-%H%M%S") + extension;
            fs::rename(path, kept, ec);
            if (!ec) s.previousCrashLog = kept.string();
        } else {
            constexpr int kKept = 5;
            fs::remove(stem.string() + ".prev" + std::to_string(kKept) + extension, ec);
            for (int i = kKept - 1; i >= 1; --i)
                fs::rename(stem.string() + ".prev" + std::to_string(i) + extension,
                           stem.string() + ".prev" + std::to_string(i + 1) + extension, ec);
            fs::rename(path, stem.string() + ".prev1" + extension, ec);
        }
    } else if (crashed) {
        s.previousCrashLog = "(no log file was found)";
    }
    if (FILE* marker = std::fopen(s.markerPath.c_str(), "w")) {
        std::fprintf(marker, "started %s\n", timeStamp("%Y-%m-%d %H:%M:%S").c_str());
        std::fclose(marker);
    }
}

LogState& state() {
    static LogState s;
    return s;
}

thread_local std::string t_threadName;

const char* levelName(LogLevel level) {
    switch (level) {
    case LogLevel::Trace: return "TRACE";
    case LogLevel::Debug: return "DEBUG";
    case LogLevel::Info:  return "INFO ";
    case LogLevel::Warn:  return "WARN ";
    case LogLevel::Error: return "ERROR";
    case LogLevel::Fatal: return "FATAL";
    }
    return "?????";
}

// Strip the directory part so log lines stay short.
const char* baseName(const char* path) {
    const char* base = path;
    for (const char* p = path; *p; ++p)
        if (*p == '/' || *p == '\\') base = p + 1;
    return base;
}

} // namespace

void logInit(const LogConfig& config) {
    LogState& s = state();
    std::lock_guard lock(s.mutex);
    s.config = config;
    s.minLevel = config.minLevel;
    if (s.file) {
        std::fclose(s.file);
        s.file = nullptr;
    }
    if (!config.filePath.empty()) {
        rotateLogs(s, config.filePath);
        s.file = std::fopen(config.filePath.c_str(), "w");
        if (!s.file) {
            std::fprintf(stderr, "log: cannot open '%s' for writing\n", config.filePath.c_str());
        } else {
            const std::string header = "==== log started " + timeStamp("%Y-%m-%d %H:%M:%S") + " (local time) ====\n";
            std::fwrite(header.data(), 1, header.size(), s.file);
            commitLocked(s);
        }
    }
}

void logShutdown() {
    LogState& s = state();
    std::lock_guard lock(s.mutex);
    if (s.file) {
        commitLocked(s);
        std::fclose(s.file);
        s.file = nullptr;
    }
    // A clean shutdown: the next start must not take this run for a crash.
    if (!s.markerPath.empty()) {
        std::error_code ec;
        std::filesystem::remove(s.markerPath, ec);
        s.markerPath.clear();
    }
}

void logCommit() {
    LogState& s = state();
    std::lock_guard lock(s.mutex);
    commitLocked(s);
}

void logTrail(std::string_view text) {
    LogState& s = state();
    std::lock_guard lock(s.mutex);
    if (!s.file) return;
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.start).count();
    const std::string line = std::format("[{:9.3f}] [TRAIL] {} {}\n", seconds, timeStamp("%H:%M:%S"), text);
    std::fwrite(line.data(), 1, line.size(), s.file);
    commitLocked(s);
}

const std::string& logPreviousRunCrashed() { return state().previousCrashLog; }

double logSeconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - state().start).count(); }

void logEmergency(const char* message) {
    LogState& s = state();
    s.errors.fetch_add(1, std::memory_order_relaxed);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - s.start).count();
    char prefix[64];
    std::snprintf(prefix, sizeof(prefix), "[%9.3f] [FATAL] [crash   ] ", seconds);
    std::fputs(prefix, stderr);
    std::fputs(message, stderr);
    std::fputs("\n", stderr);
    for (int attempt = 0; attempt < 50; ++attempt) {
        if (s.mutex.try_lock()) {
            if (s.file) {
                std::fputs(prefix, s.file);
                std::fputs(message, s.file);
                std::fputs("\n", s.file);
                commitLocked(s);
            }
            s.mutex.unlock();
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}

void logFlush() {
    LogState& s = state();
    std::lock_guard lock(s.mutex);
    if (s.file) std::fflush(s.file);
    std::fflush(stdout);
}

void logSetLevel(LogLevel level) { state().minLevel = level; }

bool logEnabled(LogLevel level) { return level >= state().minLevel.load(std::memory_order_relaxed); }

uint32_t logWarningCount() { return state().warnings.load(std::memory_order_relaxed); }
uint32_t logErrorCount() { return state().errors.load(std::memory_order_relaxed); }

void setCurrentThreadName(std::string_view name) { t_threadName = name; }

const std::string& currentThreadName() {
    if (t_threadName.empty()) {
        const auto id = std::hash<std::thread::id>{}(std::this_thread::get_id());
        t_threadName = std::format("thread-{:04x}", static_cast<unsigned>(id & 0xffff));
    }
    return t_threadName;
}

void logWrite(LogLevel level, std::string_view channel, const char* file, int line,
              std::string_view message) {
    LogState& s = state();
    if (level == LogLevel::Warn) s.warnings.fetch_add(1, std::memory_order_relaxed);
    if (level >= LogLevel::Error) s.errors.fetch_add(1, std::memory_order_relaxed);

    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - s.start).count();

    std::string text = std::format("[{:9.3f}] [{}] [{:<8}] [{}] {}", seconds, levelName(level),
                                   channel, currentThreadName(), message);
    // Source location only where it helps to find the problem.
    if (level >= LogLevel::Warn && file) text += std::format("  ({}:{})", baseName(file), line);
    text += '\n';

    std::lock_guard lock(s.mutex);
    if (s.config.toConsole) {
        FILE* out = level >= LogLevel::Warn ? stderr : stdout;
        std::fwrite(text.data(), 1, text.size(), out);
        if (level >= LogLevel::Warn) std::fflush(out);
    }
    if (s.file) {
        std::fwrite(text.data(), 1, text.size(), s.file);
        // Every line reaches the operating system at once (it survives a crash of this process);
        // errors are also forced onto the disk (they survive a system hang or power loss).
        if (level >= LogLevel::Error)
            commitLocked(s);
        else
            std::fflush(s.file);
    }
#ifdef _WIN32
    if (s.config.toDebugger && IsDebuggerPresent()) OutputDebugStringA(text.c_str());
#endif
}

} // namespace core
