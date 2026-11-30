// Structured logging: severity levels, channels (subsystems), timestamps and thread names.
// Sinks: console, log file and the debugger output window.
#pragma once

#include <cstdint>
#include <format>
#include <string>
#include <string_view>

namespace core {

enum class LogLevel : uint8_t { Trace, Debug, Info, Warn, Error, Fatal };

struct LogConfig {
    LogLevel minLevel = LogLevel::Info;
    std::string filePath;      // empty = no file sink
    bool toConsole = true;
    bool toDebugger = true;    // OutputDebugString on Windows
};

void logInit(const LogConfig& config);
void logShutdown();
void logFlush();
void logSetLevel(LogLevel level);
bool logEnabled(LogLevel level);
void logWrite(LogLevel level, std::string_view channel, const char* file, int line,
              std::string_view message);

// Crash evidence (the log must survive a system hang or power loss):
//  - every line is handed to the operating system as it is written, and errors are committed to
//    the disk at once;
//  - the previous runs' logs are kept (name.prev1.log .. name.prev5.log) instead of overwritten;
//  - a marker file exists while the program runs. If it is still there at the next start, the
//    previous run did not shut down (crash, hang, power loss): its log is kept for good as
//    name.crash-<date>-<time>.log and logPreviousRunCrashed() returns its path.
// Writes the buffered log to the disk (FlushFileBuffers). Costs a disk flush: not per frame.
void logCommit();
// From a crash handler: writes one FATAL line with no allocation, waiting only briefly for the log
// lock (the crashing thread may hold it), and commits it to disk.
void logEmergency(const char* message);
// Seconds since the log started (the time stamps of the log lines).
double logSeconds();
// One status line to the log file only (not the console), committed to the disk: the "trail" the
// application leaves every few seconds so a hang can be placed in time and in the frame.
void logTrail(std::string_view text);
// Empty unless the previous run ended without shutting down; then the path of its preserved log.
const std::string& logPreviousRunCrashed();

// Totals since startup; shown in the performance overlay so problems are not missed.
uint32_t logWarningCount();
uint32_t logErrorCount();

// Thread names appear in log lines and in the CPU profiler.
void setCurrentThreadName(std::string_view name);
const std::string& currentThreadName();

} // namespace core

#define SPZ_LOG(level, channel, ...)                                                          \
    do {                                                                                      \
        if (::core::logEnabled(level))                                                        \
            ::core::logWrite(level, channel, __FILE__, __LINE__, std::format(__VA_ARGS__));   \
    } while (0)

#define LOG_TRACE(channel, ...) SPZ_LOG(::core::LogLevel::Trace, channel, __VA_ARGS__)
#define LOG_DEBUG(channel, ...) SPZ_LOG(::core::LogLevel::Debug, channel, __VA_ARGS__)
#define LOG_INFO(channel, ...)  SPZ_LOG(::core::LogLevel::Info, channel, __VA_ARGS__)
#define LOG_WARN(channel, ...)  SPZ_LOG(::core::LogLevel::Warn, channel, __VA_ARGS__)
#define LOG_ERROR(channel, ...) SPZ_LOG(::core::LogLevel::Error, channel, __VA_ARGS__)
#define LOG_FATAL(channel, ...) SPZ_LOG(::core::LogLevel::Fatal, channel, __VA_ARGS__)
