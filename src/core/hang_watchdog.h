// Main-thread hang watchdog.
//
// On 2026-11-15 a run stopped responding mid-frame (Windows reported "AppHangTransient"): its log
// ends with an ordinary status line and no warning - the fence and swapchain waits, which do warn,
// were not where it stopped, so the driver calls (submit, present) or CPU code were. Nothing showed
// which. This watchdog closes that gap: the main loop reports a heartbeat each frame and names the
// stage it enters; when no frame completes for 'seconds', a monitor thread logs the stage, commits
// the log to disk and writes a minidump of the process next to the log (once per run), so the next
// hang names its location. The program is not terminated (a long stall may still recover; it is
// logged when it does).
#pragma once

#include <filesystem>
#include <string>

namespace core {

// 'seconds': limit between frames. Before the first frame (start-up: device creation, pipeline
// compiles) the limit is 'startupSeconds'; long CPU work there (scene loading) is paused explicitly.
void startHangWatchdog(const std::filesystem::path& dumpDirectory, const std::string& baseName, double seconds = 10.0,
                       double startupSeconds = 120.0);
void stopHangWatchdog();
// Main loop: a frame completed.
void watchdogHeartbeat();
// Main thread: the stage it enters now (a string literal: the pointer is kept).
void watchdogStage(const char* stage);
// The stage last entered (for crash reports).
const char* watchdogCurrentStage();

// Unhandled-exception reporter: when the process crashes (for example inside a driver DLL), one line
// naming the exception, the module and offset it happened in and the current stage is written to the
// log before Windows Error Reporting takes over (the crash dump is still written as before).
void installCrashReporter();
// Tests: after logging, end the process with exit code 75 instead of the normal crash handling.
void setCrashReporterTestMode(bool enabled);
// Tests: a real access violation (null write).
[[noreturn]] void crashForTest();

// Long operations that legitimately block the main loop (scene loads): no hang report meanwhile.
struct WatchdogPause {
    WatchdogPause();
    ~WatchdogPause();
    WatchdogPause(const WatchdogPause&) = delete;
    WatchdogPause& operator=(const WatchdogPause&) = delete;
};

} // namespace core
