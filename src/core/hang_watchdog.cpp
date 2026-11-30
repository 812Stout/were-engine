#include "core/hang_watchdog.h"

#include "core/log.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// dbghelp.h needs windows.h first.
#include <dbghelp.h>
#pragma comment(lib, "dbghelp.lib")
#endif

namespace core {

namespace {

using Clock = std::chrono::steady_clock;

struct Watchdog {
    std::thread thread;
    std::mutex mutex;
    std::condition_variable wake;
    bool quit = false;
    std::filesystem::path directory;
    std::string baseName;
    double seconds = 10.0;
    double startupSeconds = 120.0;
    std::atomic<int64_t> startedAt{0};   // Clock ticks: start-up began (or the last pause ended before the first frame)
    std::atomic<int64_t> lastBeat{0};    // Clock ticks of the last heartbeat (0: none yet)
    std::atomic<const char*> stage{"startup"};
    std::atomic<int> paused{0};
    bool reported = false;               // a dump was written this run (monitor thread only)
    bool stalled = false;                // currently in a reported stall (monitor thread only)
};

Watchdog g_watchdog;
std::atomic<bool> g_running{false};

int64_t now() { return Clock::now().time_since_epoch().count(); }

#ifdef _WIN32
bool writeDump(const std::filesystem::path& file) {
    HANDLE handle = CreateFileW(file.wstring().c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    // Thread stacks and contexts (where every thread is) without the whole heap: a few MB.
    const MINIDUMP_TYPE type = static_cast<MINIDUMP_TYPE>(MiniDumpNormal | MiniDumpWithThreadInfo | MiniDumpWithUnloadedModules);
    const BOOL ok = MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), handle, type, nullptr, nullptr, nullptr);
    CloseHandle(handle);
    return ok != FALSE;
}
#endif

void monitor() {
    Watchdog& w = g_watchdog;
    std::unique_lock lock(w.mutex);
    while (!w.quit) {
        w.wake.wait_for(lock, std::chrono::milliseconds(500));
        if (w.quit) break;
        const int64_t beat = w.lastBeat.load(std::memory_order_acquire);
        if (w.paused.load(std::memory_order_acquire) > 0) continue;
        // Before the first frame: start-up (device creation, pipeline compiles) under its own limit.
        const bool startup = beat == 0;
        const int64_t reference = startup ? w.startedAt.load(std::memory_order_acquire) : beat;
        if (reference == 0) continue;
        const double limit = startup ? w.startupSeconds : w.seconds;
        const double silent = std::chrono::duration<double>(Clock::duration(now() - reference)).count();
        if (silent < limit) {
            if (w.stalled) {
                LOG_WARN("watchdog", "Main thread is responding again (a frame completed after the stall)");
                w.stalled = false;
            }
            continue;
        }
        if (w.stalled) continue;
        w.stalled = true;
        const char* stage = w.stage.load(std::memory_order_acquire);
        // The dump first: if the main thread is stuck inside the logger (holding its lock), logging
        // would block this thread too and the dump would never be written.
        std::filesystem::path dumpFile;
        bool dumped = false;
        if (!w.reported) {
            w.reported = true;
#ifdef _WIN32
            const std::time_t t = std::time(nullptr);
            std::tm local{};
            localtime_s(&local, &t);
            char stamp[32];
            std::strftime(stamp, sizeof(stamp), "%Y%m%d-%H%M%S", &local);
            dumpFile = w.directory / (w.baseName + ".hang-" + stamp + ".dmp");
            dumped = writeDump(dumpFile);
#endif
        }
        if (startup)
            LOG_ERROR("watchdog", "Start-up has not finished after {:.0f} s; the main thread is in stage '{}'", silent, stage ? stage : "?");
        else
            LOG_ERROR("watchdog", "Main thread has not completed a frame for {:.0f} s; it was in stage '{}'", silent, stage ? stage : "?");
        if (!dumpFile.empty()) {
            if (dumped)
                LOG_ERROR("watchdog", "Process dump written for diagnosis: {} (thread stacks; send it with the log)", dumpFile.string());
            else
                LOG_ERROR("watchdog", "Process dump could not be written to {}", dumpFile.string());
        }
        logCommit();
    }
}

} // namespace

void startHangWatchdog(const std::filesystem::path& dumpDirectory, const std::string& baseName, double seconds,
                       double startupSeconds) {
    if (g_running.exchange(true)) return;
    Watchdog& w = g_watchdog;
    w.directory = dumpDirectory;
    w.baseName = baseName;
    w.seconds = seconds > 1.0 ? seconds : 1.0;
    w.startupSeconds = startupSeconds > w.seconds ? startupSeconds : w.seconds;
    w.startedAt.store(now(), std::memory_order_release);
    w.quit = false;
    w.thread = std::thread([] {
        setCurrentThreadName("watchdog");
        monitor();
    });
    LOG_INFO("watchdog", "Main-thread hang watchdog: a process dump is written if no frame completes for {:.0f} s (start-up: {:.0f} s)",
             w.seconds, w.startupSeconds);
}

void stopHangWatchdog() {
    if (!g_running.exchange(false)) return;
    Watchdog& w = g_watchdog;
    {
        std::lock_guard lock(w.mutex);
        w.quit = true;
    }
    w.wake.notify_all();
    if (w.thread.joinable()) w.thread.join();
}

void watchdogHeartbeat() { g_watchdog.lastBeat.store(now(), std::memory_order_release); }

void watchdogStage(const char* stage) { g_watchdog.stage.store(stage, std::memory_order_release); }

const char* watchdogCurrentStage() { return g_watchdog.stage.load(std::memory_order_acquire); }

WatchdogPause::WatchdogPause() { g_watchdog.paused.fetch_add(1, std::memory_order_acq_rel); }

WatchdogPause::~WatchdogPause() {
    // The pause itself is not a stall: the clock restarts when it ends.
    g_watchdog.lastBeat.store(g_watchdog.lastBeat.load() != 0 ? now() : 0, std::memory_order_release);
    g_watchdog.startedAt.store(now(), std::memory_order_release); // before the first frame: the start-up clock restarts
    g_watchdog.paused.fetch_sub(1, std::memory_order_acq_rel);
}

std::atomic<bool> g_crashTestMode{false};
volatile int* volatile g_nullTarget = nullptr;

void setCrashReporterTestMode(bool enabled) { g_crashTestMode.store(enabled); }

void crashForTest() {
    *g_nullTarget = 1; // volatile: not optimised away
    std::abort();
}

#ifdef _WIN32
namespace {

LONG WINAPI crashFilter(EXCEPTION_POINTERS* info) {
    static std::atomic<bool> reported{false};
    if (reported.exchange(true)) return EXCEPTION_CONTINUE_SEARCH;
    // No allocation here: the heap may be what failed.
    const EXCEPTION_RECORD* record = info ? info->ExceptionRecord : nullptr;
    const DWORD code = record ? record->ExceptionCode : 0;
    void* address = record ? record->ExceptionAddress : nullptr;
    char module[MAX_PATH] = "unknown module";
    unsigned long long offset = reinterpret_cast<unsigned long long>(address);
    HMODULE handle = nullptr;
    if (address && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                      static_cast<LPCSTR>(address), &handle) &&
        handle) {
        GetModuleFileNameA(handle, module, MAX_PATH);
        offset = reinterpret_cast<unsigned long long>(address) - reinterpret_cast<unsigned long long>(handle);
    }
    const char* base = module;
    for (const char* p = module; *p; ++p)
        if (*p == '\\' || *p == '/') base = p + 1;
    char access[96] = "";
    if (code == EXCEPTION_ACCESS_VIOLATION && record && record->NumberParameters >= 2) {
        const ULONG_PTR kind = record->ExceptionInformation[0];
        std::snprintf(access, sizeof(access), " (%s address 0x%llx)", kind == 0 ? "read of" : kind == 1 ? "write to" : "execute at",
                      static_cast<unsigned long long>(record->ExceptionInformation[1]));
    }
    const char* stage = watchdogCurrentStage();
    char line[900];
    std::snprintf(line, sizeof(line),
                  "CRASH: exception 0x%08lx%s in %s+0x%llx (thread %lu); main-thread stage: '%s'. Windows Error Reporting "
                  "writes the crash dump (%%LOCALAPPDATA%%\\CrashDumps).",
                  static_cast<unsigned long>(code), access, base, offset, static_cast<unsigned long>(GetCurrentThreadId()),
                  stage ? stage : "?");
    logEmergency(line);
    if (g_crashTestMode.load()) TerminateProcess(GetCurrentProcess(), 75);
    return EXCEPTION_CONTINUE_SEARCH; // the normal crash handling (dump, exit code) follows
}

} // namespace

void installCrashReporter() { SetUnhandledExceptionFilter(crashFilter); }
#else
void installCrashReporter() {}
#endif

} // namespace core
