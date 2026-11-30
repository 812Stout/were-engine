#include "core/assert.h"

#include "core/log.h"

#include <cstdlib>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif

namespace core {

void assertFail(const char* expression, const char* file, int line, const std::string& message) {
    if (message.empty())
        logWrite(LogLevel::Fatal, "assert", file, line, std::format("Assertion failed: {}", expression));
    else
        logWrite(LogLevel::Fatal, "assert", file, line,
                 std::format("Assertion failed: {} - {}", expression, message));
    logFlush();
#ifdef _WIN32
    if (IsDebuggerPresent()) __debugbreak();
#endif
    // _Exit instead of abort(): no crash dialog when running unattended tests.
    std::_Exit(3);
}

void fatalError(const char* file, int line, const std::string& message) {
    logWrite(LogLevel::Fatal, "fatal", file, line, message);
    logFlush();
    throw std::runtime_error(message);
}

} // namespace core
