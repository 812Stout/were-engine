// Debug assertions and fatal errors.
//
//   SPZ_ASSERT(cond)            - programmer error check, compiled out when SPZ_ENABLE_ASSERTS=0
//   SPZ_ASSERT_MSG(cond, fmt..) - same, with a formatted explanation
//   SPZ_VERIFY(cond)            - like SPZ_ASSERT but the expression is always evaluated
//   SPZ_FATAL(fmt..)            - unrecoverable runtime error: logs and throws std::runtime_error
//                                 (caught in main so resources are released in order)
#pragma once

#include <format>
#include <string>

namespace core {

// Logs the failure, breaks into the debugger when one is attached, then terminates.
[[noreturn]] void assertFail(const char* expression, const char* file, int line,
                             const std::string& message);

// Logs and throws std::runtime_error.
[[noreturn]] void fatalError(const char* file, int line, const std::string& message);

} // namespace core

#if SPZ_ENABLE_ASSERTS
#define SPZ_ASSERT(expr)                                                                      \
    do {                                                                                      \
        if (!(expr)) [[unlikely]]                                                             \
            ::core::assertFail(#expr, __FILE__, __LINE__, std::string());                     \
    } while (0)
#define SPZ_ASSERT_MSG(expr, ...)                                                             \
    do {                                                                                      \
        if (!(expr)) [[unlikely]]                                                             \
            ::core::assertFail(#expr, __FILE__, __LINE__, std::format(__VA_ARGS__));          \
    } while (0)
#define SPZ_VERIFY(expr) SPZ_ASSERT(expr)
#else
#define SPZ_ASSERT(expr) ((void)0)
#define SPZ_ASSERT_MSG(expr, ...) ((void)0)
#define SPZ_VERIFY(expr) ((void)(expr))
#endif

#define SPZ_FATAL(...) ::core::fatalError(__FILE__, __LINE__, std::format(__VA_ARGS__))
