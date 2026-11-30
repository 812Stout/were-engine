#include "renderer/rt_compile_guard.h"

#include "core/hang_watchdog.h"
#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <format>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gfx {

namespace {

std::string localStamp() {
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char text[32];
    std::strftime(text, sizeof(text), "%Y-%m-%d_%H:%M:%S", &local);
    return text;
}

std::string_view trim(std::string_view text) {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t' || text.front() == '\r' || text.front() == '\n'))
        text.remove_prefix(1);
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t' || text.back() == '\r' || text.back() == '\n'))
        text.remove_suffix(1);
    return text;
}

std::optional<RtConfig> parseConfig(std::string_view text) {
    if (text == "ser") return RtConfig::Ser;
    if (text == "plain") return RtConfig::Plain;
    return std::nullopt;
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// Written so that a crash right after the call still leaves the file on disk.
bool writeFile(const std::filesystem::path& path, const std::string& text) {
    FILE* file = nullptr;
#ifdef _WIN32
    if (_wfopen_s(&file, path.wstring().c_str(), L"wb") != 0) file = nullptr;
#else
    file = std::fopen(path.string().c_str(), "wb");
#endif
    if (!file) return false;
    const bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size();
    std::fflush(file);
    std::fclose(file);
    return ok;
}

std::string driverVersionText(uint32_t vendorId, uint32_t version) {
    if (vendorId == 0x10DE) // NVIDIA: 10 bits major, 8 bits minor
        return std::format("{}.{:02}", (version >> 22) & 0x3ffu, (version >> 14) & 0xffu);
    return std::format("0x{:08x}", version);
}

void quoteArgument(std::wstring& out, const std::wstring& arg) {
    // CommandLineToArgvW rules: backslashes are literal unless they precede a quote.
    out += L'"';
    size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        if (c == L'"') out.append(backslashes * 2 + 1, L'\\');
        else out.append(backslashes, L'\\');
        backslashes = 0;
        out += c;
    }
    out.append(backslashes * 2, L'\\');
    out += L'"';
}

std::wstring widen(const std::string& text) { return std::filesystem::path(text).wstring(); }

} // namespace

const char* rtConfigName(RtConfig config) { return config == RtConfig::Ser ? "ser" : "plain"; }

std::string RtCompileKey::str() const {
    return std::format("{:04x}:{:04x}:{:08x}:{:016x}", vendorId, deviceId, driverVersion, shaderHash);
}

const char* rtCompileStateName(RtCompileState state) {
    switch (state) {
    case RtCompileState::Verified: return "verified";
    case RtCompileState::Crashed: return "crashed";
    case RtCompileState::Failed: return "failed";
    case RtCompileState::Hung: return "hung";
    }
    return "?";
}

std::optional<RtCompileState> parseRtCompileState(std::string_view text) {
    if (text == "verified") return RtCompileState::Verified;
    if (text == "crashed") return RtCompileState::Crashed;
    if (text == "failed") return RtCompileState::Failed;
    if (text == "hung") return RtCompileState::Hung;
    return std::nullopt;
}

RtCompatFile RtCompatFile::parse(std::string_view text) {
    RtCompatFile file;
    size_t start = 0;
    while (start <= text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = trim(text.substr(start, end - start));
        start = end + 1;
        if (line.empty() || line.front() == '#') continue;
        std::string_view detail;
        if (const size_t bar = line.find('|'); bar != std::string_view::npos) {
            detail = trim(line.substr(bar + 1));
            line = trim(line.substr(0, bar));
        }
        std::istringstream fields{std::string(line)};
        std::string key, config, state, when;
        if (!(fields >> key >> config >> state)) continue;
        fields >> when;
        const auto parsedConfig = parseConfig(config);
        const auto parsedState = parseRtCompileState(state);
        if (!parsedConfig || !parsedState) continue; // unknown lines are skipped, never fatal
        file.set({key, *parsedConfig, *parsedState, std::string(detail), when});
    }
    return file;
}

std::string RtCompatFile::serialize() const {
    std::string text = "# Were Engine: ray tracing pipeline compile results per GPU, driver and shader build\n"
                       "# (vendor:device:driver:shader-hash config state time | detail). Written by the engine;\n"
                       "# delete this file or start with --rt-compat-reset to check every configuration again.\n";
    for (const RtCompatRecord& r : records)
        text += std::format("{} {} {} {} | {}\n", r.key, rtConfigName(r.config), rtCompileStateName(r.state),
                            r.when.empty() ? "-" : r.when, r.detail);
    return text;
}

const RtCompatRecord* RtCompatFile::find(const std::string& key, RtConfig config) const {
    for (const RtCompatRecord& r : records)
        if (r.key == key && r.config == config) return &r;
    return nullptr;
}

void RtCompatFile::set(RtCompatRecord record) {
    std::erase_if(records, [&](const RtCompatRecord& r) { return r.key == record.key && r.config == record.config; });
    records.push_back(std::move(record));
    if (records.size() > kMaxRecords) records.erase(records.begin(), records.begin() + (records.size() - kMaxRecords));
}

std::string formatSentinel(const RtCompileSentinel& s) {
    return std::format("key {}\nconfig {}\npipeline {}\nwhen {}\n", s.key, rtConfigName(s.config), s.pipeline, s.when);
}

std::optional<RtCompileSentinel> parseSentinel(std::string_view text) {
    RtCompileSentinel s;
    bool haveKey = false, haveConfig = false;
    std::istringstream lines{std::string(text)};
    std::string line;
    while (std::getline(lines, line)) {
        const std::string_view view = trim(line);
        const size_t space = view.find(' ');
        if (space == std::string_view::npos) continue;
        const std::string_view name = view.substr(0, space);
        const std::string value(trim(view.substr(space + 1)));
        if (name == "key") {
            s.key = value;
            haveKey = !value.empty();
        } else if (name == "config") {
            const auto config = parseConfig(value);
            if (config) s.config = *config;
            haveConfig = config.has_value();
        } else if (name == "pipeline") {
            s.pipeline = value;
        } else if (name == "when") {
            s.when = value;
        }
    }
    if (!haveKey || !haveConfig) return std::nullopt;
    return s;
}

RtProbeOutcome interpretProbe(std::string_view resultText, uint32_t exitCode, bool timedOut) {
    const std::string_view text = trim(resultText);
    if (timedOut) return text.starts_with("ok") ? RtProbeOutcome::Verified : RtProbeOutcome::Hung;
    if (text.starts_with("ok")) return RtProbeOutcome::Verified; // the compile returned; what follows does not matter
    if (text.starts_with("failed")) return RtProbeOutcome::Failed;
    // Started the compile and never reported back: the compile ended the process.
    if (text.starts_with("compiling")) return RtProbeOutcome::Crashed;
    (void)exitCode;
    return RtProbeOutcome::Inconclusive; // ended before the compile (device creation, start-up failure)
}

RtStep decideRtStep(const RtCompatFile& compat, const std::string& serKey, const std::string& plainKey, bool serSupported,
                    bool probeEnabled) {
    RtConfig config = serSupported ? RtConfig::Ser : RtConfig::Plain;
    for (int attempt = 0; attempt < 2; ++attempt) {
        const RtCompatRecord* record = compat.find(config == RtConfig::Ser ? serKey : plainKey, config);
        if (record && record->state == RtCompileState::Verified) return {RtAction::Use, config};
        if (record) {
            if (config == RtConfig::Ser) {
                config = RtConfig::Plain; // SER is optional: the same path tracer without it
                continue;
            }
            return {RtAction::Disable, RtConfig::Plain};
        }
        return {probeEnabled ? RtAction::Probe : RtAction::Use, config};
    }
    return {RtAction::Disable, RtConfig::Plain};
}

uint64_t fnv1a64(const void* data, size_t size, uint64_t hash) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= 0x100000001b3ull;
    }
    return hash;
}

uint64_t hashFiles(const std::vector<std::filesystem::path>& files) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (const std::filesystem::path& file : files) {
        const std::string name = file.filename().string();
        hash = fnv1a64(name.data(), name.size(), hash);
        const std::string content = readFile(file);
        hash = fnv1a64(content.data(), content.size(), hash);
    }
    return hash;
}

std::wstring buildProbeCommandLine(const std::filesystem::path& executable, const std::filesystem::path& resultFile, RtConfig config,
                                   const std::vector<std::string>& extraArgs) {
    std::wstring line;
    quoteArgument(line, executable.wstring());
    // No settings file (a probe must neither depend on nor change the user's settings), no audio, no
    // validation layer (the crash it looks for happens without it), a small hidden window.
    std::vector<std::wstring> args = {L"--rt-probe", resultFile.wstring(), L"--no-settings", L"--no-audio", L"--no-validation",
                                      L"--width", L"320", L"--height", L"180"};
    if (config == RtConfig::Plain) args.push_back(L"--no-ser");
    for (const std::string& extra : extraArgs) args.push_back(widen(extra));
    for (const std::wstring& arg : args) {
        line += L' ';
        quoteArgument(line, arg);
    }
    return line;
}

std::vector<std::filesystem::path> RtCompileGuard::defaultPipelineFiles(const std::filesystem::path& shaderDirectory, RtConfig config) {
    return {shaderDirectory / (config == RtConfig::Ser ? "pathtrace_ser.rgen.spv" : "pathtrace.rgen.spv"),
            shaderDirectory / "pathtrace.rmiss.spv", shaderDirectory / "pathtrace_shadow.rmiss.spv",
            shaderDirectory / "pathtrace.rchit.spv", shaderDirectory / "pathtrace.rahit.spv"};
}

RtCompileKey RtCompileGuard::keyFor(RtConfig config) const {
    return {m_vendorId, m_deviceId, m_driverVersion, hashFiles(defaultPipelineFiles(m_shaderDirectory, config))};
}

void RtCompileGuard::load() {
    std::error_code ec;
    if (m_options.reset) {
        std::filesystem::remove(compatPath(), ec);
        std::filesystem::remove(sentinelPath(), ec);
        LOG_WARN("rt", "--rt-compat-reset: recorded ray tracing compile results cleared; every configuration is checked again");
        m_compat = {};
        return;
    }
    m_compat = RtCompatFile::parse(readFile(compatPath()));
}

void RtCompileGuard::save() const {
    if (!writeFile(compatPath(), m_compat.serialize()))
        LOG_WARN("rt", "Could not write {} (results are not remembered)", compatPath().string());
}

RtCompileGuard::Decision RtCompileGuard::decide(uint32_t vendorId, uint32_t deviceId, uint32_t driverVersion,
                                                const std::string& driverText, const std::filesystem::path& shaderDirectory,
                                                bool serSupported) {
    m_vendorId = vendorId;
    m_deviceId = deviceId;
    m_driverVersion = driverVersion;
    m_driverText = driverText.empty() ? driverVersionText(vendorId, driverVersion) : driverText;
    m_shaderDirectory = shaderDirectory;
    load();

    const std::string serKey = keyFor(RtConfig::Ser).str();
    const std::string plainKey = keyFor(RtConfig::Plain).str();

    // A compile marker left by the previous run: that compile ended the process.
    std::error_code ec;
    if (std::filesystem::exists(sentinelPath(), ec)) {
        const auto sentinel = parseSentinel(readFile(sentinelPath()));
        if (sentinel && sentinel->key == (sentinel->config == RtConfig::Ser ? serKey : plainKey)) {
            m_compat.set({sentinel->key, sentinel->config, RtCompileState::Crashed,
                          std::format("the engine ended while compiling {} in-process (marker from {})", sentinel->pipeline,
                                      sentinel->when),
                          localStamp()});
            save();
            LOG_ERROR("rt", "The previous run ended while the driver compiled the ray tracing pipeline {} ({}): recorded as a "
                      "driver compile crash for driver {}",
                      sentinel->pipeline, rtConfigName(sentinel->config), m_driverText);
        } else if (sentinel) {
            LOG_WARN("rt", "Ignoring a compile marker from another driver or shader build ({}, {})", sentinel->pipeline, sentinel->key);
        }
        std::filesystem::remove(sentinelPath(), ec);
    }

    Decision decision;
    std::string note;
    for (int step = 0; step < 4; ++step) {
        const RtStep next = decideRtStep(m_compat, serKey, plainKey, serSupported, m_options.probe);
        const std::string& key = next.config == RtConfig::Ser ? serKey : plainKey;
        if (next.action == RtAction::Use || next.action == RtAction::Disable) {
            decision.pathTracing = next.action == RtAction::Use;
            decision.config = next.config;
            // Say every start why the preferred configuration is not used (nothing silently disabled).
            if (serSupported && (next.config != RtConfig::Ser || !decision.pathTracing)) {
                if (const RtCompatRecord* ser = m_compat.find(serKey, RtConfig::Ser); ser && ser->state != RtCompileState::Verified)
                    note = std::format("shader execution reordering is off on driver {}: compiling the SER path tracing pipeline "
                                       "was recorded as '{}' on {} ({})",
                                       m_driverText, rtCompileStateName(ser->state), ser->when, ser->detail);
            }
            if (!decision.pathTracing) {
                const RtCompatRecord* plain = m_compat.find(plainKey, RtConfig::Plain);
                note += std::format("{}path tracing is off on driver {}: compiling the path tracing pipeline without SER was "
                                    "recorded as '{}' on {} ({})",
                                    note.empty() ? "" : "; ", m_driverText, plain ? rtCompileStateName(plain->state) : "failed",
                                    plain ? plain->when : "-", plain ? plain->detail : "");
            }
            if (!note.empty())
                LOG_ERROR("rt", "{}. Start with --rt-compat-reset to check again (for example after a driver update).", note);
            decision.note = note;
            return decision;
        }
        // Probe in a child process.
        LOG_INFO("rt", "Checking that driver {} compiles the {} path tracing pipeline, in a separate process (first start "
                 "with this driver and shader build; the result is remembered in {})",
                 m_driverText, next.config == RtConfig::Ser ? "SER" : "non-SER", compatPath().string());
        core::logCommit();
        std::string detail;
        const auto start = std::chrono::steady_clock::now();
        const RtProbeOutcome outcome = runProbe(next.config, detail);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        switch (outcome) {
        case RtProbeOutcome::Verified:
            m_compat.set({key, next.config, RtCompileState::Verified, detail, localStamp()});
            LOG_INFO("rt", "Driver {} compiled the {} path tracing pipeline in the check process ({:.1f} s)", m_driverText,
                     rtConfigName(next.config), seconds);
            break;
        case RtProbeOutcome::Crashed:
        case RtProbeOutcome::Failed:
        case RtProbeOutcome::Hung: {
            const RtCompileState state = outcome == RtProbeOutcome::Crashed ? RtCompileState::Crashed
                                         : outcome == RtProbeOutcome::Failed ? RtCompileState::Failed
                                                                             : RtCompileState::Hung;
            m_compat.set({key, next.config, state, detail, localStamp()});
            LOG_ERROR("rt", "Driver {} {} compiling the {} path tracing pipeline in the check process ({}); {}", m_driverText,
                      outcome == RtProbeOutcome::Crashed ? "CRASHED while" : outcome == RtProbeOutcome::Hung ? "did not finish" : "failed",
                      rtConfigName(next.config), detail,
                      next.config == RtConfig::Ser ? "trying the path tracer without shader execution reordering"
                                                   : "path tracing will be off (rasterizer)");
            break;
        }
        case RtProbeOutcome::Inconclusive:
            LOG_WARN("rt", "The compile check process ended before it reached the compile ({}); compiling in-process instead "
                     "(protected by the compile marker)", detail);
            save();
            decision.pathTracing = true;
            decision.config = next.config;
            return decision;
        }
        save();
    }
    decision.pathTracing = false;
    decision.note = "path tracing is off: the compile checks did not settle";
    LOG_ERROR("rt", "{}", decision.note);
    return decision;
}

RtProbeOutcome RtCompileGuard::runProbe(RtConfig config, std::string& detail) {
#ifdef _WIN32
    const std::filesystem::path result = m_options.directory / std::format("gpu_rt_probe_{}.result", rtConfigName(config));
    std::error_code ec;
    std::filesystem::remove(result, ec);
    std::wstring commandLine = buildProbeCommandLine(m_options.executable, result, config, m_options.probeArgs);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    const std::wstring directory = m_options.directory.wstring();
    if (!CreateProcessW(nullptr, commandLine.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, directory.c_str(), &startup,
                        &process)) {
        detail = std::format("could not start the check process (Windows error {})", GetLastError());
        return RtProbeOutcome::Inconclusive;
    }
    // The main thread legitimately waits here: no hang report meanwhile.
    core::WatchdogPause pause;
    const DWORD limitMs = static_cast<DWORD>(m_options.probeTimeoutSeconds * 1000.0);
    const bool timedOut = WaitForSingleObject(process.hProcess, limitMs) == WAIT_TIMEOUT;
    if (timedOut) {
        TerminateProcess(process.hProcess, 0xDEAD);
        WaitForSingleObject(process.hProcess, 10000);
    }
    DWORD exitCode = 0;
    GetExitCodeProcess(process.hProcess, &exitCode);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    const std::string text(trim(readFile(result)));
    std::filesystem::remove(result, ec);
    const RtProbeOutcome outcome = interpretProbe(text, exitCode, timedOut);
    detail = std::format("check process exit code 0x{:08x}{}, reported '{}'; its log: {}", exitCode,
                         timedOut ? std::format(" (ended after {:.0f} s without finishing)", m_options.probeTimeoutSeconds) : "",
                         text.empty() ? "nothing" : text, (m_options.directory / "sponza_renderer.rt-probe.log").string());
    return outcome;
#else
    (void)config;
    detail = "child-process check not implemented on this platform";
    return RtProbeOutcome::Inconclusive;
#endif
}

void RtCompileGuard::beginCompile(RtConfig config, const std::string& pipeline) {
    if (isProbeChild()) {
        writeFile(m_options.probeResult, std::format("compiling {}\n", pipeline));
        return;
    }
    if (m_options.directory.empty()) return;
    RtCompileSentinel sentinel{keyFor(config).str(), config, pipeline, localStamp()};
    m_sentinelOpen = writeFile(sentinelPath(), formatSentinel(sentinel));
}

void RtCompileGuard::endCompile(bool success, const std::string& detail, double milliseconds) {
    if (isProbeChild()) {
        writeFile(m_options.probeResult, success ? std::format("ok {:.1f} ms\n", milliseconds) : std::format("failed {}\n", detail));
        LOG_INFO("rt", "Compile check: {} ({:.1f} ms){}", success ? "the pipeline compiled" : "the compile failed", milliseconds,
                 success ? "" : ": " + detail);
        core::logShutdown();
        std::_Exit(success ? 0 : 3);
    }
    if (m_sentinelOpen) {
        std::error_code ec;
        std::filesystem::remove(sentinelPath(), ec);
        m_sentinelOpen = false;
    }
}

void RtCompileGuard::recordFailure(RtConfig config, const std::string& detail) {
    if (isProbeChild() || m_options.directory.empty()) return;
    m_compat.set({keyFor(config).str(), config, RtCompileState::Failed, detail, localStamp()});
    save();
    LOG_ERROR("rt", "Recorded a ray tracing compile failure ({}): {}", rtConfigName(config), detail);
}

} // namespace gfx
