// CPU-only test of the ray tracing compile guard (--rt-guard-test). No Vulkan, no GPU, no child process:
// the decisions, the file formats, the probe outcome rules and the whole sentinel -> fallback -> recheck
// cycle against files in a temporary directory.
#include "renderer/rt_compile_guard.h"

#include <chrono>
#include <cstdio>
#include <format>
#include <fstream>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gfx {

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? " ok " : "FAIL", what.c_str());
}

void writeText(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::filesystem::path thisExecutable() {
#ifdef _WIN32
    wchar_t buffer[MAX_PATH * 4];
    const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
    if (length > 0 && length < std::size(buffer)) return buffer;
#endif
    return {};
}

} // namespace

int runRtProbeFake(const std::string& mode, const std::filesystem::path& resultFile, bool plain) {
    if (mode == "early") return 1; // ends before the compile, writes nothing
    writeText(resultFile, "compiling fake.rgen.spv\n");
    if (mode == "hang") {
        std::this_thread::sleep_for(std::chrono::seconds(60));
        return 0;
    }
    if (mode == "fail") {
        writeText(resultFile, "failed vkCreateRayTracingPipelinesKHR(fake.rgen.spv) returned VK_ERROR_UNKNOWN\n");
        return 3;
    }
    if (mode == "crash" || (mode == "crash-ser" && !plain)) {
#ifdef _WIN32
        // The parent's view of the 621.24 crash (exit code 0xC0000005 while "compiling"), without a
        // real exception: no Windows Error Reporting dump for a test.
        TerminateProcess(GetCurrentProcess(), 0xC0000005u);
#endif
        return static_cast<int>(0xC0000005u);
    }
    writeText(resultFile, "ok 1.0 ms\n");
    return 0;
}

int runRtCompileGuardTest() {
    std::printf("Ray tracing compile guard test (CPU only)\n");

    // --- hashing ---------------------------------------------------------------------------------
    check(fnv1a64("a", 1) == 0xaf63dc4c8601ec8cull, "FNV-1a 64 test vector ('a')");

    // --- the pure decision ---------------------------------------------------------------------------
    {
        RtCompatFile none;
        RtStep s = decideRtStep(none, "S", "P", true, true);
        check(s.action == RtAction::Probe && s.config == RtConfig::Ser, "nothing known, SER supported: probe SER first");
        s = decideRtStep(none, "S", "P", true, false);
        check(s.action == RtAction::Use && s.config == RtConfig::Ser, "nothing known, probes off: compile SER in-process");
        s = decideRtStep(none, "S", "P", false, true);
        check(s.action == RtAction::Probe && s.config == RtConfig::Plain, "SER unsupported or --no-ser: probe the plain pipeline");

        RtCompatFile serOk;
        serOk.set({"S", RtConfig::Ser, RtCompileState::Verified, "", ""});
        s = decideRtStep(serOk, "S", "P", true, true);
        check(s.action == RtAction::Use && s.config == RtConfig::Ser, "SER verified: use it without a probe");

        RtCompatFile serCrashed;
        serCrashed.set({"S", RtConfig::Ser, RtCompileState::Crashed, "nvgpucomp64.dll", ""});
        s = decideRtStep(serCrashed, "S", "P", true, true);
        check(s.action == RtAction::Probe && s.config == RtConfig::Plain, "SER crashed: probe the pipeline without SER");
        serCrashed.set({"P", RtConfig::Plain, RtCompileState::Verified, "", ""});
        s = decideRtStep(serCrashed, "S", "P", true, true);
        check(s.action == RtAction::Use && s.config == RtConfig::Plain, "SER crashed, plain verified: path tracing without SER");
        serCrashed.set({"P", RtConfig::Plain, RtCompileState::Hung, "", ""});
        s = decideRtStep(serCrashed, "S", "P", true, true);
        check(s.action == RtAction::Disable, "SER crashed and plain hung: path tracing off (rasterizer)");

        RtCompatFile otherDriver;
        otherDriver.set({"S-old-driver", RtConfig::Ser, RtCompileState::Crashed, "", ""});
        s = decideRtStep(otherDriver, "S", "P", true, true);
        check(s.action == RtAction::Probe && s.config == RtConfig::Ser, "a crash recorded for another driver does not apply");
    }

    // --- file formats ----------------------------------------------------------------------------------
    {
        RtCompatFile file;
        file.set({"10de:2d04:9b460000:00000000000000aa", RtConfig::Ser, RtCompileState::Crashed,
                  "check process exit code 0xc0000005, reported 'compiling pathtrace_ser.rgen.spv' | extra", "2026-11-16_10:24:16"});
        file.set({"10de:2d04:9b460000:00000000000000bb", RtConfig::Plain, RtCompileState::Verified, "ok 1300.0 ms", "2026-11-16_10:24:20"});
        const RtCompatFile back = RtCompatFile::parse(file.serialize());
        check(back.records.size() == 2, "compat file round trip keeps both records");
        const RtCompatRecord* r = back.find("10de:2d04:9b460000:00000000000000aa", RtConfig::Ser);
        check(r && r->state == RtCompileState::Crashed && r->when == "2026-11-16_10:24:16" &&
                  r->detail.find("0xc0000005") != std::string::npos && r->detail.find("| extra") != std::string::npos,
              "compat record fields survive (state, time, detail with '|')");
        check(RtCompatFile::parse("garbage line\n# comment\nkey ser unknownstate\n").records.empty(),
              "unknown or malformed lines are skipped");
        RtCompatFile many;
        for (int i = 0; i < 80; ++i) many.set({"k" + std::to_string(i), RtConfig::Ser, RtCompileState::Verified, "", ""});
        check(many.records.size() == RtCompatFile::kMaxRecords && many.find("k79", RtConfig::Ser) && !many.find("k0", RtConfig::Ser),
              "record list is bounded (oldest dropped)");

        RtCompileSentinel sentinel{"10de:2d04:9b460000:00000000000000aa", RtConfig::Ser, "pathtrace_ser_rr_wx.rgen.spv", "now"};
        const auto parsed = parseSentinel(formatSentinel(sentinel));
        check(parsed && parsed->key == sentinel.key && parsed->config == RtConfig::Ser && parsed->pipeline == sentinel.pipeline,
              "compile marker round trip");
        check(!parseSentinel("pipeline x\n").has_value(), "a marker without key / config is rejected");
    }

    // --- how a probe child's end is read -----------------------------------------------------------------
    {
        check(interpretProbe("ok 1234.5 ms\n", 0, false) == RtProbeOutcome::Verified, "probe 'ok' + exit 0: verified");
        check(interpretProbe("compiling pathtrace_ser.rgen.spv\n", 0xC0000005u, false) == RtProbeOutcome::Crashed,
              "probe stopped in the compile with 0xC0000005 (the 621.24 crash): crashed");
        check(interpretProbe("compiling pathtrace_ser.rgen.spv\n", 0xDEADu, true) == RtProbeOutcome::Hung,
              "probe still compiling at the time limit: hung");
        check(interpretProbe("failed vkCreateRayTracingPipelinesKHR returned VK_ERROR_OUT_OF_DEVICE_MEMORY", 3, false) ==
                  RtProbeOutcome::Failed,
              "probe reported a Vulkan error: failed");
        check(interpretProbe("", 1, false) == RtProbeOutcome::Inconclusive, "probe ended before the compile: inconclusive (nothing recorded)");
        check(interpretProbe("", 4, false) == RtProbeOutcome::Inconclusive, "probe without ray tracing (exit 4): inconclusive");
    }

    // --- the child's command line ------------------------------------------------------------------
    {
        const std::wstring line = buildProbeCommandLine(L"C:\\Program Files\\Were\\sponza_renderer.exe", L"C:\\dir with space\\r.result",
                                                        RtConfig::Plain, {"--gpu", "1"});
        check(line.find(L"\"C:\\Program Files\\Were\\sponza_renderer.exe\" \"--rt-probe\" \"C:\\dir with space\\r.result\"") == 0,
              "executable and result path quoted");
        check(line.find(L"\"--no-ser\"") != std::wstring::npos && line.find(L"\"--no-settings\"") != std::wstring::npos &&
                  line.find(L"\"--gpu\" \"1\"") != std::wstring::npos,
              "plain probe passes --no-ser, --no-settings and the GPU choice");
        const std::wstring ser = buildProbeCommandLine(L"a.exe", L"C:\\trailing\\", RtConfig::Ser, {});
        check(ser.find(L"\"--no-ser\"") == std::wstring::npos, "SER probe does not pass --no-ser");
        check(ser.find(L"\"C:\\trailing\\\\\"") != std::wstring::npos, "trailing backslash doubled before the closing quote");
    }

    // --- the whole cycle against files ---------------------------------------------------------------
    {
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "were_rt_guard_test";
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        for (const auto& file : RtCompileGuard::defaultPipelineFiles(dir, RtConfig::Ser)) writeText(file, "spirv " + file.filename().string());
        writeText(dir / "pathtrace.rgen.spv", "spirv plain raygen");
        RtGuardOptions options;
        options.directory = dir;
        options.probe = false; // no child process in a CPU test
        const uint32_t vendor = 0x10DE, device = 0x2D04, driver = 0x9B460000u; // 621.24

        RtCompileGuard first;
        first.configure(options);
        RtCompileGuard::Decision d = first.decide(vendor, device, driver, {}, dir, true);
        check(d.pathTracing && d.config == RtConfig::Ser && d.note.empty(), "fresh start: SER, nothing noted");
        // The engine dies inside the compile (the 621.24 crash): begin without end leaves the marker.
        first.beginCompile(RtConfig::Ser, "pathtrace_ser.rgen.spv");
        check(std::filesystem::exists(dir / "gpu_pipeline_compile.inprogress", ec), "compile marker written before the compile");

        RtCompileGuard second;
        second.configure(options);
        d = second.decide(vendor, device, driver, {}, dir, true);
        check(d.pathTracing && d.config == RtConfig::Plain, "after a crash in the SER compile: path tracing without SER");
        check(!d.note.empty() && d.note.find("621.24") != std::string::npos, "the reason is reported, naming the driver (" + d.note + ")");
        check(!std::filesystem::exists(dir / "gpu_pipeline_compile.inprogress", ec), "marker consumed");
        check(readText(dir / "gpu_compat.ini").find(" ser crashed ") != std::string::npos, "crash recorded in gpu_compat.ini");
        second.beginCompile(RtConfig::Plain, "pathtrace.rgen.spv");
        second.endCompile(true, {}, 1.0);
        check(!std::filesystem::exists(dir / "gpu_pipeline_compile.inprogress", ec), "a compile that returns removes its marker");

        RtCompileGuard third;
        third.configure(options);
        d = third.decide(vendor, device, driver, {}, dir, true);
        check(d.pathTracing && d.config == RtConfig::Plain && !d.note.empty(), "remembered on the next start, and reported again");

        RtCompileGuard newDriver;
        newDriver.configure(options);
        d = newDriver.decide(vendor, device, driver + (1u << 14), {}, dir, true);
        check(d.config == RtConfig::Ser && d.note.empty(), "another driver version: SER is checked again");

        writeText(dir / "pathtrace_ser.rgen.spv", "spirv changed raygen");
        RtCompileGuard newShaders;
        newShaders.configure(options);
        d = newShaders.decide(vendor, device, driver, {}, dir, true);
        check(d.config == RtConfig::Ser, "changed SER shaders: checked again");
        writeText(dir / "pathtrace_ser.rgen.spv", "spirv pathtrace_ser.rgen.spv"); // back to the crashing build

        RtCompileGuard plainFails;
        plainFails.configure(options);
        plainFails.decide(vendor, device, driver, {}, dir, true);
        plainFails.recordFailure(RtConfig::Plain, "vkCreateRayTracingPipelinesKHR returned VK_ERROR_UNKNOWN");
        RtCompileGuard both;
        both.configure(options);
        d = both.decide(vendor, device, driver, {}, dir, true);
        check(!d.pathTracing && d.note.find("path tracing is off") != std::string::npos, "both configurations broken: path tracing off, said why");

        RtGuardOptions reset = options;
        reset.reset = true;
        RtCompileGuard afterReset;
        afterReset.configure(reset);
        d = afterReset.decide(vendor, device, driver, {}, dir, true);
        check(d.pathTracing && d.config == RtConfig::Ser && d.note.empty(), "--rt-compat-reset: everything checked again");

        std::filesystem::remove_all(dir, ec);
    }

    // --- the child process machinery, with a stand-in child (no Vulkan) -------------------------------
#ifdef _WIN32
    {
        std::error_code ec;
        const std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "were_rt_guard_probe_test";
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        for (const auto& file : RtCompileGuard::defaultPipelineFiles(dir, RtConfig::Ser)) writeText(file, "spirv " + file.filename().string());
        writeText(dir / "pathtrace.rgen.spv", "spirv plain raygen");
        RtGuardOptions options;
        options.directory = dir;
        options.executable = thisExecutable();
        options.probe = true;
        options.probeTimeoutSeconds = 3.0;
        const auto probeWith = [&](const std::string& mode, RtConfig config, std::string& detail) {
            RtGuardOptions o = options;
            o.probeArgs = {"--rt-probe-fake", mode};
            RtCompileGuard guard;
            guard.configure(o);
            return guard.runProbe(config, detail);
        };
        std::string detail;
        check(probeWith("ok", RtConfig::Ser, detail) == RtProbeOutcome::Verified, "child process: compiled -> verified (" + detail + ")");
        check(probeWith("crash", RtConfig::Ser, detail) == RtProbeOutcome::Crashed && detail.find("0xc0000005") != std::string::npos,
              "child process: exit 0xC0000005 while compiling -> crashed, exit code reported");
        const auto start = std::chrono::steady_clock::now();
        const RtProbeOutcome hung = probeWith("hang", RtConfig::Ser, detail);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        check(hung == RtProbeOutcome::Hung && seconds < 20.0, std::format("child process: no result within the limit -> hung, ended ({:.1f} s)", seconds));
        check(probeWith("fail", RtConfig::Plain, detail) == RtProbeOutcome::Failed, "child process: Vulkan error -> failed");
        check(probeWith("early", RtConfig::Ser, detail) == RtProbeOutcome::Inconclusive, "child process: ended before compiling -> inconclusive");
        check(!std::filesystem::exists(dir / "gpu_rt_probe_ser.result", ec), "probe result files are cleaned up");

        // The whole start-up decision with real child processes: SER crashes, the plain pipeline compiles.
        RtGuardOptions full = options;
        full.probeArgs = {"--rt-probe-fake", "crash-ser"};
        RtCompileGuard guard;
        guard.configure(full);
        const RtCompileGuard::Decision d = guard.decide(0x10DE, 0x2D04, 0x9B460000u, {}, dir, true);
        check(d.pathTracing && d.config == RtConfig::Plain && !d.note.empty(),
              "start-up with probes: SER check crashes, non-SER check passes -> path tracing without SER, reason given");
        const std::string compat = readText(dir / "gpu_compat.ini");
        check(compat.find(" ser crashed ") != std::string::npos && compat.find(" plain verified ") != std::string::npos,
              "both outcomes recorded in gpu_compat.ini");
        RtCompileGuard again;
        RtGuardOptions noChild = full;
        noChild.probeArgs = {"--rt-probe-fake", "crash"}; // would crash both: must not be started again
        again.configure(noChild);
        const RtCompileGuard::Decision d2 = again.decide(0x10DE, 0x2D04, 0x9B460000u, {}, dir, true);
        check(d2.pathTracing && d2.config == RtConfig::Plain, "next start: recorded results used, no new check process");
        std::filesystem::remove_all(dir, ec);
    }
#endif

    std::printf("Ray tracing compile guard test: %d of %d checks passed\n", g_checks - g_failures, g_checks);
    return g_failures == 0 ? 0 : 1;
}

} // namespace gfx
