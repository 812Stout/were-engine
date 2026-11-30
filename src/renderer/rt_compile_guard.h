// Ray tracing pipeline compilation guard.
//
// 2026-11-16, NVIDIA driver 621.24: every start of the engine (release and development builds, with
// and without the validation layer) ended the process inside vkCreateRayTracingPipelinesKHR with an
// access violation in the driver's ray tracing compiler (nvgpucomp64.dll + 0x5b4ded, called through
// nvrtum64.dll). The pipeline being compiled was the default path tracing pipeline with shader
// execution reordering (pathtrace_ser.rgen + closest hit, any hit, two miss shaders). The SPIR-V
// passes spirv-val and the validation layer, and the same files compiled on driver 610.88.
//
// A crash inside the driver cannot be caught and survived in-process (the compiler's state, its
// locks and heap are unknown afterwards), and a crash in an optional feature must not stop the
// engine from starting. So:
//   1. Probe: before the engine compiles a ray tracing configuration it has not verified on this
//      GPU + driver + shader build, a hidden child process (the same executable, --rt-probe) compiles
//      it. If the child crashes, hangs or fails, the configuration is recorded as broken and the next
//      one is tried: SER -> without SER -> path tracing off (rasterizer).
//   2. Sentinel: every in-process ray tracing pipeline compile (including the variants created on
//      first use, mid-session) writes a marker file first and removes it afterwards. A marker found at
//      the next start means that compile ended the process: the configuration is recorded as crashed.
//   3. Results persist in gpu_compat.ini next to the executable, keyed by GPU, driver version and a
//      hash of the shader files, so a driver update or a shader change is checked again. Nothing is
//      hidden: every decision is logged as an error with the reason and the way to undo it
//      (--rt-compat-reset).
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gfx {

// Which ray generation shader family the path tracer compiles.
enum class RtConfig { Ser, Plain };
const char* rtConfigName(RtConfig config); // "ser" / "plain"

// GPU + driver + shader build a result applies to.
struct RtCompileKey {
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t driverVersion = 0;
    uint64_t shaderHash = 0; // FNV-1a over the SPIR-V files the default pipeline of a configuration compiles
    std::string str() const; // "10de:2d04:9b460000:0123456789abcdef"
};

enum class RtCompileState { Verified, Crashed, Failed, Hung };
const char* rtCompileStateName(RtCompileState state);
std::optional<RtCompileState> parseRtCompileState(std::string_view text);

struct RtCompatRecord {
    std::string key;    // RtCompileKey::str()
    RtConfig config = RtConfig::Ser;
    RtCompileState state = RtCompileState::Verified;
    std::string detail; // what happened (exit code, VkResult, pipeline name)
    std::string when;   // local time stamp
};

// gpu_compat.ini: one record per line, "key config state when | detail"; '#' starts a comment.
struct RtCompatFile {
    std::vector<RtCompatRecord> records;
    static RtCompatFile parse(std::string_view text);
    std::string serialize() const;
    const RtCompatRecord* find(const std::string& key, RtConfig config) const;
    void set(RtCompatRecord record); // replaces the record of the same key + configuration
    static constexpr size_t kMaxRecords = 64; // oldest dropped first
};

// The marker an in-process compile leaves behind if it never returns.
struct RtCompileSentinel {
    std::string key;
    RtConfig config = RtConfig::Ser;
    std::string pipeline; // e.g. pathtrace_ser_rr_wx.rgen.spv
    std::string when;
};
std::string formatSentinel(const RtCompileSentinel& sentinel);
std::optional<RtCompileSentinel> parseSentinel(std::string_view text);

// What the probe child reported (its result file) and how it ended.
enum class RtProbeOutcome { Verified, Crashed, Failed, Hung, Inconclusive };
// resultText: the child's result file ("compiling <pipeline>" before the compile, "ok <ms>" after it,
// "failed <reason>" on a Vulkan error). exitCode: the child's exit code; timedOut: it was ended after
// the time limit. Inconclusive = the child ended before it reached the compile (nothing learned).
RtProbeOutcome interpretProbe(std::string_view resultText, uint32_t exitCode, bool timedOut);

// The decision between configurations, given what is known. Pure: no files, no processes.
enum class RtAction { Use, Probe, Disable };
struct RtStep {
    RtAction action = RtAction::Use;
    RtConfig config = RtConfig::Plain;
};
// serSupported: the device enabled shader execution reordering (and the user did not turn it off).
// probeEnabled: unverified configurations are probed in a child process first.
RtStep decideRtStep(const RtCompatFile& compat, const std::string& serKey, const std::string& plainKey, bool serSupported,
                    bool probeEnabled);

uint64_t fnv1a64(const void* data, size_t size, uint64_t hash = 0xcbf29ce484222325ull);
// Hash of these files' contents (missing files hash as their name, so a missing file changes the key).
uint64_t hashFiles(const std::vector<std::filesystem::path>& files);

// Command line of the probe child (quoted for CreateProcessW).
std::wstring buildProbeCommandLine(const std::filesystem::path& executable, const std::filesystem::path& resultFile, RtConfig config,
                                   const std::vector<std::string>& extraArgs);

struct RtGuardOptions {
    std::filesystem::path directory;        // gpu_compat.ini and the compile sentinel live here
    std::filesystem::path executable;       // for the probe child
    bool probe = true;                      // --no-rt-probe: compile unverified configurations in-process
    bool reset = false;                     // --rt-compat-reset: forget every recorded result first
    std::filesystem::path probeResult;      // set in the probe child (--rt-probe <file>)
    std::vector<std::string> probeArgs;     // forwarded to the child (GPU selection)
    double probeTimeoutSeconds = 180.0;
};

// The guard as the path tracer uses it.
class RtCompileGuard {
public:
    void configure(const RtGuardOptions& options) { m_options = options; }
    const RtGuardOptions& options() const { return m_options; }
    bool isProbeChild() const { return !m_options.probeResult.empty(); }

    // Startup (not in the probe child): records a sentinel left by a crashed previous run, then
    // decides the configuration, probing in child processes where needed. 'serSupported': the device
    // has shader execution reordering enabled. Returns nullopt when path tracing must stay off.
    struct Decision {
        bool pathTracing = true;
        RtConfig config = RtConfig::Plain;
        std::string note; // empty, or why the preferred configuration is not used
    };
    Decision decide(uint32_t vendorId, uint32_t deviceId, uint32_t driverVersion, const std::string& driverText,
                    const std::filesystem::path& shaderDirectory, bool serSupported);

    // Around every in-process ray tracing pipeline compile. In the probe child, begin() writes
    // "compiling" to the result file and end() writes the result and ends the process.
    void beginCompile(RtConfig config, const std::string& pipeline);
    void endCompile(bool success, const std::string& detail, double milliseconds);
    // A compile returned a Vulkan error in-process: recorded (the next start avoids the configuration).
    void recordFailure(RtConfig config, const std::string& detail);

    static std::vector<std::filesystem::path> defaultPipelineFiles(const std::filesystem::path& shaderDirectory, RtConfig config);

    // Starts the compile check child for one configuration and reads how it ended.
    RtProbeOutcome runProbe(RtConfig config, std::string& detail);

private:
    RtCompileKey keyFor(RtConfig config) const;
    void load();
    void save() const;
    std::filesystem::path compatPath() const { return m_options.directory / "gpu_compat.ini"; }
    std::filesystem::path sentinelPath() const { return m_options.directory / "gpu_pipeline_compile.inprogress"; }

    RtGuardOptions m_options;
    RtCompatFile m_compat;
    uint32_t m_vendorId = 0, m_deviceId = 0, m_driverVersion = 0;
    std::string m_driverText;
    std::filesystem::path m_shaderDirectory;
    bool m_sentinelOpen = false;
};

// CPU-only test (--rt-guard-test). 0 = passed. Includes the child-process machinery, with this
// executable started as a stand-in child (--rt-probe-fake) that imitates each outcome without Vulkan.
int runRtCompileGuardTest();
// The stand-in child: mode ok | crash (exit 0xC0000005 inside "compiling") | crash-ser (crash unless
// --no-ser) | hang | fail | early (ends before "compiling").
int runRtProbeFake(const std::string& mode, const std::filesystem::path& resultFile, bool plain);

} // namespace gfx
