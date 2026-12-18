#include "renderer/render_safety_test.h"
#include "core/application.h"
#include "debug/gpu_profiler.h"
#include "renderer/ray_reconstruction.h"

#include <glm/gtc/packing.hpp>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>

namespace {
using glm::vec2;
using glm::vec4;
#include "../../shaders/reprojection.glsl"
}

namespace gfx {
int runRenderSafetyTest() {
    int checks = 0, failures = 0;
    const auto check = [&](bool ok, const char* name) {
        ++checks;
        if (!ok) ++failures;
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    };
    const vec2 size(1920.0f, 1080.0f), rejected(65504.0f);
    const vec4 center(0.0f, 0.0f, 0.0f, 1.0f);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    check(reprojectionMotion(center, center, size) == vec2(0.0f), "stationary camera retains zero motion");
    check(reprojectionMotion(center, vec4(0.25f, -0.5f, 0.0f, 1.0f), size) == vec2(240.0f, -270.0f),
          "valid reprojection preserves motion magnitude and direction");
    check(reprojectionMotion(center, vec4(1.0f, 0.0f, 0.0f, 1e-6f), size) == rejected,
          "original near-plane overflow rejects history");
    check(reprojectionMotion(center, vec4(1.0f, 0.0f, 0.0f, 0.001f), size) == rejected,
          "finite float32 motion outside float16 range rejects history");
    bool invalidRejected = true;
    for (float w : {0.0f, -1.0f, nan, inf, -inf, 1e-8f}) {
        invalidRejected &= reprojectionMotion(center, vec4(1.0f, 0.0f, 0.0f, w), size) == rejected;
        invalidRejected &= reprojectionMotion(vec4(1.0f, 0.0f, 0.0f, w), center, size) == rejected;
    }
    check(invalidRejected, "invalid current and previous W reject history");
    check(reprojectionMotion(center, vec4(nan, 0.0f, 0.0f, 1.0f), size) == rejected &&
          reprojectionMotion(center, vec4(0.0f, inf, 0.0f, 1.0f), size) == rejected,
          "nonfinite projected coordinates reject history");
    const vec2 halfRejected = glm::unpackHalf2x16(glm::packHalf2x16(rejected));
    check(halfRejected == rejected && halfRejected.x > size.x && halfRejected.y > size.y,
          "rejection vector remains finite after half conversion and is outside history");
    check(reprojectionDepth16(42.0f) == 42.0f && reprojectionDepth16(65504.0f) == 65504.0f &&
          reprojectionDepth16(70000.0f) == 0.0f && reprojectionDepth16(nan) == 0.0f && reprojectionDepth16(inf) == 0.0f,
          "custom denoiser depth cannot overflow its half-float channel");
    std::mt19937 random(17);
    std::uniform_real_distribution<float> xy(-10000.0f, 10000.0f), w(-0.01f, 1.0f);
    bool finiteStored = true;
    for (int i = 0; i < 50000; ++i) {
        const vec4 a(xy(random), xy(random), 0.0f, w(random));
        const vec4 b(xy(random), xy(random), 0.0f, w(random));
        const vec2 stored = glm::unpackHalf2x16(glm::packHalf2x16(reprojectionMotion(a, b, size)));
        finiteStored &= std::isfinite(stored.x) && std::isfinite(stored.y);
    }
    check(finiteStored, "50,000 reprojections stay finite after actual half conversion");
    check(DenoiserSettings{}.backend == DenoiserBackend::DlssRayReconstruction,
          "fresh settings default to DLSS Ray Reconstruction");
    check(!core::AppOptions{}.gpuDiagnostics && !ContextDesc{}.gpuDiagnostics && !VulkanContext{}.gpuDiagnostics,
          "extra diagnostics default off without changing denoiser selection");
    // Exercise the real settings serializer in an isolated temporary directory, never the user's INI.
    const auto directory = std::filesystem::temp_directory_path() /
        ("were-render-safety-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Cannot create isolated settings test directory");
    for (DenoiserBackend backend : {DenoiserBackend::Custom, DenoiserBackend::DlssRayReconstruction}) {
        DenoiserSettings saved;
        saved.backend = backend;
        saved.rrPreset = 5;
        core::SettingsFile file;
        file.addEnum("denoiser.backend", &saved.backend, static_cast<uint32_t>(DenoiserBackend::Count));
        file.add("denoiser.rr_preset", &saved.rrPreset, 0u, 6u);
        const auto path = directory / (backend == DenoiserBackend::Custom ? "custom.ini" : "dlss.ini");
        const bool wrote = file.save(path);
        saved.backend = backend == DenoiserBackend::Custom ? DenoiserBackend::DlssRayReconstruction : DenoiserBackend::Custom;
        saved.rrPreset = 4;
        check(wrote && file.load(path) && saved.backend == backend && saved.rrPreset == 5,
              backend == DenoiserBackend::Custom ? "saved custom backend and preset override defaults" :
                                                  "saved DLSS backend and preset override defaults");
        std::filesystem::remove(path);
    }
    std::filesystem::remove(directory);
    // No Vulkan function is loaded: the genuine no-ray-tracing capability check returns before NGX.
    VulkanContext context;
    RayReconstruction rr;
    rr.init(context, {});
    check(!rr.available() && !rr.allocated(), "hardware without ray tracing initializes no NGX feature or guide resources");
    prof::GpuProfiler profiler;
    bool threw = false;
    bool reachedConsumer = false;
    try {
        rr.record(VK_NULL_HANDLE, {}, profiler);
        reachedConsumer = true;
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw && !reachedConsumer, "unavailable evaluation aborts before a caller can consume the output");
    rr.shutdown();
    std::printf("Render safety: %d checks, %d failed (CPU only)\n", checks, failures);
    return failures ? 1 : 0;
}
}
