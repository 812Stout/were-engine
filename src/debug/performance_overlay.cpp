#include "debug/performance_overlay.h"

#include "debug/cpu_profiler.h"
#include "debug/debug_draw.h"
#include "debug/gpu_profiler.h"

#include <algorithm>
#include <format>
#include <vector>

namespace dbg {

namespace {

constexpr Color kText = rgba(235, 235, 235);
constexpr Color kDim = rgba(150, 155, 165);
constexpr Color kHeader = rgba(110, 200, 255);
constexpr Color kGood = rgba(110, 220, 120);
constexpr Color kWarn = rgba(250, 210, 70);
constexpr Color kBad = rgba(250, 90, 80);
constexpr Color kPanel = rgba(12, 14, 20, 232);
constexpr Color kCpuBar = rgba(90, 170, 250, 200);
constexpr Color kGpuBar = rgba(250, 160, 70, 200);
constexpr Color kIdleBar = rgba(110, 110, 120, 160);

constexpr float kFrameBudgetMs = 1000.0f / 60.0f;
constexpr size_t kMaxRowsPerThread = 28;

struct Row {
    std::string text;
    Color color = kText;
    float bar = -1.0f; // < 0 = no bar, otherwise fraction of the frame budget
    Color barColor = kCpuBar;
    float extraHeight = 0.0f; // reserved space below the row (graph)
};

Color frameTimeColor(float ms) { return ms <= kFrameBudgetMs * 1.05f ? kGood : ms <= 33.4f ? kWarn : kBad; }

std::string megabytes(uint64_t bytes) { return std::format("{:.0f} MiB", static_cast<double>(bytes) / (1024.0 * 1024.0)); }
std::string gigabytes(uint64_t bytes) {
    return std::format("{:.2f} GiB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
}

std::string triangleString(uint64_t count) {
    return count >= 1000000 ? std::format("{:.2f}M", static_cast<double>(count) / 1e6)
                            : std::format("{:.1f}k", static_cast<double>(count) / 1e3);
}

} // namespace

void PerformanceOverlay::build(DebugDraw& draw, const OverlayData& data, const prof::CpuProfiler& cpu,
                               const prof::GpuProfiler& gpu) {
    if (mode == Mode::Off || !draw.enabled()) return;

    const prof::CpuFrame& cpuFrame = cpu.lastFrame();
    const prof::CpuThreadFrame* mainThread = nullptr;
    for (const prof::CpuThreadFrame& thread : cpuFrame.threads)
        if (thread.name == "main") mainThread = &thread;

    const float frameMs = cpu.averageFrameMs();
    // CPU frame time = work on the main thread, excluding time spent waiting (vsync, GPU).
    const float cpuWorkMs = mainThread ? std::max(mainThread->totalMs - mainThread->idleMs, 0.0f) : 0.0f;
    const bool gpuTimings = gpu.enabled() && !gpu.results().empty();

    std::vector<Row> rows;
    const auto add = [&rows](std::string text, Color color = kText) { rows.push_back({std::move(text), color}); };

    // --- summary (both modes) ----------------------------------------------------------------
    add(std::format("{:6.1f} fps   frame {:6.2f} ms   cpu {:5.2f} ms   gpu {}", cpu.fps(), frameMs, cpuWorkMs,
                    gpuTimings ? std::format("{:5.2f} ms", gpu.averageFrameMs()) : std::string("n/a")),
        frameTimeColor(frameMs));

    // Path tracing: the workload is rays against the whole scene (every TLAS instance - off-screen
    // geometry still casts shadows, reflects and bounces light); raster draw counts do not apply.
    const auto pathTracingLine = [&] {
        return std::format("path traced: {} TLAS instances / {} BLAS (no culling: off-screen geometry contributes)   {}   "
                           "{} spp", data.tlasInstances, data.blasCount,
                           data.raysPerPixel > 0.0 ? std::format("{:.1f} rays/px", data.raysPerPixel) : std::string("rays/px: n/a"),
                           data.renderStats.pathTracerSamples);
    };
    if (mode == Mode::Compact) {
        if (data.renderStats.pathTraced)
            add(pathTracingLine() + std::format("   GPU mem {} / {}", gigabytes(data.memory.usedBytes), gigabytes(data.memory.budgetBytes)), kDim);
        else
            add(std::format("{} draws ({}/{} visible)   {} tris   GPU mem {} / {}", data.renderStats.drawCalls,
                            data.renderStats.visibleDraws, data.renderStats.totalDraws,
                            triangleString(data.renderStats.triangles), gigabytes(data.memory.usedBytes),
                            gigabytes(data.memory.budgetBytes)),
                kDim);
    } else {
        add(std::format("frame min {:.2f}  max {:.2f} ms over {} frames   [60 fps budget {:.1f} ms]", cpu.minFrameMs(),
                        cpu.maxFrameMs(), prof::CpuProfiler::kHistorySize, kFrameBudgetMs),
            kDim);
        rows.back().extraHeight = 54.0f; // frame time graph

        add(std::format("{}   {}x{}   {}", data.deviceName, data.width, data.height, data.presentMode), kDim);

        add("SCENE", kHeader);
        if (data.renderStats.pathTraced) {
            add(pathTracingLine());
            if (!data.reconstruction.empty()) add("reconstruction: " + data.reconstruction, kDim);
            if (data.historyReused > 0.0) add(std::format("denoiser history reused for {:.1f} % of surface pixels", 100.0 * data.historyReused), kDim);
        } else {
            add(std::format("draw calls {:5}   visible {}/{} (frustum culled)   triangles {} of {}", data.renderStats.drawCalls,
                            data.renderStats.visibleDraws, data.renderStats.totalDraws,
                            triangleString(data.renderStats.triangles), triangleString(data.sceneTriangles)));
        }
        add(std::format("meshes {}   primitives {}   materials {}   textures {} ({} BC)", data.meshCount,
                        data.primitiveCount, data.materialCount, data.textureCount, data.compressedTextureCount));
        add(std::format("shadows {}   {} draws / {} tris", data.shadowsEnabled ?
                        std::format("{} x {}px", data.cascadeCount, data.shadowResolution) : std::string("off"),
                        data.renderStats.shadowDrawCalls, triangleString(data.renderStats.shadowTriangles)));

        add("RENDERING", kHeader);
        add(std::format("renderer {}{}   sun shadows {}   parallax {}", data.renderModeName,
                        data.renderStats.pathTraced ? std::format(" ({} samples, +{}/frame)", data.renderStats.pathTracerSamples,
                                                                  data.renderStats.pathTracerFrameSamples)
                                                    : std::string(),
                        data.shadowTechniqueName,
                        data.parallaxMaterials ? std::format("{} materials", data.parallaxMaterials) : std::string("off")));
        add(std::format("shading {}   exposure {:+.1f} EV   {}   FXAA {}", data.shadingModelName, data.exposureEv,
                        data.tonemapperName, data.fxaa ? "on" : "off"));
        add(std::format("environment {}", !data.environmentLoaded ? std::string("not loaded")
                                          : data.environmentLighting ? std::string("lighting on")
                                                                     : std::string("loaded, lighting off")));

        add("GPU MEMORY", kHeader);
        if (data.memory.budgetAvailable)
            add(std::format("process {} of {} budget   allocated {}", gigabytes(data.memory.usedBytes),
                            gigabytes(data.memory.budgetBytes), megabytes(data.memory.allocatedBytes)),
                data.memory.usedBytes > data.memory.budgetBytes * 9 / 10 ? kBad : kText);
        else
            add(std::format("allocated {} (VK_EXT_memory_budget unavailable)", megabytes(data.memory.allocatedBytes)));
        add(std::format("textures {}   geometry {}   shadows {}   env {}   targets {}",
                        megabytes(data.breakdown.textures), megabytes(data.breakdown.geometry),
                        megabytes(data.breakdown.shadowMaps), megabytes(data.breakdown.environment),
                        megabytes(data.breakdown.renderTargets)));
        if (data.rayTracingAvailable)
            add(std::format("ray tracing: acceleration structures {}   path tracer {}",
                            megabytes(data.breakdown.accelerationStructures), megabytes(data.breakdown.pathTracer)));

        add("STATE", kHeader);
        add(std::format("view: {}{}   culling: {}   wireframe: {}   debug draw: {}", data.debugViewName,
                        data.debugViewFallback ? " (not available here: lit)" : "",
                        data.renderStats.pathTraced ? std::string("n/a (raster only)")
                                                    : std::string(data.frustumCulling ? "on" : "off") + (data.cullingFrozen ? " (frozen)" : ""),
                        data.renderStats.pathTraced ? "n/a" : (data.wireframe ? "on" : "off"), data.sceneDebugDraw ? "on" : "off"),
            data.debugViewFallback ? kBad : kText);
        add(std::format("camera ({:.2f}, {:.2f}, {:.2f})   speed {:.1f} m/s", data.cameraPosition.x,
                        data.cameraPosition.y, data.cameraPosition.z, data.cameraSpeed));
        {
            const bool problems = data.validationErrors > 0 || data.logErrors > 0;
            const bool warnings = data.validationWarnings > 0 || data.logWarnings > 0;
            add(std::format("validation: {}   log: {} warnings, {} errors",
                            data.validationEnabled
                                ? std::format("{} errors, {} warnings", data.validationErrors, data.validationWarnings)
                                : std::string("off"),
                            data.logWarnings, data.logErrors),
                problems ? kBad : warnings ? kWarn : kText);
        }

        // --- CPU breakdown ----------------------------------------------------------------
        if (!data.profilingEnabled) {
            add("PROFILING DISABLED (P)", kWarn);
        } else {
            add(std::format("{:<30}{:>8}{:>8}{:>8}{:>6}", "CPU", "ms", "avg", "max", "calls"), kHeader);
            for (const prof::CpuThreadFrame& thread : cpuFrame.threads) {
                if (thread.name != "main")
                    add(std::format("[{}] {:.2f} ms", thread.name, thread.totalMs), kDim);
                size_t shown = 0;
                for (const prof::CpuScopeStat& scope : thread.scopes) {
                    if (shown++ >= kMaxRowsPerThread) {
                        add(std::format("  ... {} more scopes", thread.scopes.size() - kMaxRowsPerThread), kDim);
                        break;
                    }
                    const std::string label = std::string(static_cast<size_t>(scope.depth) * 2 + 1, ' ') + scope.name;
                    Row row;
                    row.text = std::format("{:<30.30}{:>8.3f}{:>8.3f}{:>8.3f}{:>6}", label, scope.ms, scope.avgMs,
                                           scope.maxMs, scope.calls);
                    row.color = scope.idle ? kDim : kText;
                    row.bar = scope.avgMs / kFrameBudgetMs;
                    row.barColor = scope.idle ? kIdleBar : kCpuBar;
                    rows.push_back(std::move(row));
                }
            }

            // --- GPU breakdown ------------------------------------------------------------
            add(std::format("{:<30}{:>8}{:>8}", "GPU", "ms", "avg"), kHeader);
            if (!gpu.supported()) {
                add(" timestamp queries unsupported on this device", kWarn);
            } else if (gpu.results().empty()) {
                add(" waiting for results...", kDim);
            } else {
                for (const prof::GpuScopeResult& scope : gpu.results()) {
                    const std::string label = std::string(static_cast<size_t>(scope.depth) * 2 + 1, ' ') + scope.name;
                    Row row;
                    row.text = std::format("{:<30.30}{:>8.3f}{:>8.3f}", label, scope.ms, scope.avgMs);
                    row.bar = scope.avgMs / kFrameBudgetMs;
                    row.barColor = kGpuBar;
                    rows.push_back(std::move(row));
                }
            }
        }

        add("F1 overlay  F2 debug draw  F3 view  F4 wireframe  F5 dump  F6 shadows  F7 FXAA  F8 shadow maps", kDim);
        add("F9 shading model  F10 developer UI  +/- exposure  F freeze cull  P profiling", kDim);
    }

    // --- layout ----------------------------------------------------------------------------------
    const float lineHeight = draw.lineHeight();
    const float padding = 8.0f;
    const float barWidth = 110.0f;
    const float originX = 10.0f;
    const float originY = 10.0f;

    float textWidth = 0.0f;
    float barColumn = 0.0f; // x offset where bars start (right of the widest row that has one)
    float contentHeight = 0.0f;
    bool anyBar = false;
    for (const Row& row : rows) {
        const float width = draw.textWidth(row.text);
        textWidth = std::max(textWidth, width);
        if (row.bar >= 0.0f) {
            barColumn = std::max(barColumn, width);
            anyBar = true;
        }
        contentHeight += lineHeight + row.extraHeight;
    }
    const float graphWidth = mode == Mode::Full ? static_cast<float>(prof::CpuProfiler::kHistorySize) * 2.0f : 0.0f;
    float panelWidth = std::max(textWidth, graphWidth);
    if (anyBar) panelWidth = std::max(panelWidth, barColumn + 10.0f + barWidth);
    panelWidth += padding * 2.0f;

    draw.rect(originX, originY, panelWidth, contentHeight + padding * 2.0f, kPanel);

    float y = originY + padding;
    const float x = originX + padding;
    for (const Row& row : rows) {
        if (row.bar >= 0.0f) {
            const float fraction = std::clamp(row.bar, 0.0f, 1.0f);
            const float barX = x + barColumn + 10.0f;
            draw.rect(barX, y + 3.0f, barWidth, lineHeight - 6.0f, rgba(255, 255, 255, 18));
            if (fraction > 0.0f)
                draw.rect(barX, y + 3.0f, std::max(barWidth * fraction, 1.0f), lineHeight - 6.0f,
                          row.bar > 1.0f ? kBad : row.barColor);
        }
        draw.text(x, y, row.text, row.color);
        y += lineHeight;

        if (row.extraHeight > 0.0f) {
            // Frame time graph: one 2 px column per frame, newest on the right.
            const float graphHeight = row.extraHeight - 8.0f;
            const float graphTop = y + 2.0f;
            const float scaleMs = std::max(2.0f * kFrameBudgetMs, cpu.maxFrameMs());
            draw.rect(x, graphTop, graphWidth, graphHeight, rgba(255, 255, 255, 14));
            const auto& history = cpu.frameHistory();
            const size_t head = cpu.historyHead();
            for (size_t i = 0; i < prof::CpuProfiler::kHistorySize; ++i) {
                const float ms = history[(head + i) % prof::CpuProfiler::kHistorySize];
                if (ms <= 0.0f) continue;
                const float h = std::clamp(ms / scaleMs, 0.0f, 1.0f) * graphHeight;
                draw.rect(x + static_cast<float>(i) * 2.0f, graphTop + graphHeight - h, 2.0f, h, frameTimeColor(ms));
            }
            // Guide line at the 60 fps budget.
            const float guideY = graphTop + graphHeight - (kFrameBudgetMs / scaleMs) * graphHeight;
            draw.rect(x, guideY, graphWidth, 1.0f, rgba(255, 255, 255, 110));
            y += row.extraHeight;
        }
    }
}

} // namespace dbg
