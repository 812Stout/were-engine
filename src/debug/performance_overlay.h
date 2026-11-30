// Real-time performance overlay built on DebugDraw's 2D text and rectangles.
// Shows frame statistics, scene/GPU-memory counters and the CPU/GPU timing breakdowns.
// When the mode is Off, build() returns immediately and nothing is drawn.
#pragma once

#include "renderer/renderer.h"
#include "renderer/vulkan_context.h"

#include <string>

namespace prof {
class CpuProfiler;
class GpuProfiler;
} // namespace prof

namespace dbg {

class DebugDraw;

struct OverlayData {
    std::string deviceName;
    uint32_t width = 0;
    uint32_t height = 0;
    const char* presentMode = "";

    gfx::RenderStats renderStats;
    uint32_t meshCount = 0;
    uint32_t primitiveCount = 0;
    uint32_t materialCount = 0;
    uint32_t textureCount = 0;
    uint32_t compressedTextureCount = 0;
    uint64_t sceneTriangles = 0;

    gfx::GpuMemoryStats memory;
    gfx::GpuMemoryBreakdown breakdown;

    bool validationEnabled = false;
    uint32_t validationErrors = 0;
    uint32_t validationWarnings = 0;
    uint32_t logWarnings = 0;
    uint32_t logErrors = 0;

    const char* debugViewName = "";
    const char* shadingModelName = "";
    const char* tonemapperName = "";
    const char* renderModeName = "";
    const char* shadowTechniqueName = "";
    bool rayTracingAvailable = false;
    // Path tracing workload (the raster draw / culling numbers do not apply to it).
    uint32_t tlasInstances = 0;
    uint32_t blasCount = 0;
    double raysPerPixel = 0.0;      // 0 = not measured (reference accumulation mode)
    double historyReused = 0.0;     // fraction of surface pixels
    std::string reconstruction;     // which denoiser produced the image (path tracing), empty = none
    bool debugViewFallback = false; // the selected view is not available in this renderer: showing lit
    uint32_t parallaxMaterials = 0; // materials rendered with parallax occlusion mapping
    bool shadowsEnabled = false;
    uint32_t cascadeCount = 0;
    uint32_t shadowResolution = 0;
    bool fxaa = false;
    float exposureEv = 0.0f;
    bool environmentLoaded = false;
    bool environmentLighting = false;
    bool frustumCulling = true;
    bool cullingFrozen = false;
    bool wireframe = false;
    bool sceneDebugDraw = false;
    bool profilingEnabled = true;

    glm::vec3 cameraPosition{0.0f};
    float cameraSpeed = 0.0f;
};

class PerformanceOverlay {
public:
    enum class Mode { Off, Compact, Full };

    Mode mode = Mode::Compact;
    void cycleMode() { mode = static_cast<Mode>((static_cast<int>(mode) + 1) % 3); }

    void build(DebugDraw& draw, const OverlayData& data, const prof::CpuProfiler& cpu, const prof::GpuProfiler& gpu);
};

} // namespace dbg
