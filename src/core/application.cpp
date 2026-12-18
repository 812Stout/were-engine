#include "core/application.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/hang_watchdog.h"
#include "debug/cpu_profiler.h"
#include "debug/debug_draw.h"
#include "renderer/brdf_validation.h"
#include "renderer/ray_reconstruction.h"
#include "scene/scene.h"
#include "scene/scene_loader.h"

#include <GLFW/glfw3.h>

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <stb_image_write.h> // implementation lives in renderer.cpp
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <cmath>
#include <string_view>

namespace core {

namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

dbg::Color toDebugColor(const glm::vec3& linear) {
    const auto toByte = [](float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f); };
    return dbg::rgba(toByte(linear.r), toByte(linear.g), toByte(linear.b));
}

// Same tints as the shadow-cascade debug view in surface.glsl.
const dbg::Color kCascadeColors[gfx::kMaxShadowCascades] = {dbg::rgba(255, 64, 64), dbg::rgba(64, 255, 64),
                                                            dbg::rgba(80, 100, 255), dbg::rgba(255, 230, 50)};

const char* shadingModelName(gfx::ShadingModel model) {
    return model == gfx::ShadingModel::Pbr ? "PBR (pbr_brdf.glsl)" : "legacy (Blinn-Phong)";
}

} // namespace

Application::Application(const AppOptions& options)
    : m_options(options), m_window(options.width, options.height, "Sponza Renderer", options.rtProbeResult.empty()) {
    {
        const glm::ivec2 size = m_window.framebufferSize();
        m_windowState.setInitialSize(size.x, size.y);
    }
    const Clock::time_point startupBegin = Clock::now();
    m_scenePath = options.scenePath;

    // --- settings: defaults, then the settings file, then the command line --------------------
    m_settingsPath = options.settingsPath.empty() ? options.executableDirectory / "sponza_settings.ini"
                                                  : options.settingsPath;
    registerSettings();
    if (settingsFileEnabled()) loadSettings();
    if (options.maxTextureSize) m_maxTextureSize = *options.maxTextureSize;
    if (options.compressTextures) m_compressTextures = *options.compressTextures;
    if (options.vsync) m_vsync = *options.vsync;
    if (options.overlayMode) m_overlayMode = *options.overlayMode;
    if (options.debugDraw) m_sceneDebugDraw = *options.debugDraw;
    for (const auto& apply : options.renderOverrides) apply(m_settings);
    initWeather();
    initFire();
    m_overlay.mode = static_cast<dbg::PerformanceOverlay::Mode>(std::clamp(m_overlayMode, 0, 2));
    if (!gfx::kPbrAvailable) m_settings.shadingModel = gfx::ShadingModel::Legacy;

    // Debug text: a monospace system font baked at a size that follows the display scaling.
    m_debugFont.bake(15.0f * m_window.contentScale());
    dbg::debugDraw().setFont(&m_debugFont);

    gfx::ContextDesc contextDesc;
    contextDesc.enableValidation = options.validation || options.validationSync || options.validationGpuAssisted;
    contextDesc.validationSync = options.validationSync;
    contextDesc.gpuDiagnostics = options.gpuDiagnostics;
    contextDesc.validationGpuAssisted = options.validationGpuAssisted;
    contextDesc.preferredGpuIndex = options.gpuIndex;
    contextDesc.enableRayTracing = options.rayTracing;
    contextDesc.enableInvocationReorder = options.invocationReorder;
    // DLSS Ray Reconstruction (NGX) needs a few instance / device extensions, enabled where offered.
    if (options.rayTracing) {
        contextDesc.extraInstanceExtensions = gfx::RayReconstruction::requiredInstanceExtensions();
        contextDesc.extraDeviceExtensions = [](VkInstance instance, VkPhysicalDevice physicalDevice) {
            return gfx::RayReconstruction::requiredDeviceExtensions(instance, physicalDevice);
        };
    }
    // The validation layer built by vcpkg is copied next to the executable by the build.
    if (std::filesystem::exists(options.executableDirectory / "VkLayer_khronos_validation.json"))
        contextDesc.layerSearchPath = options.executableDirectory.string();
    m_context.init(m_window.handle(), contextDesc);

    // Ray tracing compile guard: probe unverified configurations in a child process, remember results
    // per GPU / driver / shader build (renderer/rt_compile_guard.h).
    gfx::RtGuardOptions rtGuard;
    rtGuard.directory = options.executableDirectory;
    rtGuard.executable = options.executablePath;
    rtGuard.probe = options.rtProbe && !options.executablePath.empty();
    rtGuard.reset = options.rtCompatReset;
    rtGuard.probeResult = options.rtProbeResult;
    if (options.gpuIndex >= 0) rtGuard.probeArgs = {"--gpu", std::to_string(options.gpuIndex)};
    m_renderer = std::make_unique<gfx::Renderer>(m_context, m_window, options.executableDirectory / "shaders",
                                                 m_debugFont, m_vsync, rtGuard);
    if (!options.rtProbeResult.empty()) {
        // Compile check child: the path tracer ends the process right after its compile. Getting here
        // means it never reached the compile (no ray tracing on this device): nothing was learned.
        LOG_ERROR("rt", "Compile check: the path tracing pipeline was not compiled (ray tracing: {})", m_context.rayTracingStatus);
        core::logShutdown();
        std::_Exit(4);
    }
    // Audio first: its assets decode on a worker thread while the scene loads.
    initAudio();

    {
        CPU_PROFILE_SCOPE("Startup");
        {
            CPU_PROFILE_SCOPE("Load Scene");
            const Clock::time_point start = Clock::now();
            scene::SceneLoadOptions loadOptions;
            loadOptions.textures = textureOptions();
            loadOptions.inferTransmission = options.inferTransmission;
            {
                // CPU work that can take minutes on a cold texture cache: not a startup hang.
                core::watchdogStage("startup: loading the scene");
                core::WatchdogPause pause;
                m_scene = scene::loadScene(options.scenePath, loadOptions);
            }
            core::watchdogStage("startup: uploading the scene and building acceleration structures");

            // Parallax occlusion mapping inputs: explicit height map assignments (sidecar file,
            // command line) and the optional procedural test material. Applied to the scene in
            // memory before it is uploaded; the files on disk are never touched.
            m_materialBase = scene::captureMaterialBaseState(*m_scene);
            std::filesystem::path heightMapList = options.heightMapList;
            if (heightMapList.empty() && std::filesystem::exists(options.executableDirectory / "height_maps.txt"))
                heightMapList = options.executableDirectory / "height_maps.txt";
            if (!heightMapList.empty()) m_heightMaps = scene::loadHeightMapSidecar(heightMapList);
            for (const std::string& text : options.heightMaps) {
                scene::HeightMapAssignment assignment;
                if (scene::parseHeightMapAssignment(text, assignment))
                    m_heightMaps.push_back(std::move(assignment));
                else
                    LOG_ERROR("pom", "--height-map expects material=image[,scale], got '{}'", text);
            }
            const int floorMaterial = findMaterial("floor_01");
            if (m_pomTestMaterial < 0 || m_pomTestMaterial >= static_cast<int>(m_scene->materials.size()) ||
                !settingsFileEnabled())
                m_pomTestMaterial = std::max(floorMaterial, 0);
            if (options.pomTestMaterial) {
                const int index = findMaterial(*options.pomTestMaterial);
                m_pomTestEnabled = index >= 0;
                if (index >= 0)
                    m_pomTestMaterial = index;
                else if (*options.pomTestMaterial != "off")
                    LOG_ERROR("pom", "--pom-test-material: the scene has no material named '{}'", *options.pomTestMaterial);
            }
            m_uiMaterial = m_pomTestMaterial;
            applyMaterialOverrides();
            m_sceneLoadSeconds = secondsSince(start);
        }
        {
            CPU_PROFILE_SCOPE("Upload Scene To GPU");
            const Clock::time_point start = Clock::now();
            m_renderer->setScene(*m_scene);
            m_sceneUploadSeconds = secondsSince(start);
        }
        if (!options.environmentDisabled) {
            const std::filesystem::path environment = findEnvironment();
            if (environment.empty()) {
                LOG_WARN("app", "No .hdr environment found next to the scene; using hemisphere ambient light");
            } else {
                const Clock::time_point start = Clock::now();
                if (!m_renderer->loadEnvironment(environment))
                    LOG_WARN("app", "Environment '{}' could not be loaded; using hemisphere ambient light",
                             environment.string());
                m_environmentSeconds = secondsSince(start);
            }
        }
        {
            CPU_PROFILE_SCOPE("Collision World");
            prepareSceneSystems();
        }
    }
    // Publish the loading phase as one profiler "frame" so the per-thread breakdown
    // (main thread + texture decoding workers) lands in the log.
    prof::CpuProfiler::get().endFrame();
    prof::CpuProfiler::get().dumpToLog("startup");

    releaseCpuSceneData();
    discoverScenes();

    m_pendingTextureSize = m_maxTextureSize;
    m_pendingCompression = m_compressTextures;

    m_devUi.init(m_context, m_window.handle(), m_renderer->swapchain().format,
                 static_cast<uint32_t>(m_renderer->swapchain().images.size()), m_window.contentScale(),
                 options.executableDirectory / "imgui_layout.ini");
    m_devUi.setVisible(options.showUi || m_uiVisibleSetting);

    resetDefaultView();
    if (options.cameraIndex >= 0) selectSceneCamera(options.cameraIndex);
    if (options.cameraLookAt) {
        const std::array<float, 6>& v = *options.cameraLookAt;
        m_camera.lookAt(glm::vec3(v[0], v[1], v[2]), glm::vec3(v[3], v[4], v[5]));
    }
    if (!options.lookAtMaterial.empty()) lookAtMaterial(options.lookAtMaterial, options.lookAtMaterialIndex);
    m_camera.yaw += options.cameraYawOffset;
    if (options.exploreAtStart) setExploration(true);

    // Measured on an 8 GB card: once the process holds most of the budget, Windows starts moving
    // allocations to system memory and every pass slows down (4096 px RGBA8 textures: 3 ms ->
    // 140 ms per frame), while the reported usage still sits below the budget. Warn early.
    if (const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
        memory.budgetAvailable && memory.usedBytes > memory.budgetBytes * 8 / 10) {
        LOG_WARN("app", "GPU memory use is {:.0f} MiB of a {:.0f} MiB budget: allocations may be moved to system memory "
                 "and rendering can slow down drastically. Enable texture compression or lower --max-texture-size.",
                 memory.usedBytes / 1048576.0, memory.budgetBytes / 1048576.0);
    }

    m_startupSeconds = secondsSince(startupBegin);
    LOG_INFO("app", "Start-up {:.2f} s: scene load {:.2f} s, GPU upload {:.2f} s, environment {:.2f} s",
             m_startupSeconds, m_sceneLoadSeconds, m_sceneUploadSeconds, m_environmentSeconds);

    prof::CpuProfiler::get().resetFrameHistory();
    LOG_INFO("app", "Controls: hold right mouse (or Tab) for mouse look, WASD move, Q/E down/up, Shift fast, "
             "wheel speed, 1-9 scene cameras, Esc quit; X exploration mode (WASD walk, Shift sprint, Ctrl crouch, "
             "Space jump, Esc releases the mouse, left click captures it)");
    LOG_INFO("app", "Debug keys: F1 overlay, F2 scene debug draw, F3 material view, F4 wireframe, F5 dump profile, "
             "F6 shadows, F7 FXAA, F8 shadow map preview, F9 shading model, F10 developer UI, +/- exposure, "
             "F freeze culling frustum, G drop marker, C culling, K vertex colours, P profiling, V vsync, F12 screenshot");
    LOG_INFO("app", "Ray tracing keys: T rasterizer / path tracer, R restart accumulation, H shadow technique, "
             "J parallax occlusion mapping");
}

// One status line every 2 s, committed to the disk: if the system hangs or loses power, the log
// still shows what the engine was doing within the last 2 s (scene, renderer, weather, frame and
// GPU times, memory). One disk flush per 2 s; nothing per frame.
void Application::writeTrail(int renderedFrames, double frameSeconds) {
    m_worstFrameSeconds = std::max(m_worstFrameSeconds, frameSeconds);
    const double now = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    if (now - m_trailSeconds < 2.0) return;
    m_trailSeconds = now;
    const VkExtent2D extent = m_renderer->extent();
    const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
    const bool weatherOn = m_settings.weather.enabled;
    const weather::WeatherFrame& f = m_weather.frame();
    const prof::CpuProfiler& cpu = prof::CpuProfiler::get();
    // The four most expensive GPU passes (moving averages) and the camera: after a GPU hang the
    // last trail line says which passes dominated and where the view was, so the situation can be
    // reproduced under controlled conditions (added after the Bistro device loss of 2026-11-15).
    std::vector<const prof::GpuScopeResult*> passes;
    for (const prof::GpuScopeResult& r : m_renderer->gpuProfiler().results())
        if (r.depth >= 1) passes.push_back(&r);
    std::sort(passes.begin(), passes.end(), [](const prof::GpuScopeResult* a, const prof::GpuScopeResult* b) { return a->avgMs > b->avgMs; });
    std::string passText;
    for (size_t i = 0; i < std::min<size_t>(passes.size(), 4); ++i)
        passText += std::format("{}{} {:.1f}", i ? ", " : "", passes[i]->name, passes[i]->avgMs);
    logTrail(std::format(
        "camera ({:.2f}, {:.2f}, {:.2f}) yaw {:.0f} pitch {:.0f} | GPU passes (ms): {}", m_camera.position.x, m_camera.position.y,
        m_camera.position.z, glm::degrees(m_camera.yaw), glm::degrees(m_camera.pitch), passText.empty() ? "-" : passText));
    logTrail(std::format(
        "frame {} | scene '{}' | {} {}x{} vsync {} | spp {} bounces {} denoiser {} | weather {} rain {:.1f} mm/h snow {:.2f} "
        "coverage {:.2f} | frame avg {:.1f} ms, GPU {:.1f} ms, slowest submit-to-present {:.0f} ms | VRAM {:.0f} / {:.0f} MiB | "
        "validation {} | log errors {} | {}",
        renderedFrames, m_scenePath.filename().string(),
        m_settings.renderMode == gfx::RenderMode::PathTraced ? "path-traced" : m_settings.renderMode == gfx::RenderMode::Hybrid ? "hybrid" : "raster", extent.width, extent.height,
        m_renderer->vsync() ? "on" : "off", m_settings.pathTracer.samplesPerFrame, m_settings.pathTracer.maxBounces,
        m_settings.renderMode != gfx::RenderMode::PathTraced ? "inactive" :
            !gfx::PathTracer::usesReconstruction(m_settings.pathTracer, m_settings.debugView) ? "reference accumulation" :
            gfx::denoiserBackendName(m_renderer->pathTracer().rayReconstructionActive() ? gfx::DenoiserBackend::DlssRayReconstruction :
                                                                                       gfx::DenoiserBackend::Custom),
        weatherOn ? "on" : "off", weatherOn ? f.rainIntensity : 0.0f,
        weatherOn ? f.snowIntensity : 0.0f, weatherOn ? f.params.cloudCoverage : 0.0f, cpu.averageFrameMs(),
        m_renderer->gpuProfiler().averageFrameMs(), m_worstFrameSeconds * 1000.0, memory.usedBytes / 1048576.0,
        memory.budgetBytes / 1048576.0,
        m_context.validationEnabled ? std::format("on, errors {}", m_context.validationErrors.load()) : "off (not checked)", logErrorCount(),
        m_windowState.describe(logSeconds())));
    m_worstFrameSeconds = 0.0;
}

void Application::processWindowEvents() {
    for (const WindowEvent& event : m_window.consumeEvents()) {
        const std::string line = m_windowState.apply(event, logSeconds());
        if (!line.empty()) LOG_INFO("window", "{}", line);
    }
}

// GPU overload guard. Windows resets the graphics driver when one GPU job does not finish within
// about 2 s (timeout detection and recovery); both system crashes of 2026-11-14 left such a
// timeout dump. A frame that takes over a second is far outside interactive use and close to
// that limit, so it is reported, and if it persists the load is reduced - loudly, never silently:
// first the path tracer is replaced by the rasterizer, then the weather is switched off.
// Measurement runs (benchmarks, reference renders, tests) are only warned about.
void Application::guardGpuOverload(double frameSeconds) {
    constexpr double kLimitSeconds = 1.0;
    if (frameSeconds < kLimitSeconds) {
        m_slowFrames = 0;
        return;
    }
    ++m_slowFrames;
    if (m_slowFrames == 1)
        LOG_WARN("gpu", "A frame took {:.2f} s to submit and present (GPU overloaded, or memory being paged). Windows resets "
                 "the graphics driver when one GPU job runs for about 2 s.", frameSeconds);
    logCommit();
    const bool measuring = m_options.benchmark || m_options.selfTest || !m_options.measure.empty() || !m_options.qualityPath.empty() ||
                           m_options.exitAfterFrames > 0;
    if (measuring || m_slowFrames < 3) return;
    m_slowFrames = 0;
    if (m_settings.renderMode == gfx::RenderMode::PathTraced) {
        m_settings.renderMode = gfx::RenderMode::Raster;
        m_overloadStage = 1;
        m_sceneStatus = "GPU OVERLOAD GUARD: three frames in a row took over 1 s - switched from the path tracer to the rasterizer "
                        "(press T to switch back; lower the resolution, samples or bounces first)";
        LOG_ERROR("gpu", "{}", m_sceneStatus);
    } else if (m_settings.fire.enabled && !m_fireEmitters.empty()) {
        m_settings.fire.enabled = false;
        m_sceneStatus = "GPU OVERLOAD GUARD: frames still took over 1 s in the rasterizer - fire switched off (F10 > Fire)";
        LOG_ERROR("gpu", "{}", m_sceneStatus);
    } else if (m_settings.weather.enabled) {
        m_settings.weather.enabled = false;
        m_overloadStage = 2;
        m_sceneStatus = "GPU OVERLOAD GUARD: frames still took over 1 s in the rasterizer - weather switched off (F10 > Weather)";
        LOG_ERROR("gpu", "{}", m_sceneStatus);
    } else {
        LOG_ERROR("gpu", "GPU OVERLOAD GUARD: frames take over 1 s even in the rasterizer without weather; nothing left to reduce.");
    }
    logCommit();
}

Application::~Application() {
    if (settingsFileEnabled()) saveSettings();
    // Audio first: the device thread must stop before anything it reads is released.
    m_sceneAudio.shutdown();
    m_audioEngine.shutdown();
    m_devUi.removeTexture(m_brdfLutTexture);
    m_devUi.shutdown();
    // The renderer owns GPU objects and must go before the context (members are destroyed in
    // reverse declaration order, which already guarantees this; spelled out for clarity).
    m_renderer.reset();
    dbg::debugDraw().setFont(nullptr);
}

// ---------------------------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------------------------

// The dust the light shafts hang in (volumetric_lighting.h): the game's rooms, or the whole scene.
void Application::updateDustVolumes() {
    gfx::VolumetricSettings& v = m_settings.volumetrics;
    v.volumeCount = 0;
    if (!v.sceneDust || v.sceneDustDensity <= 0.0f || !m_collision.valid()) return;
    const core::AABB bounds = m_collision.bounds();
    const glm::vec3 size = bounds.extent() / std::max(m_worldScale, 1e-4f);
    if (std::max(size.x, size.z) > 150.0f) return; // a landscape: the weather's air and the haze cover that
    gfx::DustVolume& d = v.volumes[v.volumeCount++];
    d = {};
    d.min = bounds.min;
    d.max = bounds.max;
    d.density = v.sceneDustDensity;
    d.enclosedOnly = v.sceneDustEnclosedOnly;
}

void Application::registerSettings() {
    SettingsFile& f = m_settingsFile;
    gfx::RenderSettings& s = m_settings;
    f.addEnum("render.debug_view", &s.debugView, static_cast<uint32_t>(gfx::DebugView::Count));
    f.addEnum("render.shading_model", &s.shadingModel, static_cast<uint32_t>(gfx::ShadingModel::Count));
    f.add("render.wireframe", &s.wireframe);
    f.add("render.frustum_culling", &s.frustumCulling);
    f.add("render.vertex_colors", &s.useVertexColors);
    f.add("render.fxaa", &s.fxaa);
    f.add("render.exposure_ev", &s.exposureEv, -10.0f, 10.0f);
    f.addEnum("render.tonemapper", &s.tonemapper, static_cast<uint32_t>(gfx::Tonemapper::Count));
    f.add("render.clear_color", &s.clearColor);
    f.add("volumetrics.enabled", &s.volumetrics.enabled);
    f.addEnum("volumetrics.quality", &s.volumetrics.quality, static_cast<uint32_t>(gfx::VolumetricQuality::Count));
    f.add("volumetrics.resolution_divisor", &s.volumetrics.resolutionDivisor, 1u, 4u);
    f.add("volumetrics.dust_samples", &s.volumetrics.dustSamples, 0u, 128u);
    f.add("volumetrics.air_samples", &s.volumetrics.airSamples, 0u, 64u);
    f.add("volumetrics.lamp_samples", &s.volumetrics.lampSamples, 0u, 8u);
    f.add("volumetrics.sky_samples", &s.volumetrics.skySamples, 0u, 8u);
    f.add("volumetrics.filter_passes", &s.volumetrics.filterPasses, 0u, 4u);
    f.add("volumetrics.density", &s.volumetrics.density, 0.0f, 20.0f);
    f.add("volumetrics.albedo", &s.volumetrics.albedo, 0.0f, 1.0f);
    f.add("volumetrics.anisotropy", &s.volumetrics.anisotropy, -0.95f, 0.95f);
    f.add("volumetrics.sun_intensity", &s.volumetrics.sunIntensity, 0.0f, 20.0f);
    f.add("volumetrics.lamp_intensity", &s.volumetrics.lampIntensity, 0.0f, 20.0f);
    f.add("volumetrics.sky_intensity", &s.volumetrics.skyIntensity, 0.0f, 20.0f);
    f.add("volumetrics.density_variation", &s.volumetrics.densityVariation, 0.0f, 1.0f);
    f.add("volumetrics.haze", &s.volumetrics.haze, 0.0f, 1.0f);
    f.add("volumetrics.weather_air", &s.volumetrics.weatherAir);
    f.add("volumetrics.range", &s.volumetrics.range, 1.0f, 1000.0f);
    f.add("volumetrics.temporal", &s.volumetrics.temporal);
    f.add("volumetrics.history_frames", &s.volumetrics.historyFrames, 1u, 128u);
    f.add("volumetrics.scene_dust", &s.volumetrics.sceneDust);
    f.add("volumetrics.scene_dust_density", &s.volumetrics.sceneDustDensity, 0.0f, 1.0f);
    f.add("volumetrics.scene_dust_enclosed_only", &s.volumetrics.sceneDustEnclosedOnly);
    f.add("optics.enabled", &s.optics.enabled);
    f.add("optics.bloom", &s.optics.bloom);
    f.add("optics.bloom_strength", &s.optics.bloomStrength, 0.0f, 1.0f);
    f.add("optics.bloom_scatter", &s.optics.bloomScatter, 0.0f, 1.0f);
    f.add("optics.lens_flare", &s.optics.lensFlare);
    f.add("optics.ghost_intensity", &s.optics.ghostIntensity, 0.0f, 20.0f);
    f.add("optics.starburst", &s.optics.starburst, 0.0f, 20.0f);
    f.add("optics.lens_coating", &s.optics.lensCoating, 0u, 2u);
    f.add("optics.f_number", &s.optics.fNumber, 2.0f, 32.0f);
    f.add("optics.aperture_blades", &s.optics.apertureBlades, 3u, 16u);
    f.add("optics.aperture_rotation", &s.optics.apertureRotation, -4.0f, 4.0f);
    f.add("optics.blade_curvature", &s.optics.bladeCurvature, 0.0f, 1.0f);
    f.add("optics.vignette", &s.optics.vignette, 0.0f, 1.0f);
    f.add("optics.chromatic_aberration", &s.optics.chromaticAberration, 0.0f, 10.0f);
    f.add("optics.film_grain", &s.optics.filmGrain, 0.0f, 4.0f);
    f.add("optics.white_balance", &s.optics.whiteBalance, 1800.0f, 15000.0f);
    f.add("sun.use_scene_direction", &s.useSceneSunDirection);
    f.add("sun.direction", &s.sunDirection);
    f.add("sun.color", &s.sunColor);
    f.add("sun.intensity", &s.sunIntensity, 0.0f, 100.0f);
    f.add("sun.from_environment", &s.sunFromEnvironment);
    f.add("environment.lighting", &s.environmentLighting);
    f.add("environment.intensity", &s.environmentIntensity, 0.0f, 20.0f);
    f.add("environment.show_sky", &s.showSky);
    f.add("ambient.sky", &s.ambientSky);
    f.add("ambient.ground", &s.ambientGround);
    // New keys (2026-11-23): the old 'lights.default_intensity' (renderer units, 6) is not read any more.
    f.add("lights.lamp_lumens", &s.lampLumens, 0.0f, 1e6f);
    f.add("lights.cutoff_lux", &s.lightCutoffLux, 1e-6f, 10.0f);
    f.add("shadows.enabled", &s.shadows.enabled);
    f.add("shadows.cascades", &s.shadows.cascadeCount, 1u, gfx::kMaxShadowCascades);
    f.add("shadows.resolution", &s.shadows.resolution, 256u, 8192u);
    f.add("shadows.max_distance", &s.shadows.maxDistance, 1.0f, 500.0f);
    f.add("shadows.split_lambda", &s.shadows.splitLambda, 0.0f, 1.0f);
    f.add("shadows.stabilize", &s.shadows.stabilize);
    f.add("shadows.bias_constant", &s.shadows.depthBiasConstant, 0.0f, 20.0f);
    f.add("shadows.bias_slope", &s.shadows.depthBiasSlope, 0.0f, 20.0f);
    f.add("shadows.normal_offset", &s.shadows.normalOffset, 0.0f, 10.0f);
    f.add("shadows.pcf_radius", &s.shadows.pcfRadius, 0u, 3u);
    f.add("shadows.cull_casters", &s.shadows.cullCasters);
    f.add("shadows.preview", &s.shadowMapPreview);
    f.add("textures.max_size", &m_maxTextureSize, 0u, 16384u);
    f.add("textures.compression", &m_compressTextures);
    f.add("display.vsync", &m_vsync);
    // Phase 7: weather.
    f.add("weather.enabled", &s.weather.enabled);
    f.add("weather.view_steps", &s.weather.viewSteps, 16u, 256u);
    f.add("weather.light_steps", &s.weather.lightSteps, 2u, 8u);
    f.add("weather.cube_steps", &s.weather.cubeSteps, 8u, 128u);
    f.add("weather.precipitation", &s.weather.precipitation);
    f.add("weather.surfaces", &s.weather.surfaces);
    f.add("weather.quarter_rate", &s.weather.quarterRate);
    f.add("weather.streak_visibility", &s.weather.streakVisibility, 0.0f, 20.0f);
    f.add("weather.stars", &s.weather.stars);
    f.add("weather.milky_way", &s.weather.milkyWay);
    f.add("weather.moon", &s.weather.moon);
    f.add("weather.night_vision", &s.weather.nightVision);
    f.add("weather.audio_volume", &m_weatherAudioVolume, 0.0f, 2.0f);
    // Volumetric fire (its emitters are saved per scene: application_fire.cpp). The preset comes
    // first; the individual values below it override it.
    f.add("fire.enabled", &s.fire.enabled);
    f.addEnum("fire.quality", &s.fire.quality, static_cast<uint32_t>(fire::FireQuality::Count));
    f.add("fire.render_divisor", &s.fire.renderDivisor, 1u, 2u);
    f.add("fire.max_steps", &s.fire.maxSteps, 16u, 1024u);
    f.add("fire.step_voxels", &s.fire.stepVoxels, 0.1f, 4.0f);
    f.add("fire.light_grid", &s.fire.lightGrid, 16u, 128u);
    f.add("fire.light_steps", &s.fire.lightSteps, 4u, 64u);
    f.add("fire.sim_resolution", &s.fire.simResolution, 32u, 384u);
    f.add("fire.pressure_iterations", &s.fire.pressureIterations, 8u, 160u);
    f.add("fire.sim_substeps", &s.fire.simSubsteps, 1u, 4u);
    f.add("fire.shadow_ray_steps", &s.fire.shadowRaySteps, 4u, 64u);
    f.add("fire.light_scene", &s.fire.lightScene);
    f.add("fire.smoke_shadows", &s.fire.castSmokeShadows);
    f.add("fire.temporal", &s.fire.temporal);
    f.add("fire.denoise", &s.fire.denoise);
    f.add("fire.distortion", &s.fire.distortion);
    f.add("fire.history_blend", &s.fire.historyBlend, 0.0f, 0.98f);
    f.add("fire.stream_budget_mib", &s.fire.streamBudgetMiB, 64u, 4000u);
    f.add("fire.stream_ahead", &s.fire.streamAhead, 1u, 64u);
    f.add("ui.overlay_mode", &m_overlayMode, 0, 2);
    f.add("ui.developer_ui_visible", &m_uiVisibleSetting);
    f.add("debug.scene_draw", &m_sceneDebugDraw);
    f.add("debug.cascade_bounds", &m_showCascadeBounds);
    f.add("debug.light_ranges", &m_showLightRanges);
    f.add("camera.speed", &m_camera.moveSpeed, 0.1f, 200.0f);

    // Phase 3: ray tracing, path tracing, parallax occlusion mapping.
    f.addEnum("render.mode", &s.renderMode, static_cast<uint32_t>(gfx::RenderMode::Count));
    f.add("sun.angular_radius", &s.sunAngularRadius, 0.0f, 10.0f);
    f.addEnum("shadows.technique", &s.shadows.technique, static_cast<uint32_t>(gfx::ShadowTechnique::Count));
    f.add("shadows.rt_normal_bias", &s.shadows.rtNormalBias, 0.0f, 0.1f);
    f.add("shadows.rt_soft", &s.shadows.rtSoft);
    f.add("shadows.rt_soft_rays", &s.shadows.rtSoftRays, 1u, 16u);
    f.add("shadows.compare_split", &s.shadows.compareSplit, 0.0f, 1.0f);
    f.add("pathtracer.samples_per_frame", &s.pathTracer.samplesPerFrame, 1u, 64u);
    f.add("pathtracer.max_bounces", &s.pathTracer.maxBounces, 0u, 64u);
    f.add("pathtracer.max_samples", &s.pathTracer.maxSamples, 0u, 1000000u);
    f.add("pathtracer.sun_nee", &s.pathTracer.sunNee);
    f.add("pathtracer.sun_mis", &s.pathTracer.sunMis);
    f.add("pathtracer.russian_roulette", &s.pathTracer.russianRoulette);
    f.add("pathtracer.radiance_clamp", &s.pathTracer.radianceClamp, 0.0f, 1000.0f);
    f.add("pathtracer.deterministic", &s.pathTracer.deterministic);
    f.add("pathtracer.seed", &s.pathTracer.seed, 0u, 0x7FFFFFFFu);
    // Phase 4: light sampling and spatiotemporal reconstruction.
    f.addEnum("pathtracer.light_sampling", &s.pathTracer.lightSampling, static_cast<uint32_t>(gfx::LightSampling::Count));
    f.add("pathtracer.environment_nee", &s.pathTracer.environmentNee);
    f.add("pathtracer.environment_nee_max_bounce", &s.pathTracer.environmentNeeMaxBounce, 0u, 64u);
    f.add("pathtracer.emissive_nee", &s.pathTracer.emissiveNee);
    f.add("pathtracer.ris_candidates", &s.pathTracer.risCandidates, 0u, 32u);
    f.add("pathtracer.roulette_start_bounce", &s.pathTracer.rouletteStartBounce, 0u, 64u);
    gfx::DenoiserSettings& d = s.pathTracer.denoiser;
    f.addEnum("denoiser.backend", &d.backend, static_cast<uint32_t>(gfx::DenoiserBackend::Count));
    f.add("denoiser.rr_preset", &d.rrPreset, 0u, 6u);
    f.add("denoiser.rr_render_scale", &d.rrRenderScale, 0.333f, 1.0f);
    f.add("denoiser.specular_signal", &d.specularSignal);
    f.add("denoiser.halton_jitter", &d.haltonJitter);
    f.add("denoiser.spatial", &d.spatial);
    f.add("denoiser.temporal", &d.temporal);
    f.addEnum("denoiser.quality", &d.quality, static_cast<uint32_t>(gfx::DenoiserQuality::Count));
    f.add("denoiser.iterations", &d.iterations, 0u, 8u);
    f.add("denoiser.wide_kernel", &d.wideKernel);
    f.add("denoiser.phi_color", &d.phiColor, 0.0f, 100.0f);
    f.add("denoiser.phi_normal", &d.phiNormal, 0.0f, 512.0f);
    f.add("denoiser.phi_depth", &d.phiDepth, 0.001f, 100.0f);
    f.add("denoiser.history_cap", &d.historyCap, 1u, 4096u);
    f.add("denoiser.moving_history_cap", &d.movingHistoryCap, 1u, 4096u);
    f.add("denoiser.depth_tolerance", &d.depthTolerance, 0.0f, 1.0f);
    f.add("denoiser.normal_tolerance", &d.normalTolerance, -1.0f, 1.0f);
    f.add("denoiser.taa", &d.taa);
    f.add("denoiser.taa_blend", &d.taaBlend, 0.01f, 1.0f);
    f.add("denoiser.jitter", &d.jitter);
    f.add("denoiser.compare", &d.compare);
    f.add("denoiser.compare_split", &d.compareSplit, 0.0f, 1.0f);
    f.add("pom.enabled", &s.parallax.enabled);
    f.addEnum("pom.preset", &s.parallax.preset, static_cast<uint32_t>(gfx::ParallaxPreset::Count));
    f.add("pom.height_scale", &s.parallax.heightScale, 0.0f, 0.5f);
    f.add("pom.min_layers", &s.parallax.minLayers, 1u, 256u);
    f.add("pom.max_layers", &s.parallax.maxLayers, 1u, 256u);
    f.add("pom.self_shadow", &s.parallax.selfShadow);
    f.add("pom.self_shadow_strength", &s.parallax.selfShadowStrength, 0.0f, 4.0f);
    f.add("pom.fade_start", &s.parallax.fadeStart, 0.0f, 500.0f);
    f.add("pom.fade_end", &s.parallax.fadeEnd, 0.0f, 500.0f);
    f.add("pom.test_material_enabled", &m_pomTestEnabled);
    f.add("pom.test_material", &m_pomTestMaterial, 0, 4095);

    // First-person exploration and audio.
    explore::ControllerSettings& c = m_controller;
    f.add("explore.walk_speed", &c.walkSpeed, 0.3f, 6.0f);
    f.add("explore.sprint_multiplier", &c.sprintMultiplier, 1.0f, 5.0f);
    f.add("explore.eye_height", &c.eyeHeight, 1.0f, 2.2f);
    f.add("explore.jump_speed", &c.jumpSpeed, 0.0f, 8.0f);
    f.add("explore.gravity", &c.gravity, 1.0f, 30.0f);
    f.add("explore.head_bob", &c.headBob);
    f.add("explore.head_bob_amount", &c.headBobAmount, 0.0f, 3.0f);
    f.add("camera.look_sensitivity", &m_camera.lookSensitivity, 0.0002f, 0.02f);
    audio::EnvironmentAudioSettings& a = m_audioSettings;
    f.add("audio.master", &a.master, 0.0f, 1.0f);
    f.add("audio.ambience", &a.ambience, 0.0f, 1.0f);
    f.add("audio.birds", &a.birds, 0.0f, 1.0f);
    f.add("audio.footsteps", &a.footsteps, 0.0f, 1.0f);
    f.add("audio.wind_ambience", &a.windAmbience, 0.0f, 1.0f);
    f.add("audio.buffeting", &a.buffeting, 0.0f, 1.0f);
    f.add("audio.buffeting_intensity", &a.buffetingIntensity, 0.0f, 1.0f);
    f.add("audio.buffeting_enabled", &a.buffetingEnabled);
    f.add("audio.spatial", &a.spatial);
    f.add("audio.debug_emitters", &a.debugEmitters);
    f.add("audio.max_bird_calls", &a.maxBirdCalls, 0, 16);
    f.add("audio.bird_interval_min", &a.birdIntervalMin, 0.5f, 120.0f);
    f.add("audio.bird_interval_max", &a.birdIntervalMax, 0.5f, 300.0f);
    f.addEnum("audio.fallback_surface", &a.fallbackSurface, static_cast<uint32_t>(audio::Surface::Count));
    f.add("wind.direction", &a.wind.direction);
    f.add("wind.speed", &a.wind.speed, 0.0f, 40.0f);
    f.add("wind.gustiness", &a.wind.gustiness, 0.0f, 1.0f);
    f.add("wind.gust_frequency", &a.wind.gustFrequency, 0.01f, 2.0f);
}

bool Application::settingsFileEnabled() const {
    return m_options.useSettingsFile && m_options.exitAfterFrames <= 0 && !m_options.selfTest && !m_options.alphaTest &&
           !m_options.benchmark && m_options.qualityPath.empty() &&
           m_options.measure.empty();
}

void Application::loadSettings() {
    if (!std::filesystem::exists(m_settingsPath)) {
        LOG_INFO("settings", "No settings file at '{}' yet; using defaults", m_settingsPath.string());
        return;
    }
    m_settingsFile.load(m_settingsPath);
}

void Application::saveSettings() {
    // Pull the live values the file mirrors indirectly.
    m_overlayMode = static_cast<int>(m_overlay.mode);
    if (m_renderer) m_vsync = m_renderer->vsync();
    m_uiVisibleSetting = m_devUi.visible();
    m_settingsFile.save(m_settingsPath);
}

void Application::resetSettings() {
    m_settings = gfx::RenderSettings{};
    m_overlay.mode = dbg::PerformanceOverlay::Mode::Compact;
    m_sceneDebugDraw = false;
    m_showCascadeBounds = false;
    m_showLightRanges = false;
    m_camera.moveSpeed = camera::FreeCamera{}.moveSpeed;
    m_camera.lookSensitivity = camera::FreeCamera{}.lookSensitivity;
    m_controller = explore::ControllerSettings{};
    m_audioSettings = audio::EnvironmentAudioSettings{};
    m_renderer->setVsync(true);
    LOG_INFO("settings", "Settings reset to defaults (texture settings are applied with 'Reload textures')");
}

// ---------------------------------------------------------------------------------------------
// Scene helpers
// ---------------------------------------------------------------------------------------------

std::filesystem::path Application::findEnvironment() const {
    if (!m_options.environmentPath.empty()) return m_options.environmentPath;
    // Intel Sponza ships its environment in the textures folder.
    const std::filesystem::path sceneDir = m_scenePath.parent_path();
    for (const std::filesystem::path& dir : {sceneDir, sceneDir / "textures"}) {
        std::error_code ec;
        std::vector<std::filesystem::path> found;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
            if (entry.is_regular_file() && entry.path().extension() == ".hdr") found.push_back(entry.path());
        if (!found.empty()) {
            std::sort(found.begin(), found.end());
            return found.front();
        }
    }
    return {};
}

scene::TextureLoadOptions Application::textureOptions() const {
    scene::TextureLoadOptions options;
    options.maxTextureSize = m_maxTextureSize;
    options.useCache = m_options.useTextureCache;
    options.cacheDirectory = m_options.cacheDirectory;
    options.compress = m_compressTextures;
    options.bc7Supported = m_context.bc7Supported;
    options.bc5Supported = m_context.bc5Supported;
    return options;
}

void Application::reloadTextures() {
    LOG_INFO("app", "Reloading textures: size cap {}, compression {}",
             m_maxTextureSize ? std::to_string(m_maxTextureSize) : std::string("none"),
             m_compressTextures ? "on" : "off");
    const Clock::time_point start = Clock::now();
    // Override textures (height maps, the test material) carry their pixels in memory and were
    // released after the last upload: rebuild them first.
    applyMaterialOverrides();
    const scene::TextureLoadStats stats = scene::loadSceneTextures(*m_scene, textureOptions());
    core::setCurrentThreadName("main");
    m_renderer->reloadSceneTextures(*m_scene);
    for (scene::Image& image : m_scene->images) {
        image.data.clear();
        image.data.shrink_to_fit();
    }
    m_memoryStatsCountdown = 0;
    m_textureStatus = std::format("{} textures in {:.2f} s ({} from cache): {} BC7, {} BC5, {} RGBA8", stats.loaded,
                                  secondsSince(start), stats.fromCache, stats.bc7, stats.bc5, stats.uncompressed);
}

int Application::findMaterial(const std::string& name) const {
    for (size_t i = 0; i < m_materialBase.materials.size(); ++i)
        if (m_materialBase.materials[i].name == name) return static_cast<int>(i);
    return -1;
}

void Application::applyMaterialOverrides() {
    scene::MaterialOverrideOptions options;
    options.heightMaps = m_heightMaps;
    options.testMaterial = m_pomTestEnabled ? m_pomTestMaterial : -1;
    options.referenceHeight = m_settings.parallax.heightScale;
    options.maxTextureSize = m_maxTextureSize;
    const scene::MaterialOverrideResult result = scene::applyMaterialOverrides(*m_scene, m_materialBase, options);

    m_pomStatus = std::format("{} external height map{} assigned", result.heightMapsAssigned,
                              result.heightMapsAssigned == 1 ? "" : "s");
    if (result.testMaterialApplied)
        m_pomStatus += std::format("; test material on '{}'", m_materialBase.materials[m_pomTestMaterial].name);
    for (const std::string& error : result.errors) m_pomStatus += "\nrefused: " + error;
}

// ---------------------------------------------------------------------------------------------
// A/B GPU timing experiments
// ---------------------------------------------------------------------------------------------

void Application::startExperiment(Experiment kind, int settleFrames, int measureFrames) {
    if (m_experiment.kind != Experiment::None || kind == Experiment::None) return;
    m_experiment = {};
    m_experiment.kind = kind;
    m_experiment.settleFrames = settleFrames;
    m_experiment.measureFrames = measureFrames;
    m_experiment.saved = m_settings;
    if (kind == Experiment::Shadows) {
        m_experiment.phaseCount = m_renderer->rayTracingAvailable() ? 3 : 2;
        m_shadowTiming = {};
        m_shadowTiming[0].label = "shadows off";
        m_shadowTiming[1].label = "cascaded shadow maps";
        m_shadowTiming[2].label = "ray traced";
        m_shadowTimingValid = false;
    } else {
        m_experiment.phaseCount = 2;
        m_pomTiming = {};
        m_pomTiming[0].label = "parallax mapping off";
        m_pomTiming[1].label = "parallax mapping on";
        m_pomTimingValid = false;
    }
    m_experiment.frame = -1; // the first update applies phase 0
    LOG_INFO("measure", "Starting {} timing experiment: {} variants, {} + {} frames each",
             kind == Experiment::Shadows ? "shadow" : "parallax mapping", m_experiment.phaseCount, settleFrames,
             measureFrames);
}

// Called once per frame before rendering.
void Application::updateExperiment() {
    ExperimentState& e = m_experiment;
    if (e.kind == Experiment::None) return;
    const prof::GpuProfiler& gpu = m_renderer->gpuProfiler();
    ExperimentResult* results = e.kind == Experiment::Shadows ? m_shadowTiming.data() : m_pomTiming.data();

    // Collect: the profiler's results are a couple of frames old, which the settle frames cover.
    if (e.frame >= e.settleFrames && !gpu.results().empty()) {
        ExperimentResult& r = results[e.phase];
        r.frameMs += gpu.frameMs();
        for (const prof::GpuScopeResult& scope : gpu.results()) {
            if (std::string_view(scope.name) == "Scene Pass") r.sceneMs += scope.ms;
            if (std::string_view(scope.name) == "Shadows") r.shadowMs += scope.ms;
        }
        ++r.samples;
    }

    ++e.frame;
    const bool phaseDone = e.frame >= e.settleFrames + e.measureFrames;
    if (phaseDone) {
        ExperimentResult& r = results[e.phase];
        if (r.samples > 0) {
            r.frameMs /= r.samples;
            r.sceneMs /= r.samples;
            r.shadowMs /= r.samples;
        }
        ++e.phase;
        e.frame = 0;
    }
    if (e.phase >= e.phaseCount) {
        // Done: restore what was there before (the frustum pointer is refreshed every frame).
        m_settings = e.saved;
        const Experiment kind = e.kind;
        e.kind = Experiment::None;
        (kind == Experiment::Shadows ? m_shadowTimingValid : m_pomTimingValid) = true;
        logExperiment(kind);
        return;
    }
    if (e.frame == 0) {
        // Same view, same everything, except the feature under test.
        m_settings = e.saved;
        m_settings.renderMode = gfx::RenderMode::Raster;
        m_settings.debugView = gfx::DebugView::Lit;
        if (e.kind == Experiment::Shadows) {
            m_settings.shadows.enabled = e.phase != 0;
            m_settings.shadows.technique = e.phase == 2 ? gfx::ShadowTechnique::RayTraced : gfx::ShadowTechnique::ShadowMaps;
        } else {
            m_settings.parallax.enabled = e.phase == 1;
        }
    }
}

void Application::logExperiment(Experiment kind) const {
    const VkExtent2D extent = m_renderer->extent();
    if (kind == Experiment::Shadows) {
        const auto& t = m_shadowTiming;
        for (int i = 0; i < (m_renderer->rayTracingAvailable() ? 3 : 2); ++i)
            LOG_INFO("measure", "MEASURE shadows [{}]: GPU frame {:.3f} ms, scene pass {:.3f} ms, shadow map pass {:.3f} ms "
                     "({} frames, {}x{})",
                     t[i].label, t[i].frameMs, t[i].sceneMs, t[i].shadowMs, t[i].samples, extent.width, extent.height);
        LOG_INFO("measure", "MEASURE shadows cost over no shadows: shadow maps {:+.3f} ms{}", t[1].frameMs - t[0].frameMs,
                 m_renderer->rayTracingAvailable() ? std::format(", ray traced {:+.3f} ms", t[2].frameMs - t[0].frameMs)
                                                   : std::string(" (ray tracing unavailable)"));
    } else if (kind == Experiment::Parallax) {
        const auto& t = m_pomTiming;
        for (int i = 0; i < 2; ++i)
            LOG_INFO("measure", "MEASURE parallax [{}]: GPU frame {:.3f} ms, scene pass {:.3f} ms ({} frames, {}x{})",
                     t[i].label, t[i].frameMs, t[i].sceneMs, t[i].samples, extent.width, extent.height);
        LOG_INFO("measure", "MEASURE parallax cost: {:+.3f} ms per frame ({} layers, self-shadowing {}, {} materials with "
                 "height maps)",
                 t[1].frameMs - t[0].frameMs,
                 std::format("{}-{}", m_settings.parallax.minLayers, m_settings.parallax.maxLayers),
                 m_settings.parallax.selfShadow ? "on" : "off", m_renderer->gpuScene().heightMappedMaterialCount);
    }
}

void Application::selectSceneCamera(int index) {
    if (!m_scene || index < 0 || index >= static_cast<int>(m_scene->cameras.size())) {
        LOG_WARN("app", "Scene camera {} does not exist ({} cameras available)", index,
                 m_scene ? m_scene->cameras.size() : 0);
        return;
    }
    const scene::Camera& camera = m_scene->cameras[index];
    m_camera.setFromWorldMatrix(camera.world, camera.yfov);
    LOG_INFO("app", "Camera {} '{}' at ({:.2f}, {:.2f}, {:.2f})", index, camera.name, m_camera.position.x,
             m_camera.position.y, m_camera.position.z);
}

void Application::setShadingModel(gfx::ShadingModel model) {
    if (model == gfx::ShadingModel::Pbr && !gfx::kPbrAvailable) {
        LOG_WARN("app", "PBR shading is not available yet: implement the TODO functions in shaders/pbr_brdf.glsl and "
                 "set PBR_BRDF_IMPLEMENTED to 1, then rebuild");
        m_settings.shadingModel = gfx::ShadingModel::Legacy;
        return;
    }
    m_settings.shadingModel = model;
    LOG_INFO("app", "Shading model: {}", shadingModelName(model));
}

bool Application::runBrdfValidation() {
    return gfx::validateBrdf(m_context, m_options.executableDirectory / "shaders").passed;
}

void Application::freezeCulling(bool frozen) {
    m_cullingFrozen = frozen;
    const VkExtent2D extent = m_renderer->extent();
    m_frozenViewProjection =
        m_camera.projection(static_cast<float>(extent.width) / static_cast<float>(std::max(extent.height, 1u))) *
        m_camera.view();
}

// ---------------------------------------------------------------------------------------------
// Input
// ---------------------------------------------------------------------------------------------

void Application::handleInput(float dt) {
    // While the developer UI uses the mouse or keyboard, neither drives the camera or hotkeys.
    const bool uiKeyboard = m_devUi.wantsKeyboard();
    const bool uiMouse = m_devUi.wantsMouse();

    if (m_window.keyPressed(GLFW_KEY_F10)) {
        m_devUi.setVisible(!m_devUi.visible());
        LOG_INFO("app", "Developer UI: {}", m_devUi.visible() ? "shown" : "hidden");
    }

    if (!uiKeyboard) {
        if (m_window.keyPressed(GLFW_KEY_ESCAPE)) {
            if (m_mouseLookToggle)
                m_mouseLookToggle = false;
            else
                m_window.requestClose();
        }
        if (m_window.keyPressed(GLFW_KEY_TAB)) m_mouseLookToggle = !m_mouseLookToggle;
        if (m_window.keyPressed(GLFW_KEY_X)) setExploration(!m_exploring);

        if (m_window.keyPressed(GLFW_KEY_F1)) m_overlay.cycleMode();
        if (m_window.keyPressed(GLFW_KEY_F2)) {
            m_sceneDebugDraw = !m_sceneDebugDraw;
            LOG_INFO("app", "Scene debug draw: {}", m_sceneDebugDraw ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_F3)) {
            const uint32_t count = static_cast<uint32_t>(gfx::DebugView::Count);
            const uint32_t step = m_window.keyDown(GLFW_KEY_LEFT_SHIFT) ? count - 1 : 1;
            const bool pathTraced = m_renderer->stats().pathTraced;
            // Skip the views the active renderer cannot produce.
            for (uint32_t n = 0; n < count; ++n) {
                m_settings.debugView = static_cast<gfx::DebugView>((static_cast<uint32_t>(m_settings.debugView) + step) % count);
                if (gfx::debugViewSupported(m_settings.debugView, pathTraced)) break;
            }
            LOG_INFO("app", "Debug view: {}", gfx::debugViewName(m_settings.debugView));
        }
        if (m_window.keyPressed(GLFW_KEY_F4)) {
            m_settings.wireframe = !m_settings.wireframe;
            LOG_INFO("app", "Wireframe: {}", m_settings.wireframe ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_F5)) {
            prof::CpuProfiler::get().dumpToLog("frame");
            m_renderer->gpuProfiler().dumpToLog("frame");
        }
        if (m_window.keyPressed(GLFW_KEY_F6)) {
            m_settings.shadows.enabled = !m_settings.shadows.enabled;
            LOG_INFO("app", "Shadows: {}", m_settings.shadows.enabled ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_F7)) {
            m_settings.fxaa = !m_settings.fxaa;
            LOG_INFO("app", "FXAA: {}", m_settings.fxaa ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_F8)) {
            m_settings.shadowMapPreview = !m_settings.shadowMapPreview;
            LOG_INFO("app", "Shadow map preview: {}{}", m_settings.shadowMapPreview ? "on" : "off",
                     m_settings.shadowMapPreview && !m_settings.shadows.enabled ? " (shadows are off: F6)" : "");
        }
        if (m_window.keyPressed(GLFW_KEY_F9)) {
            setShadingModel(m_settings.shadingModel == gfx::ShadingModel::Pbr ? gfx::ShadingModel::Legacy
                                                                              : gfx::ShadingModel::Pbr);
        }
        if (m_window.keyPressed(GLFW_KEY_EQUAL) || m_window.keyPressed(GLFW_KEY_KP_ADD)) {
            m_settings.exposureEv = std::min(m_settings.exposureEv + 0.5f, 10.0f);
            LOG_INFO("app", "Exposure: {:+.1f} EV", m_settings.exposureEv);
        }
        if (m_window.keyPressed(GLFW_KEY_MINUS) || m_window.keyPressed(GLFW_KEY_KP_SUBTRACT)) {
            m_settings.exposureEv = std::max(m_settings.exposureEv - 0.5f, -10.0f);
            LOG_INFO("app", "Exposure: {:+.1f} EV", m_settings.exposureEv);
        }
        if (m_window.keyPressed(GLFW_KEY_F)) {
            freezeCulling(!m_cullingFrozen);
            LOG_INFO("app", "Culling frustum {}", m_cullingFrozen ? "frozen at the current view" : "follows the camera");
        }
        if (m_window.keyPressed(GLFW_KEY_G)) {
            // Timed debug primitives: a marker that stays in the world for a few seconds.
            const glm::vec3 position = m_camera.position + m_camera.forward() * 2.0f;
            dbg::debugDraw().sphere(position, 0.25f, dbg::colors::Yellow, dbg::DepthMode::Tested, 6.0f);
            dbg::debugDraw().axes(glm::translate(glm::mat4(1.0f), position), 0.4f, dbg::DepthMode::AlwaysOnTop, 6.0f);
        }
        if (m_window.keyPressed(GLFW_KEY_K)) {
            m_settings.useVertexColors = !m_settings.useVertexColors;
            LOG_INFO("app", "Vertex colours: {}", m_settings.useVertexColors ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_C)) {
            m_settings.frustumCulling = !m_settings.frustumCulling;
            LOG_INFO("app", "Frustum culling: {}", m_settings.frustumCulling ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_P)) {
            const bool enabled = !prof::CpuProfiler::get().enabled();
            prof::CpuProfiler::get().setEnabled(enabled);
            m_renderer->gpuProfiler().setEnabled(enabled);
            LOG_INFO("app", "CPU/GPU profiling: {}", enabled ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_V)) {
            m_renderer->setVsync(!m_renderer->vsync());
            LOG_INFO("app", "VSync: {}", m_renderer->vsync() ? "on" : "off");
        }
        if (m_window.keyPressed(GLFW_KEY_F12)) {
            m_renderer->requestScreenshot(m_options.executableDirectory / "screenshots" /
                                          std::format("screenshot_{:03}.png", m_screenshotCounter++));
        }
        if (m_window.keyPressed(GLFW_KEY_T)) {
            // Raster -> Hybrid -> Path tracing -> Raster.
            m_settings.renderMode = m_settings.renderMode == gfx::RenderMode::Raster   ? gfx::RenderMode::Hybrid
                                    : m_settings.renderMode == gfx::RenderMode::Hybrid ? gfx::RenderMode::PathTraced
                                                                                       : gfx::RenderMode::Raster;
            LOG_INFO("app", "Renderer: {}{}", gfx::renderModeName(m_settings.renderMode),
                     m_settings.renderMode == gfx::RenderMode::PathTraced && !m_renderer->rayTracingAvailable()
                         ? " (unavailable: no hardware ray tracing, rasterizing instead)"
                         : "");
        }
        if (m_window.keyPressed(GLFW_KEY_R)) {
            m_renderer->resetPathTracer("reset requested");
            LOG_INFO("app", "Path tracer accumulation restarted");
        }
        if (m_window.keyPressed(GLFW_KEY_H)) {
            const uint32_t count = static_cast<uint32_t>(gfx::ShadowTechnique::Count);
            m_settings.shadows.technique =
                static_cast<gfx::ShadowTechnique>((static_cast<uint32_t>(m_settings.shadows.technique) + 1) % count);
            LOG_INFO("app", "Shadow technique: {}{}", gfx::shadowTechniqueName(m_settings.shadows.technique),
                     m_renderer->rayTracingAvailable() ? "" : " (no hardware ray tracing: shadow maps are used)");
        }
        if (m_window.keyPressed(GLFW_KEY_J)) {
            m_settings.parallax.enabled = !m_settings.parallax.enabled;
            LOG_INFO("app", "Parallax occlusion mapping: {} ({} materials with height maps)",
                     m_settings.parallax.enabled ? "on" : "off", m_renderer->gpuScene().heightMappedMaterialCount);
        }
        for (int i = 0; i < 9; ++i)
            if (m_window.keyPressed(GLFW_KEY_1 + i)) {
                selectSceneCamera(i);
                if (m_exploring) spawnPlayerAtCamera(); // walk on from below that camera
            }
    }
    // Exploration: a click into the view captures the mouse again after Esc released it.
    if (m_exploring && !m_mouseLookToggle && !uiMouse && m_window.mousePressed(GLFW_MOUSE_BUTTON_LEFT)) m_mouseLookToggle = true;

    // Mouse look keeps working once started, even if the cursor ends up over a UI window.
    const bool rightMouseLook = m_window.mouseDown(GLFW_MOUSE_BUTTON_RIGHT) && (!uiMouse || m_window.cursorCaptured());
    m_window.setCursorCaptured(m_mouseLookToggle || rightMouseLook);
    if (m_exploring) {
        m_camera.applyMouseLook(m_window);
        updateExploration(m_options.exploreTest ? 1.0f / 60.0f : dt, !uiKeyboard || m_window.cursorCaptured());
    } else if (m_window.cursorCaptured() || (!uiKeyboard && !uiMouse)) {
        m_camera.update(m_window, dt);
    }
}

// ---------------------------------------------------------------------------------------------
// Debug drawing and overlay
// ---------------------------------------------------------------------------------------------

// Scene diagnostics drawn with the debug draw system (F2 and the developer UI).
void Application::drawSceneDebug() {
    dbg::DebugDraw& draw = dbg::debugDraw();

    if (m_cullingFrozen) {
        draw.frustum(glm::inverse(m_frozenViewProjection), dbg::colors::Yellow, dbg::DepthMode::AlwaysOnTop);
        draw.text(10.0f, static_cast<float>(m_renderer->extent().height) - draw.lineHeight() - 10.0f,
                  "CULLING FRUSTUM FROZEN (F)", dbg::colors::Yellow, true);
    }

    // Split-screen shadow comparison: the divider and what is on either side of it.
    if (const gfx::RenderStats& stats = m_renderer->stats();
        m_settings.shadows.technique == gfx::ShadowTechnique::Compare && stats.shadowMapsRendered &&
        stats.rayTracedShadows && m_settings.debugView != gfx::DebugView::ShadowDifference) {
        const VkExtent2D extent = m_renderer->extent();
        const float x = std::clamp(m_settings.shadows.compareSplit, 0.0f, 1.0f) * static_cast<float>(extent.width);
        const float bottom = static_cast<float>(extent.height);
        draw.line2D({x, 0.0f}, {x, bottom}, dbg::colors::Yellow, 2.0f);
        const float y = bottom - 2.0f * draw.lineHeight() - 10.0f;
        const std::string left = std::format("SHADOW MAPS  {} x {} px, PCF {}", m_renderer->shadows().cascadeCount(),
                                             m_renderer->shadows().resolution(), m_settings.shadows.pcfRadius);
        const std::string right = m_settings.shadows.rtSoft && m_settings.sunAngularRadius > 0.0f
                                      ? std::format("RAY TRACED  {} rays, sun radius {:.2f} deg", m_settings.shadows.rtSoftRays,
                                                    m_settings.sunAngularRadius)
                                      : std::string("RAY TRACED  1 ray, hard");
        draw.text(std::max(x - 12.0f - 9.0f * static_cast<float>(left.size()), 10.0f), y, left, dbg::colors::Yellow, true);
        draw.text(x + 12.0f, y, right, dbg::colors::Yellow, true);
    }

    // Shadow cascades: the light-space box each cascade renders (its near side reaches the
    // sun-most point of the scene, so the boxes are long in the light direction).
    if (m_showCascadeBounds && m_renderer->stats().shadowMapsRendered) {
        const gfx::ShadowMaps& shadows = m_renderer->shadows();
        for (uint32_t i = 0; i < shadows.cascadeCount(); ++i)
            draw.frustum(glm::inverse(shadows.cascades()[i].viewProj), kCascadeColors[i], dbg::DepthMode::AlwaysOnTop);
    }

    // Light influence: the range sphere of every point light near the camera.
    if (m_showLightRanges) {
        for (const scene::Light& light : m_scene->lights) {
            if (light.type == scene::LightType::Directional) continue;
            const float intensity = light.intensity > 0.0f ? light.intensity : gfx::lampIntensityUnits(m_settings.lampLumens);
            const float range = light.range > 0.0f ? light.range : gfx::physicalLightRange(intensity, m_settings.lightCutoffLux);
            if (glm::distance(light.position, m_camera.position) > range + 25.0f) continue;
            draw.sphere(light.position, range, toDebugColor(light.color * 0.8f));
            draw.cross(light.position, 0.3f, toDebugColor(light.color), dbg::DepthMode::AlwaysOnTop);
        }
    }

    // Audio emitters (Exploration / Audio tab).
    if (m_audioSettings.debugEmitters) m_sceneAudio.drawDebug(draw, m_camera.position);

    if (!m_sceneDebugDraw) return;

    // World origin and overall bounds.
    draw.axes(glm::mat4(1.0f), 1.0f);
    draw.aabb(m_scene->bounds, dbg::colors::White);
    draw.grid(glm::vec3(0.0f, m_scene->bounds.min.y, 0.0f), 2.0f, 12, dbg::rgba(120, 120, 120, 90));

    // One box per instance, coloured by mesh.
    for (const scene::Instance& instance : m_scene->instances)
        draw.aabb(instance.worldBounds, dbg::colorFromIndex(instance.mesh));

    // Lights.
    for (const scene::Light& light : m_scene->lights) {
        const dbg::Color color = toDebugColor(light.color);
        if (light.type == scene::LightType::Directional) {
            draw.arrow(light.position, light.position + light.direction * 2.0f, dbg::colors::Yellow,
                       dbg::DepthMode::AlwaysOnTop);
        } else {
            draw.cross(light.position, 0.3f, color, dbg::DepthMode::AlwaysOnTop);
            draw.sphere(light.position, 0.12f, color);
        }
        if (glm::distance(light.position, m_camera.position) < 12.0f) draw.text3D(light.position, light.name, color);
    }

    // Cameras authored in the scene, as frusta.
    for (size_t i = 0; i < m_scene->cameras.size(); ++i) {
        const scene::Camera& camera = m_scene->cameras[i];
        const float aspect = camera.aspect > 0.0f ? camera.aspect : 16.0f / 9.0f;
        glm::mat4 projection = glm::perspectiveRH_ZO(camera.yfov, aspect, 0.15f, 1.5f);
        projection[1][1] *= -1.0f;
        draw.frustum(glm::inverse(projection * glm::inverse(camera.world)), dbg::colors::Cyan);
        draw.axes(camera.world, 0.4f);
        draw.text3D(glm::vec3(camera.world[3]), std::format("[{}] {}", i + 1, camera.name), dbg::colors::Cyan);
    }
}

void Application::buildOverlay() {
    if (m_overlay.mode == dbg::PerformanceOverlay::Mode::Off) return;

    // VMA budget queries are cheap but there is no reason to run them every frame.
    if (--m_memoryStatsCountdown <= 0) {
        m_memoryStats = m_context.queryMemoryStats();
        m_memoryStatsCountdown = 30;
    }

    const gfx::GpuScene& gpuScene = m_renderer->gpuScene();
    const gfx::ShadowMaps& shadows = m_renderer->shadows();
    dbg::OverlayData data;
    data.deviceName = m_context.deviceName;
    data.width = m_renderer->extent().width;
    data.height = m_renderer->extent().height;
    data.presentMode = gfx::presentModeName(m_renderer->swapchain().presentMode);
    data.renderStats = m_renderer->stats();
    data.meshCount = gpuScene.meshCount;
    data.primitiveCount = gpuScene.primitiveCount;
    data.materialCount = gpuScene.materialCount;
    data.textureCount = gpuScene.textureCount;
    data.compressedTextureCount = gpuScene.compressedTextureCount;
    data.sceneTriangles = gpuScene.triangleCount;
    data.memory = m_memoryStats;
    data.breakdown = m_renderer->memoryBreakdown();
    data.validationEnabled = m_context.validationEnabled;
    data.validationErrors = m_context.validationErrors.load();
    data.validationWarnings = m_context.validationWarnings.load();
    data.logWarnings = logWarningCount();
    data.logErrors = logErrorCount();
    data.debugViewName = gfx::debugViewName(m_settings.debugView);
    data.shadingModelName = shadingModelName(m_settings.shadingModel);
    data.frustumCulling = m_settings.frustumCulling;
    data.cullingFrozen = m_cullingFrozen;
    data.wireframe = m_settings.wireframe;
    data.sceneDebugDraw = m_sceneDebugDraw;
    data.profilingEnabled = prof::CpuProfiler::get().enabled();
    data.shadowsEnabled = data.renderStats.shadowMapsRendered;
    data.renderModeName = data.renderStats.pathTraced ? "path tracing" : "rasterization";
    data.shadowTechniqueName = !m_settings.shadows.enabled || data.renderStats.pathTraced ? "off"
                               : data.renderStats.rayTracedShadows && data.renderStats.shadowMapsRendered ? "maps + ray traced"
                               : data.renderStats.rayTracedShadows ? "ray traced"
                                                                   : "shadow maps";
    data.rayTracingAvailable = m_renderer->rayTracingAvailable();
    data.parallaxMaterials = data.renderStats.parallaxMapping ? gpuScene.heightMappedMaterialCount : 0;
    data.cascadeCount = shadows.cascadeCount();
    data.shadowResolution = shadows.resolution();
    data.fxaa = m_settings.fxaa && !m_renderer->stats().pathTraced;
    data.exposureEv = m_settings.exposureEv;
    data.tonemapperName = gfx::tonemapperName(m_settings.tonemapper);
    data.environmentLoaded = m_renderer->environment().loaded();
    data.environmentLighting = m_settings.environmentLighting && data.environmentLoaded;
    data.cameraPosition = m_camera.position;
    data.cameraSpeed = m_camera.moveSpeed;
    if (m_renderer->rayTracingAvailable()) {
        const auto& as = m_renderer->accelerationStats();
        data.tlasInstances = as.instanceCount;
        data.blasCount = as.blasCount;
        const gfx::DenoiserStats& ds = m_renderer->pathTracer().denoiserStats();
        const gfx::PathTracer& tracer = m_renderer->pathTracer();
        if (ds.valid && tracer.reconstructing() && !tracer.rayReconstructionActive()) {
            data.raysPerPixel = ds.raysPerPixel;
            data.historyReused = ds.surfacePixels ? static_cast<double>(ds.reusedPixels) / ds.surfacePixels : 0.0;
        }
        if (tracer.reconstructing())
            data.reconstruction = tracer.rayReconstructionActive()
                                      ? std::format("DLSS Ray Reconstruction (preset {})",
                                                    m_settings.pathTracer.denoiser.rrPreset == 0
                                                        ? std::string("driver default")
                                                        : std::string(1, char('A' + m_settings.pathTracer.denoiser.rrPreset - 1)))
                                      : std::string("custom denoiser");
    }
    data.debugViewFallback = !gfx::debugViewSupported(m_settings.debugView, data.renderStats.pathTraced);

    m_overlay.build(dbg::debugDraw(), data, prof::CpuProfiler::get(), m_renderer->gpuProfiler());
}

// ---------------------------------------------------------------------------------------------
// Self-test
// ---------------------------------------------------------------------------------------------

// Scripted sequence for automated verification (--self-test). Each step drives the same state
// the keyboard shortcuts and the developer UI drive, so the run covers swapchain and shadow map
// recreation, texture reloads and every debug path.
void Application::selfTestStep(int frame) {
    // A frame can be skipped (minimized, swapchain recreated) without the counter advancing;
    // each step must still run exactly once.
    if (frame == m_selfTestLastFrame) return;
    m_selfTestLastFrame = frame;
    // Up to frame 1080 the checks exercise the custom denoiser (several steps reset the path
    // tracer settings to their defaults, whose backend is DLSS-RR); DLSS-RR is checked after.
    if (frame < 1080) m_settings.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom;
    // Its dust drifts and its samples change every frame; the image comparisons are about the path tracer.
    if (frame < 1126) m_settings.volumetrics.enabled = false;

    const auto step = [frame](int at, const char* what) {
        if (frame != at) return false;
        LOG_INFO("selftest", "frame {}: {}", frame, what);
        return true;
    };
    dbg::DebugDraw& draw = dbg::debugDraw();
    const std::filesystem::path shots = m_options.executableDirectory / "screenshots";

    if (step(10, "full overlay, scene debug draw, cascade bounds, light ranges, developer UI")) {
        // The checks up to frame 1076 exercise the custom denoiser; DLSS Ray Reconstruction
        // (the default where available) is checked from frame 1080 on.
        m_settings.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom;
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Full;
        m_sceneDebugDraw = true;
        m_showCascadeBounds = true;
        m_showLightRanges = true;
        m_devUi.setVisible(true);
    }
    // Visit every developer UI tab so all panel code runs.
    if (frame >= 15 && frame < 105 && (frame - 15) % 10 == 0) {
        m_uiTabRequest = (frame - 15) / 10;
        LOG_INFO("selftest", "frame {}: developer UI tab {}", frame, m_uiTabRequest);
    }
    if (step(30, "resize window to 1280x720")) m_window.setSize(1280, 720);
    constexpr int kViewStart = 40;
    constexpr int kViewFrames = 3; // every debug view, including the ray tracing and parallax ones
    const int viewCount = static_cast<int>(gfx::DebugView::Count);
    if (frame >= kViewStart && frame < kViewStart + kViewFrames * viewCount && (frame - kViewStart) % kViewFrames == 0) {
        m_settings.debugView = static_cast<gfx::DebugView>((frame - kViewStart) / kViewFrames);
        LOG_INFO("selftest", "frame {}: debug view '{}'", frame, gfx::debugViewName(m_settings.debugView));
    }
    if (step(120, "debug view back to lit, wireframe on")) {
        m_settings.debugView = gfx::DebugView::Lit;
        m_settings.wireframe = true;
    }
    if (step(130, "wireframe off, vsync off")) {
        m_settings.wireframe = false;
        m_renderer->setVsync(false);
    }
    if (step(140, "freeze culling frustum and turn the camera")) {
        freezeCulling(true);
        m_camera.yaw += 1.2f;
        m_camera.position += glm::vec3(0.0f, 2.0f, 0.0f);
    }
    if (step(155, "unfreeze culling, culling off")) {
        m_cullingFrozen = false;
        m_settings.frustumCulling = false;
    }
    if (step(165, "culling on, profiling off")) {
        m_settings.frustumCulling = true;
        prof::CpuProfiler::get().setEnabled(false);
        m_renderer->gpuProfiler().setEnabled(false);
    }
    if (step(175, "profiling on, timed debug primitives of every type")) {
        prof::CpuProfiler::get().setEnabled(true);
        m_renderer->gpuProfiler().setEnabled(true);
        const glm::vec3 p = m_camera.position + m_camera.forward() * 3.0f;
        draw.sphere(p, 0.4f, dbg::colors::Yellow, dbg::DepthMode::Tested, 1.0f);
        draw.axes(glm::translate(glm::mat4(1.0f), p), 0.6f, dbg::DepthMode::AlwaysOnTop, 1.0f);
        draw.arrow(p, p + glm::vec3(0.0f, 1.0f, 0.0f), dbg::colors::Magenta, dbg::DepthMode::Tested, 1.0f);
        draw.cylinder(p + glm::vec3(1.0f, -0.5f, 0.0f), p + glm::vec3(1.0f, 0.5f, 0.0f), 0.3f, dbg::colors::Orange,
                      dbg::DepthMode::Tested, 1.0f);
        draw.circle(p, m_camera.forward(), 0.8f, dbg::colors::Green, dbg::DepthMode::Tested, 1.0f);
        draw.cross(p - glm::vec3(1.0f, 0.0f, 0.0f), 0.5f, dbg::colors::Red, dbg::DepthMode::AlwaysOnTop, 1.0f);
        draw.orientedBox(glm::rotate(glm::translate(glm::mat4(1.0f), p), 0.6f, glm::vec3(0.0f, 1.0f, 0.0f)),
                         AABB{glm::vec3(-0.3f), glm::vec3(0.3f)}, dbg::colors::Cyan, dbg::DepthMode::Tested, 1.0f);
    }
    if (frame >= 175 && frame < 205) {
        // One-frame 2D primitives.
        draw.rectOutline(700.0f, 20.0f, 220.0f, 60.0f, dbg::colors::Yellow, 2.0f);
        draw.line2D({700.0f, 20.0f}, {920.0f, 80.0f}, dbg::colors::Red, 2.0f);
        draw.text(710.0f, 30.0f, "self-test: 2D primitives\nsecond line", dbg::colors::White, true);
    }
    if (step(190, "screenshot of the debug primitives")) m_renderer->requestScreenshot(shots / "selftest_primitives.png");
    if (step(205, "resize window to 1920x1080")) m_window.setSize(1920, 1080);
    if (step(215, "switch to scene camera 3")) selectSceneCamera(3);
    if (step(225, "minimize window")) {
        m_minimizedWaits = 0;
        m_window.iconify();
    }
    if (step(240, "vsync on, compact overlay")) {
        m_renderer->setVsync(true);
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Compact;
    }
    if (step(250, "shadows: 2 cascades, 1024 px (map recreated), PCF radius 2, stabilization off")) {
        m_settings.shadows.cascadeCount = 2;
        m_settings.shadows.resolution = 1024;
        m_settings.shadows.pcfRadius = 2;
        m_settings.shadows.stabilize = false;
    }
    if (step(265, "shadows: 4 cascades, 4096 px (map recreated), stabilization on, shadow map preview")) {
        m_settings.shadows.cascadeCount = 4;
        m_settings.shadows.resolution = 4096;
        m_settings.shadows.pcfRadius = 1;
        m_settings.shadows.stabilize = true;
        m_settings.shadowMapPreview = true;
    }
    if (step(275, "screenshot with shadow map preview")) m_renderer->requestScreenshot(shots / "selftest_shadows.png");
    if (step(285, "shadows off (preview must disappear)")) m_settings.shadows.enabled = false;
    if (step(295, "shadows on at 2048 px, FXAA off")) {
        m_settings.shadows.enabled = true;
        m_settings.shadows.resolution = 2048;
        m_settings.shadowMapPreview = false;
        m_settings.fxaa = false;
    }
    if (step(305, "FXAA on, Reinhard tone mapping, exposure +1 EV")) {
        m_settings.fxaa = true;
        m_settings.tonemapper = gfx::Tonemapper::Reinhard;
        m_settings.exposureEv = 1.0f;
    }
    if (step(315, "ACES, exposure 0, environment lighting and sky off")) {
        m_settings.tonemapper = gfx::Tonemapper::Aces;
        m_settings.exposureEv = 0.0f;
        m_settings.environmentLighting = false;
        m_settings.showSky = false;
    }
    if (step(325, "environment lighting and sky on, request PBR shading")) {
        m_settings.environmentLighting = true;
        m_settings.showSky = true;
        setShadingModel(gfx::ShadingModel::Pbr);
        if (!gfx::kPbrAvailable && m_settings.shadingModel != gfx::ShadingModel::Legacy)
            LOG_ERROR("selftest", "PBR shading was enabled although pbr_brdf.glsl is not implemented");
    }
    if (step(330, "GPU validation of the BRDF (pbr_brdf.glsl)")) {
        if (!runBrdfValidation()) LOG_ERROR("selftest", "BRDF validation failed");
    }
    if (step(335, "settings file round trip")) {
        const std::filesystem::path file = m_options.executableDirectory / "selftest_settings.ini";
        const float exposure = m_settings.exposureEv;
        const uint32_t cascades = m_settings.shadows.cascadeCount;
        const bool fxaa = m_settings.fxaa;
        m_settingsFile.save(file);
        m_settings.exposureEv = 3.25f;
        m_settings.shadows.cascadeCount = 1;
        m_settings.fxaa = !fxaa;
        const bool loaded = m_settingsFile.load(file);
        if (!loaded || m_settings.exposureEv != exposure || m_settings.shadows.cascadeCount != cascades ||
            m_settings.fxaa != fxaa)
            LOG_ERROR("selftest", "settings round trip failed");
        else
            LOG_INFO("selftest", "settings round trip OK ({} settings)", m_settingsFile.size());
        std::error_code ec;
        std::filesystem::remove(file, ec);
    }
    if (step(345, "texture reload at 1024 px (BC compressed)")) {
        m_maxTextureSize = 1024;
        reloadTextures();
    }
    if (step(355, "texture reload at 2048 px")) {
        m_maxTextureSize = 2048;
        reloadTextures();
    }
    if (step(365, "overlay off, all debug drawing off, developer UI hidden (debug and UI passes must disappear)")) {
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Off;
        m_sceneDebugDraw = false;
        m_showCascadeBounds = false;
        m_showLightRanges = false;
        m_devUi.setVisible(false);
        draw.clear(); // also drops timed primitives that are still alive
    }
    if (step(380, "screenshot with all debug output off")) m_renderer->requestScreenshot(shots / "selftest_clean.png");
    if (step(385, "log GPU profile (must contain no Debug Draw or Developer UI scope)"))
        m_renderer->gpuProfiler().dumpToLog("debug off");
    if (step(395, "full overlay and developer UI again")) {
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Full;
        m_devUi.setVisible(true);
    }
    if (step(420, "screenshot with the developer UI")) m_renderer->requestScreenshot(shots / "selftest_ui.png");

    // =============================================================================================
    // Phase 3: acceleration structures, ray-traced shadows, parallax occlusion mapping, path tracing
    // =============================================================================================
    const bool rt = m_renderer->rayTracingAvailable();
    const gfx::RenderStats& stats = m_renderer->stats();
    const gfx::PathTracer& pathTracer = m_renderer->pathTracer();
    const auto expect = [](bool condition, const std::string& what) {
        if (condition)
            LOG_INFO("selftest", "  ok: {}", what);
        else
            LOG_ERROR("selftest", "  FAILED: {}", what);
    };

    if (step(430, "acceleration structures")) {
        if (!rt) {
            LOG_INFO("selftest", "  hardware ray tracing unavailable ({}): ray tracing steps fall back to rasterization",
                     m_context.rayTracingStatus);
        } else {
            const gfx::AccelerationStats& as = m_renderer->accelerationStats();
            expect(as.blasCount == m_scene->meshes.size(), std::format("one BLAS per mesh ({} of {})", as.blasCount,
                                                                       m_scene->meshes.size()));
            expect(as.geometryCount == m_scene->primitives.size(),
                   std::format("one BLAS geometry per primitive ({} of {})", as.geometryCount, m_scene->primitives.size()));
            expect(as.instanceCount == m_scene->meshInstances.size(),
                   std::format("one TLAS instance per scene node with a mesh ({} of {})", as.instanceCount,
                               m_scene->meshInstances.size()));
            expect(as.instancedTriangles == m_scene->instancedTriangleCount(),
                   std::format("TLAS reaches every instanced triangle ({})", as.instancedTriangles));
            expect(as.blasBytes > 0 && as.blasBytes <= as.blasBytesUncompacted && as.tlasBytes > 0,
                   std::format("BLAS {:.1f} MiB (uncompacted {:.1f} MiB), TLAS {:.2f} MiB", as.blasBytes / 1048576.0,
                               as.blasBytesUncompacted / 1048576.0, as.tlasBytes / 1048576.0));
            expect(pathTracer.available(), std::format("path tracing pipeline created ({:.1f} ms)", pathTracer.pipelineCreateMs()));
            const uint64_t ptBytes = m_renderer->memoryBreakdown().pathTracer;
            expect(ptBytes < (1u << 20), std::format("path tracer images not allocated before first use ({:.2f} MiB: shader "
                                                     "binding table only)", ptBytes / 1048576.0));
        }
    }
    if (step(435, "shadow technique: ray traced (hard, 1 ray per fragment)")) {
        m_settings.shadows.technique = gfx::ShadowTechnique::RayTraced;
        m_settings.shadows.rtSoft = false;
        selectSceneCamera(1);
    }
    if (step(443, "ray-traced shadows active, no shadow map pass")) {
        expect(stats.rayTracedShadows == rt, rt ? "ray queries in use" : "ray queries not in use (unavailable)");
        expect(stats.shadowMapsRendered == !rt && (stats.shadowDrawCalls == 0) == rt,
               rt ? "shadow maps not rendered" : "shadow maps rendered as the fallback");
        m_renderer->requestScreenshot(shots / "selftest_rt_shadows.png");
    }
    if (step(450, "soft ray-traced shadows: 8 rays over a 1 degree sun")) {
        m_settings.shadows.rtSoft = true;
        m_settings.shadows.rtSoftRays = 8;
        m_settings.sunAngularRadius = 1.0f;
    }
    if (step(458, "shadow technique: split-screen comparison")) m_settings.shadows.technique = gfx::ShadowTechnique::Compare;
    if (step(466, "comparison renders both techniques")) {
        expect(stats.shadowMapsRendered && stats.rayTracedShadows == rt, "shadow maps and ray queries in the same frame");
        m_renderer->requestScreenshot(shots / "selftest_shadow_compare.png");
    }
    if (step(470, "shadow difference view")) m_settings.debugView = gfx::DebugView::ShadowDifference;
    if (step(476, "back to shadow maps, lit; start the shadow timing experiment")) {
        m_settings.debugView = gfx::DebugView::Lit;
        m_settings.shadows.technique = gfx::ShadowTechnique::ShadowMaps;
        m_settings.shadows.rtSoft = false;
        m_settings.sunAngularRadius = 0.27f;
        startExperiment(Experiment::Shadows, 8, 24); // 3 x 32 frames
    }
    if (step(580, "shadow timing experiment finished")) {
        expect(m_experiment.kind == Experiment::None && m_shadowTimingValid, "experiment completed and restored the settings");
        expect(m_shadowTiming[1].samples > 0 && m_shadowTiming[1].shadowMs > 0.0, "shadow map variant measured a shadow pass");
        if (rt) expect(m_shadowTiming[2].samples > 0 && m_shadowTiming[2].shadowMs == 0.0, "ray-traced variant has no shadow pass");
        expect(m_settings.shadows.technique == gfx::ShadowTechnique::ShadowMaps && m_settings.shadows.enabled,
               "settings restored");
    }

    // --- parallax occlusion mapping -----------------------------------------------------------
    if (step(585, "parallax mapping: nothing to do without height data")) {
        expect(m_renderer->gpuScene().heightMappedMaterialCount == 0 && !stats.parallaxMapping,
               "no material has a height map by default (Sponza ships none), parallax mapping inactive");
        // A normal map must never be accepted as a height map.
        const scene::Image* normalMap = nullptr;
        for (const scene::Image& image : m_scene->images)
            if (image.normalMap && !image.path.empty()) normalMap = &image;
        if (normalMap) {
            scene::Image image;
            std::string error;
            const bool accepted = scene::loadHeightMapImage(normalMap->path, 512, image, error);
            expect(!accepted, std::format("normal map '{}' refused as height data", normalMap->name));
        }
    }
    if (step(590, "parallax mapping: procedural test material on the floor (textures re-uploaded)")) {
        m_pomTestEnabled = true;
        m_pomTestMaterial = std::max(findMaterial("floor_01"), 0);
        m_settings.parallax.enabled = true;
        gfx::applyParallaxPreset(m_settings.parallax, gfx::ParallaxPreset::High);
        m_settings.parallax.selfShadow = true;
        reloadTextures();
        selectSceneCamera(0);
        m_camera.position.y = std::min(m_camera.position.y, m_scene->bounds.min.y + 1.2f);
        m_camera.pitch = std::min(m_camera.pitch, -0.45f);
    }
    if (step(600, "parallax mapping active")) {
        expect(m_renderer->gpuScene().heightMappedMaterialCount == 1 && stats.parallaxMapping,
               "one material has a height map and parallax mapping runs");
        m_renderer->requestScreenshot(shots / "selftest_pom.png");
    }
    if (step(604, "parallax debug view: height")) m_settings.debugView = gfx::DebugView::PomHeight;
    if (step(608, "parallax debug view: UV displacement")) m_settings.debugView = gfx::DebugView::PomDisplacement;
    if (step(612, "lit; Ultra preset without self-shadowing")) {
        m_settings.debugView = gfx::DebugView::Lit;
        gfx::applyParallaxPreset(m_settings.parallax, gfx::ParallaxPreset::Ultra);
        m_settings.parallax.selfShadow = false;
    }
    if (step(616, "Low preset, manual override to 6-20 layers, self-shadowing on")) {
        gfx::applyParallaxPreset(m_settings.parallax, gfx::ParallaxPreset::Low);
        m_settings.parallax.minLayers = 6;
        m_settings.parallax.maxLayers = 20;
        m_settings.parallax.preset = gfx::ParallaxPreset::Custom;
        m_settings.parallax.selfShadow = true;
    }
    if (step(620, "external height map: write a greyscale PNG and assign it to a wall material")) {
        // A simple tileable relief written next to the executable (not into the scene's folder).
        constexpr int kSize = 256;
        std::vector<uint8_t> pixels(kSize * kSize);
        for (int y = 0; y < kSize; ++y)
            for (int x = 0; x < kSize; ++x) {
                const float u = static_cast<float>(x) / kSize * 6.2831853f * 4.0f, v = static_cast<float>(y) / kSize * 6.2831853f * 4.0f;
                pixels[y * kSize + x] = static_cast<uint8_t>(127.5f + 127.5f * std::sin(u) * std::sin(v));
            }
        const std::filesystem::path file = m_options.executableDirectory / "selftest_height.png";
        const bool written = stbi_write_png(file.string().c_str(), kSize, kSize, 1, pixels.data(), kSize) != 0;
        expect(written, "height map file written");
        const int wall = std::max(findMaterial("brickwall_02"), 0);
        m_heightMaps.push_back({m_materialBase.materials[wall].name, file, 1.0f});
        reloadTextures();
    }
    if (step(630, "external height map in use")) {
        expect(m_renderer->gpuScene().heightMappedMaterialCount == 2, "two materials have height maps now");
        std::error_code ec;
        std::filesystem::remove(m_options.executableDirectory / "selftest_height.png", ec);
    }
    if (step(632, "parallax timing experiment (High preset)")) {
        gfx::applyParallaxPreset(m_settings.parallax, gfx::ParallaxPreset::High);
        startExperiment(Experiment::Parallax, 8, 24); // 2 x 32 frames
    }
    if (step(704, "parallax timing experiment finished; remove the external height map")) {
        expect(m_experiment.kind == Experiment::None && m_pomTimingValid && m_pomTiming[1].samples > 0,
               "experiment completed");
        m_heightMaps.clear();
        reloadTextures();
    }

    // --- path tracing ------------------------------------------------------------------------------
    if (step(712, "renderer: path tracing, reference accumulation (1 spp per frame, 3 bounces)")) {
        expect(m_renderer->gpuScene().heightMappedMaterialCount == 1, "only the test material keeps a height map");
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.pathTracer = gfx::PathTracerSettings{};
        // Phase 3 steps: the progressive reference accumulation (Phase 4 tests reconstruction below).
        m_settings.pathTracer.denoiser.spatial = false;
        m_settings.pathTracer.denoiser.temporal = false;
        m_settings.pathTracer.maxBounces = 3;
        selectSceneCamera(1);
    }
    if (step(724, "accumulation is progressing")) {
        if (rt) {
            expect(stats.pathTraced && stats.pathTracerSamples >= 8,
                   std::format("{} samples accumulated after 12 frames", stats.pathTracerSamples));
            expect(!stats.shadowMapsRendered && stats.drawCalls == 0, "no rasterized scene or shadow passes while path tracing");
            const uint64_t ptBytes = m_renderer->memoryBreakdown().pathTracer;
            expect(!pathTracer.reconstructing() && ptBytes > (16u << 20) && ptBytes < (128u << 20),
                   std::format("reference accumulation allocated its images only ({:.0f} MiB, no denoiser images)",
                               ptBytes / 1048576.0));
        } else {
            expect(!stats.pathTraced && stats.drawCalls > 0, "path tracing unavailable: the rasterizer keeps rendering");
        }
        m_selfTestResets = pathTracer.resetCount();
    }
    if (step(726, "move the camera (accumulation must restart)")) m_camera.yaw += 0.15f;
    if (step(729, "camera reset") && rt) {
        expect(pathTracer.resetCount() == m_selfTestResets + 1 && stats.pathTracerSamples <= 4,
               std::format("restarted: {} samples, reason '{}'", stats.pathTracerSamples, pathTracer.lastResetReason()));
        m_selfTestResets = pathTracer.resetCount();
        m_selfTestSamples = stats.pathTracerSamples;
    }
    if (step(731, "hide the developer UI, change the overlay, exposure and tone mapper, toggle profiling (no restart)")) {
        m_devUi.setVisible(false);
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Compact;
        m_settings.exposureEv = 0.5f;
        m_settings.tonemapper = gfx::Tonemapper::Reinhard;
        prof::CpuProfiler::get().setEnabled(false);
        m_renderer->gpuProfiler().setEnabled(false);
    }
    if (step(737, "show the developer UI again, restore profiling")) {
        m_devUi.setVisible(true);
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Full;
        m_settings.exposureEv = 0.0f;
        m_settings.tonemapper = gfx::Tonemapper::Aces;
        prof::CpuProfiler::get().setEnabled(true);
        m_renderer->gpuProfiler().setEnabled(true);
    }
    if (step(741, "no restart from UI, overlay, profiling or post-processing changes") && rt) {
        expect(pathTracer.resetCount() == m_selfTestResets && stats.pathTracerSamples >= m_selfTestSamples + 10,
               std::format("accumulation continued: {} -> {} samples, {} restarts", m_selfTestSamples,
                           stats.pathTracerSamples, pathTracer.resetCount() - m_selfTestResets));
    }
    if (step(743, "path tracing settings change: 6 bounces, 2 spp per frame")) {
        m_settings.pathTracer.maxBounces = 6;
        m_settings.pathTracer.samplesPerFrame = 2;
    }
    if (step(746, "settings reset") && rt) {
        expect(pathTracer.resetCount() == m_selfTestResets + 1 && stats.pathTracerSamples <= 8,
               std::format("restarted: {} samples, reason '{}'", stats.pathTracerSamples, pathTracer.lastResetReason()));
        m_selfTestResets = pathTracer.resetCount();
    }
    if (step(748, "lighting change: environment intensity 1.5")) m_settings.environmentIntensity = 1.5f;
    if (step(751, "lighting reset") && rt) {
        expect(pathTracer.resetCount() == m_selfTestResets + 1,
               std::format("restarted, reason '{}'", pathTracer.lastResetReason()));
        m_settings.environmentIntensity = 1.0f;
    }
    if (step(754, "material change: remove the test material (textures re-uploaded)")) {
        m_selfTestResets = pathTracer.resetCount();
        m_pomTestEnabled = false;
        reloadTextures();
    }
    if (step(757, "material reset") && rt) {
        expect(pathTracer.resetCount() == m_selfTestResets + 1,
               std::format("restarted, reason '{}'", pathTracer.lastResetReason()));
    }
    // Path tracer debug views.
    if (step(759, "path tracer view: albedo")) m_settings.debugView = gfx::DebugView::Albedo;
    if (step(763, "path tracer view: normals")) m_settings.debugView = gfx::DebugView::Normal;
    if (step(767, "path tracer view: roughness")) m_settings.debugView = gfx::DebugView::Roughness;
    if (step(771, "path tracer view: ray count")) m_settings.debugView = gfx::DebugView::RayCount;
    if (step(775, "path tracer view: sample count")) m_settings.debugView = gfx::DebugView::PtSamples;
    if (step(779, "lit; resize to 1280x720 while path tracing")) {
        m_settings.debugView = gfx::DebugView::Lit;
        m_selfTestResets = pathTracer.resetCount();
        m_window.setSize(1280, 720);
    }
    if (step(790, "resize reset") && rt) {
        expect(pathTracer.resetCount() > m_selfTestResets && m_renderer->extent().width == 1280 &&
                   pathTracer.lastResetReason() == "resolution changed",
               std::format("restarted at {}x{}, reason '{}'", m_renderer->extent().width, m_renderer->extent().height,
                           pathTracer.lastResetReason()));
    }
    if (step(792, "minimize window while path tracing")) {
        m_minimizedWaits = 0;
        m_window.iconify();
    }
    if (step(800, "sample limit: stop 12 samples from now; explicit reset button")) {
        m_renderer->resetPathTracer("reset requested");
        m_settings.pathTracer.samplesPerFrame = 4;
        m_settings.pathTracer.maxSamples = 48;
    }
    if (step(820, "sample limit reached") && rt) {
        expect(stats.pathTracerSamples == 48 && stats.pathTracerFrameSamples == 0,
               std::format("{} samples accumulated, {} traced this frame (idle at the limit)", stats.pathTracerSamples,
                           stats.pathTracerFrameSamples));
        m_renderer->requestScreenshot(shots / "selftest_pathtraced.png");
    }
    if (step(824, "sun sampling variants: BSDF sampling only, then next-event estimation without MIS")) {
        m_settings.pathTracer.maxSamples = 0;
        m_settings.pathTracer.sunNee = false;
    }
    if (step(828, "next-event estimation without MIS, no Russian roulette, radiance clamp 10")) {
        m_settings.pathTracer.sunNee = true;
        m_settings.pathTracer.sunMis = false;
        m_settings.pathTracer.russianRoulette = false;
        m_settings.pathTracer.radianceClamp = 10.0f;
    }
    if (step(832, "non-deterministic seeds, direct lighting only (0 bounces)")) {
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.pathTracer.denoiser.spatial = false;
        m_settings.pathTracer.denoiser.temporal = false;
        m_settings.pathTracer.deterministic = false;
        m_settings.pathTracer.maxBounces = 0;
    }
    if (step(836, "back to rasterization with ray-traced shadows; resize to 1920x1080")) {
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.renderMode = gfx::RenderMode::Raster;
        m_settings.shadows.technique = gfx::ShadowTechnique::RayTraced;
        m_window.setSize(1920, 1080);
    }
    if (step(848, "rasterizer restored")) {
        expect(!stats.pathTraced && stats.drawCalls > 0, "scene pass renders again");
        expect(stats.rayTracedShadows == rt, rt ? "ray-traced shadows" : "shadow maps (fallback)");
        expect(m_renderer->gpuScene().heightMappedMaterialCount == 0 && !stats.parallaxMapping, "no height maps left");
        m_settings.shadows.technique = gfx::ShadowTechnique::ShadowMaps;
    }
    if (step(852, "Phase 3 settings round trip")) {
        const std::filesystem::path file = m_options.executableDirectory / "selftest_settings.ini";
        m_settings.pathTracer.maxBounces = 7;
        m_settings.parallax.heightScale = 0.05f;
        m_settings.shadows.technique = gfx::ShadowTechnique::Compare;
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settingsFile.save(file);
        m_settings.pathTracer.maxBounces = 1;
        m_settings.parallax.heightScale = 0.01f;
        m_settings.shadows.technique = gfx::ShadowTechnique::ShadowMaps;
        m_settings.renderMode = gfx::RenderMode::Raster;
        const bool loaded = m_settingsFile.load(file);
        expect(loaded && m_settings.pathTracer.maxBounces == 7 && m_settings.parallax.heightScale == 0.05f &&
                   m_settings.shadows.technique == gfx::ShadowTechnique::Compare &&
                   m_settings.renderMode == gfx::RenderMode::PathTraced,
               std::format("ray tracing and parallax settings persisted ({} settings)", m_settingsFile.size()));
        std::error_code ec;
        std::filesystem::remove(file, ec);
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.parallax = gfx::ParallaxSettings{};
        m_settings.shadows.technique = gfx::ShadowTechnique::ShadowMaps;
        m_settings.renderMode = gfx::RenderMode::Raster;
    }
    if (step(860, "ray tracing tab")) m_uiTabRequest = 6;
    selfTestPhase4(frame);
}

void Application::requestTestImage(int slot) {
    m_renderer->requestHdrReadback();
    m_testImagePending = slot;
    m_testImageRequestFrame = m_selfTestLastFrame;
}

// Called every self-test frame: stores the readback of the frame after which it was requested.
bool Application::collectTestImage(int frame) {
    if (m_testImagePending < 0 || frame <= m_testImageRequestFrame || m_renderer->hdrReadbackPending()) return false;
    m_testImages[m_testImagePending] = m_renderer->hdrReadback();
    m_testImagePending = -1;
    return true;
}

// =============================================================================================
// Phase 4: reconstruction (denoiser), light sampling, lazy allocation
// =============================================================================================
void Application::selfTestPhase4(int frame) {
    collectTestImage(frame);
    const auto step = [frame](int at, const char* what) {
        if (frame != at) return false;
        LOG_INFO("selftest", "frame {}: {}", frame, what);
        return true;
    };
    const auto expect = [](bool condition, const std::string& what) {
        if (condition)
            LOG_INFO("selftest", "  ok: {}", what);
        else
            LOG_ERROR("selftest", "  FAILED: {}", what);
    };
    const bool rt = m_renderer->rayTracingAvailable();
    const gfx::RenderStats& stats = m_renderer->stats();
    const gfx::PathTracer& pathTracer = m_renderer->pathTracer();
    const gfx::DenoiserStats& ds = pathTracer.denoiserStats();
    const auto reused = [&ds] { return ds.surfacePixels ? 100.0 * ds.reusedPixels / ds.surfacePixels : 0.0; };
    const std::filesystem::path shots = m_options.executableDirectory / "screenshots";
    if (frame >= 870 && !rt) {
        if (step(870, "Phase 4 steps need hardware ray tracing: skipped")) {}
        return;
    }

    if (step(870, "Phase 4: path tracing with the default settings (spatiotemporal reconstruction), camera 1")) {
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.pathTracer = gfx::PathTracerSettings{};
        selectSceneCamera(1);
        m_uiTabRequest = 6; // ray tracing tab with the reconstruction controls and timings
    }
    if (step(880, "reconstruction active, denoiser images allocated on first use")) {
        const uint64_t ptBytes = m_renderer->memoryBreakdown().pathTracer;
        expect(stats.pathTraced && pathTracer.reconstructing(), "reconstruction path in use");
        expect(ptBytes > (128u << 20), std::format("path tracer + denoiser images: {:.0f} MiB", ptBytes / 1048576.0));
        expect(ds.valid && reused() > 90.0, std::format("still camera: history reused for {:.1f} % of surface pixels", reused()));
        m_selfTestResets = pathTracer.resetCount();
    }
    if (frame > 880 && frame <= 900) m_camera.yaw += 0.01f; // pan the camera for 20 frames
    if (step(903, "camera motion and temporal reprojection")) {
        expect(pathTracer.resetCount() == m_selfTestResets, "camera motion keeps the history (no restart)");
        expect(ds.valid && reused() > 85.0 && ds.meanHistory > 5.0,
               std::format("while panning: history reused for {:.1f} %, mean history {:.1f} frames", reused(), ds.meanHistory));
    }
    if (step(905, "camera cut to scene camera 0 (disocclusion everywhere)")) selectSceneCamera(0);
    // (A camera change in step F applies to frame F + 1; the counters of frame F arrive in step F + 3.)
    if (step(909, "disocclusion detected")) {
        expect(ds.valid && reused() < 50.0, std::format("after the cut: history reused for only {:.1f} % of surface pixels", reused()));
        expect(pathTracer.resetCount() == m_selfTestResets, "the cut is handled by history rejection, not a restart");
    }
    if (step(918, "history rebuilt")) expect(ds.valid && reused() > 90.0, std::format("10 frames later: reused {:.1f} %", reused()));
    if (step(920, "history rejection threshold: normal tolerance above 1 (rejects every texel)"))
        m_settings.pathTracer.denoiser.normalTolerance = 1.5f;
    if (step(924, "history rejection threshold respected")) {
        expect(ds.valid && reused() < 1.0, std::format("history reused for {:.2f} % with an impossible threshold", reused()));
        m_settings.pathTracer.denoiser.normalTolerance = gfx::DenoiserSettings{}.normalTolerance;
    }

    // Determinism of the reconstruction: two identical restarts give identical images.
    if (step(926, "deterministic reconstruction: restart A")) m_renderer->resetPathTracer("determinism test A");
    if (step(941, "capture after 15 frames")) requestTestImage(0);
    if (step(943, "deterministic reconstruction: restart B")) m_renderer->resetPathTracer("determinism test B");
    if (step(958, "capture after 15 frames")) requestTestImage(1);
    if (step(960, "deterministic reconstruction result")) {
        expect(m_testImages[0].valid() && m_testImages[0].rgb == m_testImages[1].rgb,
               "two restarts from the same view produce bit-identical reconstructed images");
        requestTestImage(2);
    }
    // Stability: consecutive frames of a still camera.
    if (step(962, "denoised stability")) requestTestImage(3);
    if (step(964, "raw samples view")) {
        m_settings.debugView = gfx::DebugView::DenoiseRaw;
    }
    if (step(966, "raw capture 1")) requestTestImage(4);
    if (step(968, "raw capture 2")) requestTestImage(5);
    if (step(970, "denoiser output stability")) {
        const double denoised = dbg::temporalChange(m_testImages[3], m_testImages[2]);
        const double raw = dbg::temporalChange(m_testImages[5], m_testImages[4]);
        expect(denoised >= 0.0 && denoised < 0.02, std::format("frame-to-frame change of the denoised image {:.4f}", denoised));
        expect(raw > 3.0 * denoised, std::format("raw samples change {:.4f} per frame, {:.0f}x the denoised image", raw,
                                                 raw / std::max(denoised, 1e-9)));
        m_settings.debugView = gfx::DebugView::Lit;
        // Reference determinism: two restarts accumulate the same 16 samples.
        m_settings.pathTracer.denoiser.spatial = false;
        m_settings.pathTracer.denoiser.temporal = false;
        m_settings.pathTracer.samplesPerFrame = 4;
        m_settings.pathTracer.maxSamples = 16;
        m_renderer->resetPathTracer("reference determinism A");
    }
    if (step(978, "reference capture A")) requestTestImage(0);
    if (step(980, "reference restart B")) m_renderer->resetPathTracer("reference determinism B");
    if (step(988, "reference capture B")) requestTestImage(1);
    if (step(990, "deterministic reference; light sampling strategies (64 samples each)")) {
        expect(m_testImages[0].valid() && m_testImages[0].rgb == m_testImages[1].rgb,
               "two restarts of the reference accumulation produce bit-identical images");
        m_settings.pathTracer.samplesPerFrame = 8;
        m_settings.pathTracer.maxSamples = 64;
        m_settings.pathTracer.lightSampling = gfx::LightSampling::Uniform;
        selectSceneCamera(1);
    }
    if (step(1000, "uniform point light sampling")) requestTestImage(0);
    if (step(1002, "power-weighted point light sampling")) m_settings.pathTracer.lightSampling = gfx::LightSampling::Power;
    if (step(1012, "power-weighted capture")) requestTestImage(1);
    if (step(1014, "with environment importance sampling (pipeline variant created on first use)"))
        m_settings.pathTracer.environmentNee = true;
    if (step(1024, "environment sampling capture")) requestTestImage(2);
    if (step(1026, "without emissive triangle sampling")) {
        m_settings.pathTracer.environmentNee = false;
        m_settings.pathTracer.emissiveNee = false;
    }
    if (step(1036, "no emissive sampling capture")) requestTestImage(3);
    if (step(1038, "light sampling strategies estimate the same image")) {
        const double u = dbg::meanLuminance(m_testImages[0]);
        const char* const names[4] = {"uniform", "power-weighted", "power + environment", "power, no emissive"};
        for (int i = 1; i < 4; ++i) {
            const double ratio = u > 0.0 ? dbg::meanLuminance(m_testImages[i]) / u : 0.0;
            expect(std::abs(ratio - 1.0) < 0.03,
                   std::format("{} vs uniform: mean luminance ratio {:.4f} (unbiased within noise)", names[i], ratio));
        }
        dbg::ImageMetrics noiseUniform, noisePower;
        // Same 64 samples per pixel; power-weighted selection should be the less noisy one: compare
        // both against their average as a common estimate of the image.
        dbg::HdrImage average = m_testImages[0];
        for (size_t i = 0; i < average.rgb.size(); ++i)
            average.rgb[i] = 0.5f * (m_testImages[0].rgb[i] + m_testImages[1].rgb[i]);
        dbg::compareImages(m_testImages[0], average, noiseUniform);
        dbg::compareImages(m_testImages[1], average, noisePower);
        LOG_INFO("selftest", "  info: deviation from the common mean: uniform PSNR {:.2f} dB, power-weighted {:.2f} dB",
                 noiseUniform.psnr, noisePower.psnr);
        // GPU memory.
        const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
        const gfx::GpuMemoryBreakdown breakdown = m_renderer->memoryBreakdown();
        expect(!memory.budgetAvailable || memory.usedBytes < memory.budgetBytes * 8 / 10,
               std::format("GPU memory {:.0f} MiB of {:.0f} MiB budget (path tracer + denoiser {:.0f} MiB)",
                           memory.usedBytes / 1048576.0, memory.budgetBytes / 1048576.0, breakdown.pathTracer / 1048576.0));
        m_settings.pathTracer = gfx::PathTracerSettings{};
    }
    // Denoiser views and the comparison mode.
    if (step(1042, "denoiser view: temporal accumulation")) m_settings.debugView = gfx::DebugView::DenoiseTemporal;
    if (step(1045, "denoiser view: variance")) m_settings.debugView = gfx::DebugView::DenoiseVariance;
    if (step(1048, "denoiser view: history length")) m_settings.debugView = gfx::DebugView::DenoiseHistory;
    if (step(1051, "denoiser view: motion vectors")) m_settings.debugView = gfx::DebugView::MotionVectors;
    if (step(1054, "raw | denoised comparison, Low quality, no TAA, temporal only")) {
        m_settings.debugView = gfx::DebugView::Lit;
        m_settings.pathTracer.denoiser.compare = true;
        gfx::applyDenoiserQuality(m_settings.pathTracer.denoiser, gfx::DenoiserQuality::Low);
    }
    if (step(1057, "screenshot of the comparison")) m_renderer->requestScreenshot(shots / "selftest_denoise_compare.png");
    if (step(1060, "no TAA, then temporal only")) {
        m_settings.pathTracer.denoiser.compare = false;
        m_settings.pathTracer.denoiser.taa = false;
    }
    if (step(1062, "temporal only")) m_settings.pathTracer.denoiser.spatial = false;
    if (step(1064, "spatial only")) {
        m_settings.pathTracer.denoiser.spatial = true;
        m_settings.pathTracer.denoiser.temporal = false;
    }
    if (step(1066, "Phase 4 settings round trip")) {
        const std::filesystem::path file = m_options.executableDirectory / "selftest_settings.ini";
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.pathTracer.denoiser.historyCap = 77;
        m_settings.pathTracer.denoiser.phiColor = 6.5f;
        m_settings.pathTracer.lightSampling = gfx::LightSampling::Uniform;
        m_settings.pathTracer.environmentNee = true;
        m_settings.pathTracer.denoiser.quality = gfx::DenoiserQuality::High;
        m_settings.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom;
        m_settings.pathTracer.denoiser.rrPreset = 5;
        m_settings.pathTracer.denoiser.specularSignal = true;
        m_settingsFile.save(file);
        m_settings.pathTracer = gfx::PathTracerSettings{};
        const bool loaded = m_settingsFile.load(file);
        const gfx::PathTracerSettings& pt = m_settings.pathTracer;
        expect(loaded && pt.denoiser.historyCap == 77 && pt.denoiser.phiColor == 6.5f &&
                   pt.lightSampling == gfx::LightSampling::Uniform && pt.environmentNee &&
                   pt.denoiser.quality == gfx::DenoiserQuality::High && pt.denoiser.backend == gfx::DenoiserBackend::Custom &&
                   pt.denoiser.rrPreset == 5 && pt.denoiser.specularSignal,
               std::format("denoiser (incl. backend, DLSS-RR preset) and light sampling settings persisted ({} settings)",
                           m_settingsFile.size()));
        std::error_code ec;
        std::filesystem::remove(file, ec);
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom;
    }
    if (step(1068, "screenshot of the reconstructed image")) m_renderer->requestScreenshot(shots / "selftest_denoised.png");
    if (step(1070, "back to rasterization")) m_settings.renderMode = gfx::RenderMode::Raster;
    if (step(1076, "rasterizer restored")) expect(!stats.pathTraced && stats.drawCalls > 0, "scene pass renders again");

    // --- DLSS Ray Reconstruction (Phase 6) -------------------------------------------------------
    const gfx::PathTracer& tracer = m_renderer->pathTracer();
    const bool rr = tracer.rayReconstructionAvailable();
    if (step(1080, "path tracing with DLSS Ray Reconstruction (default backend)")) {
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.debugView = gfx::DebugView::Lit;
        m_settings.pathTracer = gfx::PathTracerSettings{};
        if (!rr) LOG_INFO("selftest", "  info: DLSS-RR unavailable ({}): the custom denoiser runs instead", tracer.rayReconstructionStatus());
    }
    if (step(1090, "HDR readback of the DLSS-RR image")) m_renderer->requestHdrReadback();
    if (step(1092, "DLSS-RR active and its image sane")) {
        const dbg::HdrImage& image = m_renderer->hdrReadback();
        const double mean = image.valid() ? dbg::meanLuminance(image) : 0.0;
        expect(std::isfinite(mean) && mean > 1e-4, std::format("path-traced image after the backend switch is finite and lit (mean {:.4f})", mean));
        if (rr)
            expect(tracer.rayReconstructionActive() && m_renderer->gpuProfiler().averageMs("DLSS Ray Reconstruction") > 0.0f,
                   std::format("DLSS-RR evaluates every frame ({:.2f} ms)", m_renderer->gpuProfiler().averageMs("DLSS Ray Reconstruction")));
        else
            expect(!tracer.rayReconstructionActive() && tracer.reconstructing(), "custom denoiser stands in for unavailable DLSS-RR");
    }
    if (step(1094, "DLSS-RR preset E (feature recreated)")) m_settings.pathTracer.denoiser.rrPreset = 5;
    if (step(1100, "preset change")) expect(!rr || tracer.rayReconstructionActive(), "DLSS-RR still active after recreating the feature");
    if (step(1102, "custom-denoiser debug view under DLSS-RR")) m_settings.debugView = gfx::DebugView::DenoiseRaw;
    if (step(1106, "custom view check")) {
        expect(!tracer.rayReconstructionActive() && tracer.reconstructing(), "the custom denoiser's own views use the custom path");
        m_settings.debugView = gfx::DebugView::Lit;
    }
    if (step(1110, "back to DLSS-RR")) expect(!rr || tracer.rayReconstructionActive(), "lit view returns to DLSS-RR");
    if (step(1112, "custom backend selected")) m_settings.pathTracer.denoiser.backend = gfx::DenoiserBackend::Custom;
    if (step(1118, "custom backend check")) expect(!tracer.rayReconstructionActive() && tracer.reconstructing(), "custom backend runs when selected");
    if (step(1120, "back to rasterization")) m_settings.renderMode = gfx::RenderMode::Raster;
    // Volumetric lighting: every preset in both render modes, full resolution, off, and back on.
    gfx::VolumetricSettings& v = m_settings.volumetrics;
    for (int i = 0; i < 8; ++i)
        if (frame == 1126 + 6 * i) {
            m_settings.renderMode = i % 2 ? gfx::RenderMode::PathTraced : gfx::RenderMode::Raster;
            v.enabled = true;
            v.quality = static_cast<gfx::VolumetricQuality>(i / 2);
            LOG_INFO("selftest", "frame {}: volumetric lighting {}, {}", frame, gfx::volumetricQualityName(v.quality), i % 2 ? "path traced" : "rasterized");
        }
    if (step(1174, "volumetric lighting at full resolution, then a resize")) {
        v.quality = gfx::VolumetricQuality::Custom;
        v.resolutionDivisor = 1;
    }
    if (step(1180, "resize to 1600x900")) m_window.setSize(1600, 900);
    if (step(1190, "volumetric lighting off")) {
        m_selfTestVolumetricBytes = m_renderer->memoryBreakdown().renderTargets;
        v.enabled = false;
    }
    if (step(1200, "volumetric lighting off: check")) {
        const uint64_t now = m_renderer->memoryBreakdown().renderTargets;
        expect(now < m_selfTestVolumetricBytes, std::format("its images are freed: {:.1f} MiB less", (static_cast<double>(m_selfTestVolumetricBytes) - static_cast<double>(now)) / 1048576.0));
        v = gfx::VolumetricSettings{};
        m_settings.renderMode = gfx::RenderMode::Raster;
    }
}

// ---------------------------------------------------------------------------------------------
// Alpha-mask validation (--alpha-test): compares how rasterization, shadow maps, ray-traced
// shadows and the path tracer resolve alpha-masked surfaces in the loaded scene (made for
// assets/test_scenes/alpha_test, works with any scene).
// ---------------------------------------------------------------------------------------------
void Application::alphaTestStep(int frame) {
    if (frame == m_selfTestLastFrame) return;
    m_selfTestLastFrame = frame;
    collectTestImage(frame);
    const auto step = [frame](int at, const char* what) {
        if (frame != at) return false;
        LOG_INFO("alphatest", "frame {}: {}", frame, what);
        return true;
    };
    const auto expect = [](bool condition, const std::string& what) {
        if (condition)
            LOG_INFO("alphatest", "  ok: {}", what);
        else
            LOG_ERROR("alphatest", "  FAILED: {}", what);
    };
    if (step(2, "setup: camera 0, no FXAA, no overlay; raster albedo view")) {
        if (!m_renderer->rayTracingAvailable()) LOG_ERROR("alphatest", "hardware ray tracing is required");
        selectSceneCamera(0);
        m_settings.fxaa = false;
        m_overlay.mode = dbg::PerformanceOverlay::Mode::Off;
        m_devUi.setVisible(false);
        m_settings.renderMode = gfx::RenderMode::Raster;
        m_settings.debugView = gfx::DebugView::Albedo;
        const gfx::AccelerationStats& as = m_renderer->accelerationStats();
        LOG_INFO("alphatest", "  scene: {} geometries, {} non-opaque (alpha-tested, blended or light fixtures)",
                 as.geometryCount, as.nonOpaqueGeometryCount);
    }
    if (step(6, "capture raster albedo")) requestTestImage(0);
    if (step(8, "path tracer albedo (first hit through the any-hit shader), 64 samples")) {
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.pathTracer = gfx::PathTracerSettings{};
        m_settings.pathTracer.denoiser.spatial = false;
        m_settings.pathTracer.denoiser.temporal = false;
        m_settings.pathTracer.samplesPerFrame = 16;
        m_settings.pathTracer.maxSamples = 64;
    }
    if (step(16, "capture path traced albedo")) requestTestImage(1);
    if (step(18, "raster: shadow map visibility")) {
        m_settings.renderMode = gfx::RenderMode::Raster;
        m_settings.debugView = gfx::DebugView::ShadowFactor;
        m_settings.shadows.technique = gfx::ShadowTechnique::ShadowMaps;
        m_settings.sunAngularRadius = 0.0f;
    }
    if (step(24, "capture shadow map visibility")) {
        requestTestImage(2);
        m_renderer->requestScreenshot(m_options.executableDirectory / "screenshots" / "alphatest_shadowmaps.png");
    }
    if (step(26, "raster: ray-traced visibility (hard ray, alpha tested in the ray query)")) {
        m_settings.debugView = gfx::DebugView::RtShadow;
        m_settings.shadows.technique = gfx::ShadowTechnique::RayTraced;
    }
    if (step(32, "capture ray-traced visibility")) {
        requestTestImage(3);
        m_renderer->requestScreenshot(m_options.executableDirectory / "screenshots" / "alphatest_raytraced.png");
    }
    if (step(34, "path traced, lit, 256 samples")) {
        m_settings.debugView = gfx::DebugView::Lit;
        m_settings.renderMode = gfx::RenderMode::PathTraced;
        m_settings.pathTracer.maxSamples = 256;
    }
    if (step(44, "results")) {
        dbg::ImageMetrics albedo, shadow;
        const bool okAlbedo = dbg::compareImages(m_testImages[1], m_testImages[0], albedo);
        // Sun visibility is only comparable on surfaces that face the sun: on the wall and the panels
        // (lit from behind) the ray-traced view reports 0 (n.l <= 0) while a shadow map's depth
        // test passes. In the test scene the sunlit floor with the masked panels' shadows fills
        // the lower 40 % of the frame: compare there.
        const auto lowerPart = [](const dbg::HdrImage& image) {
            dbg::HdrImage crop;
            const uint32_t y0 = image.height * 6 / 10;
            crop.width = image.width;
            crop.height = image.height - y0;
            crop.rgb.assign(image.rgb.begin() + static_cast<size_t>(y0) * image.width * 3, image.rgb.end());
            return crop;
        };
        const bool okShadow = dbg::compareImages(lowerPart(m_testImages[3]), lowerPart(m_testImages[2]), shadow);
        LOG_INFO("alphatest", "ALPHA albedo raster vs path traced: PSNR {:.2f} dB, SSIM {:.4f}, mean ratio {:.4f}", albedo.psnr,
                 albedo.ssim, albedo.meanRatio);
        LOG_INFO("alphatest", "ALPHA sun visibility on the floor, shadow maps vs ray queries: PSNR {:.2f} dB, SSIM {:.4f}, mean ratio {:.4f}",
                 shadow.psnr, shadow.ssim, shadow.meanRatio);
        // Same cut-outs in both: what differs is anti-aliasing (64 jittered samples vs one) and
        // texture filtering at the alpha edges.
        expect(okAlbedo && albedo.ssim > 0.9 && std::abs(albedo.meanRatio - 1.0) < 0.03,
               "masked surfaces have the same shape in the rasterizer and the path tracer");
        // Shadow maps filter (PCF) and are biased; ray queries are exact: compare coverage.
        expect(okShadow && std::abs(shadow.meanRatio - 1.0) < 0.05 && shadow.ssim > 0.8,
               "masked casters shadow the same areas with shadow maps and with ray-traced shadows");
        m_renderer->requestScreenshot(m_options.executableDirectory / "screenshots" / "alphatest_pathtraced.png");
    }
}


// ---------------------------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------------------------

void Application::accumulateBenchmark() {
    const prof::CpuProfiler& cpu = prof::CpuProfiler::get();
    const prof::CpuFrame& frame = cpu.lastFrame();
    ++m_bench.frames;
    m_bench.frameMs += frame.frameMs;
    m_bench.frameSamples.push_back(frame.frameMs);
    for (const prof::CpuThreadFrame& thread : frame.threads)
        if (thread.name == "main") m_bench.cpuWorkMs += std::max(thread.totalMs - thread.idleMs, 0.0f);

    const prof::GpuProfiler& gpu = m_renderer->gpuProfiler();
    if (!gpu.results().empty()) {
        m_bench.gpuMs += gpu.frameMs();
        ++m_bench.gpuFrames;
        m_bench.gpuSamples.push_back(static_cast<float>(gpu.frameMs()));
        auto& framePasses = m_bench.gpuPassSamples.emplace_back();
        for (const prof::GpuScopeResult& result : gpu.results()) {
            auto& pass = m_bench.passes[result.name];
            pass.first += result.ms;
            ++pass.second;
            framePasses.emplace_back(result.name, static_cast<float>(result.ms));
        }
    }
}

void Application::logBenchmark() {
    if (m_bench.frames == 0) return;
    const gfx::RenderStats& stats = m_renderer->stats();
    const gfx::ShadowMaps& shadows = m_renderer->shadows();
    const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
    const gfx::GpuMemoryBreakdown breakdown = m_renderer->memoryBreakdown();
    const VkExtent2D extent = m_renderer->extent();
    const double frames = static_cast<double>(m_bench.frames);
    const double frameMs = m_bench.frameMs / frames;
    const auto mib = [](uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };

    const gfx::PathTracerSettings& pt = m_settings.pathTracer;
    LOG_INFO("bench", "BENCHMARK renderer: {}{}; shadow technique {}; parallax mapping {}",
             stats.pathTraced ? "path tracing" : "rasterization",
             stats.pathTraced ? std::format(" ({} spp per frame, {} bounces, sun NEE {}, MIS {}, Russian roulette from bounce {}, "
                                            "{} point lights, environment sampling {}, emissive sampling {}; {})",
                                            pt.samplesPerFrame, pt.maxBounces, pt.sunNee ? "on" : "off",
                                            pt.sunMis ? "on" : "off", pt.rouletteStartBounce,
                                            gfx::lightSamplingName(pt.lightSampling), pt.environmentNee ? "on" : "off",
                                            pt.emissiveNee ? "on" : "off",
                                            m_renderer->pathTracer().reconstructing()
                                                ? std::format("reconstruction: spatial {} ({} x {}), temporal {}, TAA {}, jitter {}",
                                                              pt.denoiser.spatial ? "on" : "off", pt.denoiser.iterations,
                                                              pt.denoiser.wideKernel ? "5x5" : "3x3",
                                                              pt.denoiser.temporal ? "on" : "off", pt.denoiser.taa ? "on" : "off",
                                                              pt.denoiser.jitter ? "on" : "off")
                                                : std::format("reference accumulation, {} samples", stats.pathTracerSamples))
                              : std::string(),
             stats.pathTraced ? "n/a"
             : stats.rayTracedShadows && stats.shadowMapsRendered ? "shadow maps + ray traced (comparison)"
             : stats.rayTracedShadows
                 ? (m_settings.shadows.rtSoft ? std::format("ray traced, {} rays, sun radius {:.2f} deg",
                                                            m_settings.shadows.rtSoftRays, m_settings.sunAngularRadius)
                                              : std::string("ray traced, 1 hard ray"))
             : stats.shadowMapsRendered ? "shadow maps"
                                        : "off",
             stats.parallaxMapping ? std::format("on ({}-{} layers, self-shadowing {}, {} materials)",
                                                 m_settings.parallax.minLayers, m_settings.parallax.maxLayers,
                                                 m_settings.parallax.selfShadow ? "on" : "off",
                                                 m_renderer->gpuScene().heightMappedMaterialCount)
                                   : std::string("off"));
    if (m_renderer->rayTracingAvailable()) {
        const gfx::AccelerationStats& as = m_renderer->accelerationStats();
        LOG_INFO("bench", "BENCHMARK acceleration structures: {} BLAS / {} geometries / {:.2f}M triangles, {} TLAS instances; "
                 "BLAS {:.1f} MiB (uncompacted {:.1f}), TLAS {:.2f} MiB; build GPU ms: BLAS {:.2f}, compaction {:.2f}, "
                 "TLAS {:.3f}; wall {:.1f} ms",
                 as.blasCount, as.geometryCount, as.blasTriangles / 1e6, as.instanceCount, mib(as.blasBytes),
                 mib(as.blasBytesUncompacted), mib(as.tlasBytes), as.blasBuildGpuMs, as.compactionGpuMs, as.tlasBuildGpuMs,
                 as.totalCpuMs);
    }
    LOG_INFO("bench", "BENCHMARK config: {}x{}, {}, textures {} {}, shading {}, shadows {}, FXAA {}, environment {}, "
             "sky {}, debug view {}",
             extent.width, extent.height, gfx::presentModeName(m_renderer->swapchain().presentMode),
             m_maxTextureSize ? std::to_string(m_maxTextureSize) : std::string("source"),
             m_compressTextures ? "BC7/BC5" : "RGBA8", shadingModelName(m_settings.shadingModel),
             stats.shadowMapsRendered ? std::format("{}x{} px, {} cascades, PCF radius {}", shadows.resolution(),
                                                      shadows.resolution(), shadows.cascadeCount(),
                                                      m_settings.shadows.pcfRadius)
                                        : std::string("off"),
             m_settings.fxaa && !stats.pathTraced ? "on" : "off",
             m_settings.environmentLighting && m_renderer->environment().loaded() ? "on" : "off",
             m_settings.showSky && m_renderer->environment().loaded() ? "on" : "off",
             gfx::debugViewName(m_settings.debugView));
    LOG_INFO("bench", "BENCHMARK result: {} frames, frame {:.3f} ms ({:.0f} fps), CPU work {:.3f} ms, GPU {:.3f} ms; "
             "scene {} draws / {:.2f}M tris, shadows {} draws / {:.2f}M tris",
             m_bench.frames, frameMs, frameMs > 0.0 ? 1000.0 / frameMs : 0.0, m_bench.cpuWorkMs / frames,
             m_bench.gpuFrames ? m_bench.gpuMs / m_bench.gpuFrames : 0.0, stats.drawCalls, stats.triangles / 1e6,
             stats.shadowDrawCalls, stats.shadowTriangles / 1e6);
    std::string passes;
    for (const auto& [name, sum] : m_bench.passes)
        passes += std::format("{}={:.3f} ", name, sum.first / std::max(sum.second, 1u));
    LOG_INFO("bench", "BENCHMARK GPU passes (ms): {}", passes);
    // Distribution of frame times: percentiles and the 1 % low (average fps of the slowest 1 % of
    // frames), for the CPU-side frame time (what the user sees) and the GPU time.
    const auto distribution = [](std::vector<float> samples) {
        if (samples.empty()) return std::string("n/a");
        std::sort(samples.begin(), samples.end());
        const auto pct = [&](double p) {
            const size_t i = std::min(samples.size() - 1, static_cast<size_t>(p * static_cast<double>(samples.size() - 1) + 0.5));
            return samples[i];
        };
        const size_t worst = std::max<size_t>(1, samples.size() / 100);
        double worstSum = 0.0;
        for (size_t i = samples.size() - worst; i < samples.size(); ++i) worstSum += samples[i];
        const double worstMs = worstSum / static_cast<double>(worst);
        return std::format("p50 {:.2f} p90 {:.2f} p95 {:.2f} p99 {:.2f} max {:.2f} ms, 1% low {:.1f} fps", pct(0.5), pct(0.9),
                           pct(0.95), pct(0.99), samples.back(), worstMs > 0.0 ? 1000.0 / worstMs : 0.0);
    };
    LOG_INFO("bench", "BENCHMARK frame time distribution: {}", distribution(m_bench.frameSamples));
    LOG_INFO("bench", "BENCHMARK GPU time distribution: {}", distribution(m_bench.gpuSamples));
    // Hitches: measured frames whose GPU time exceeds the median by 30 % (index within the
    // measured window), to tell periodic spikes from one-off ones.
    if (!m_bench.gpuSamples.empty()) {
        std::vector<float> sorted = m_bench.gpuSamples;
        std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        const float median = sorted[sorted.size() / 2];
        std::string spikes;
        uint32_t count = 0;
        for (size_t i = 0; i < m_bench.gpuSamples.size(); ++i) {
            if (m_bench.gpuSamples[i] <= median * 1.3f) continue;
            if (++count <= 24) spikes += std::format("{}{}:{:.2f}", spikes.empty() ? "" : " ", i, m_bench.gpuSamples[i]);
        }
        LOG_INFO("bench", "BENCHMARK GPU hitches (> 1.3 x median {:.2f} ms): {} of {} frames{}{}", median, count,
                 m_bench.gpuSamples.size(), count ? " - frame:ms " : "", spikes);
        // Which passes grew on the hitch frames: mean pass time over hitch frames against the
        // pass's mean over the run, largest increases first.
        if (count > 0 && m_bench.gpuPassSamples.size() == m_bench.gpuSamples.size()) {
            std::map<std::string, std::pair<double, uint32_t>> hitchPasses;
            for (size_t i = 0; i < m_bench.gpuSamples.size(); ++i) {
                if (m_bench.gpuSamples[i] <= median * 1.3f) continue;
                for (const auto& [name, ms] : m_bench.gpuPassSamples[i]) {
                    auto& entry = hitchPasses[name];
                    entry.first += ms;
                    ++entry.second;
                }
            }
            std::vector<std::pair<double, std::string>> growth;
            for (const auto& [name, entry] : hitchPasses) {
                const auto it = m_bench.passes.find(name);
                if (it == m_bench.passes.end() || it->second.second == 0) continue;
                const double runMean = it->second.first / it->second.second;
                growth.emplace_back(entry.first / entry.second - runMean, name);
            }
            std::sort(growth.begin(), growth.end(), std::greater<>());
            std::string text;
            for (size_t i = 0; i < std::min<size_t>(growth.size(), 6); ++i)
                text += std::format("{}{} {:+.2f}", i ? ", " : "", growth[i].second, growth[i].first);
            LOG_INFO("bench", "BENCHMARK hitch passes (ms above run mean): {}", text);
        }
    }
    LOG_INFO("bench", "BENCHMARK memory: process {:.0f} MiB of {:.0f} MiB budget, renderer {:.0f} MiB (textures {:.0f}, "
             "geometry {:.0f}, shadow maps {:.0f}, environment {:.0f}, render targets {:.0f}, acceleration structures "
             "{:.0f}, path tracer {:.0f}, fire {:.0f})",
             mib(memory.usedBytes), mib(memory.budgetBytes), mib(memory.allocatedBytes), mib(breakdown.textures),
             mib(breakdown.geometry), mib(breakdown.shadowMaps), mib(breakdown.environment),
             mib(breakdown.renderTargets), mib(breakdown.accelerationStructures), mib(breakdown.pathTracer),
             mib(breakdown.fire));
    if (const gfx::DenoiserStats& ds = m_renderer->pathTracer().denoiserStats(); ds.valid && stats.pathTraced)
        LOG_INFO("bench", "BENCHMARK denoiser: history reused for {:.2f} % of surface pixels, mean history {:.1f} frames",
                 100.0 * ds.reusedPixels / ds.surfacePixels, ds.meanHistory);
    LOG_INFO("bench", "BENCHMARK startup: total {:.2f} s, scene load {:.2f} s, GPU upload {:.2f} s, environment {:.2f} s",
             m_startupSeconds, m_sceneLoadSeconds, m_sceneUploadSeconds, m_environmentSeconds);
}

// ---------------------------------------------------------------------------------------------
// Image comparison (automated runs)
// ---------------------------------------------------------------------------------------------

void Application::onHdrReadback(bool stabilityFrame, bool lastFrame) {
    const dbg::HdrImage& image = m_renderer->hdrReadback();
    if (stabilityFrame) {
        if (m_stabilityPrevious.valid()) {
            const double change = dbg::temporalChange(image, m_stabilityPrevious);
            m_stabilitySum += change;
            m_stabilityMax = std::max(m_stabilityMax, change);
            ++m_stabilityCount;
        }
        m_stabilityPrevious = image;
    }
    if (!lastFrame) return;
    if (const gfx::DenoiserStats& ds = m_renderer->pathTracer().denoiserStats(); ds.valid && m_renderer->stats().pathTraced)
        LOG_INFO("metrics", "DENOISER history reused for {:.2f} % of {} surface pixels, mean history {:.1f} frames",
                 100.0 * ds.reusedPixels / ds.surfacePixels, ds.surfacePixels, ds.meanHistory);
    if (m_stabilityCount > 0)
        LOG_INFO("metrics", "STABILITY {} frame pairs: mean relative luminance change {:.5f}, max {:.5f}", m_stabilityCount,
                 m_stabilitySum / m_stabilityCount, m_stabilityMax);
    if (!m_options.hdrCapturePath.empty()) {
        if (dbg::writePfm(m_options.hdrCapturePath, image))
            LOG_INFO("metrics", "HDR image written: '{}' ({}x{})", m_options.hdrCapturePath.string(), image.width, image.height);
        else
            LOG_ERROR("metrics", "Could not write '{}'", m_options.hdrCapturePath.string());
    }
    if (!m_options.hdrReferencePath.empty()) {
        dbg::HdrImage reference;
        dbg::ImageMetrics metrics;
        if (!dbg::readPfm(m_options.hdrReferencePath, reference))
            LOG_ERROR("metrics", "Could not read reference '{}'", m_options.hdrReferencePath.string());
        else if (!dbg::compareImages(image, reference, metrics))
            LOG_ERROR("metrics", "Reference '{}' is {}x{}, the frame {}x{}", m_options.hdrReferencePath.string(),
                      reference.width, reference.height, image.width, image.height);
        else
            LOG_INFO("metrics", "METRICS vs '{}': relMSE {:.5f}, RMSE {:.3f} (8-bit, tone mapped), PSNR {:.2f} dB, SSIM {:.4f}, "
                     "mean luminance ratio {:.4f}",
                     m_options.hdrReferencePath.filename().string(), metrics.relMse, metrics.rmse8, metrics.psnr,
                     metrics.ssim, metrics.meanRatio);
    }
}

// ---------------------------------------------------------------------------------------------
// Main loop
// ---------------------------------------------------------------------------------------------

void Application::updateTitle(float dt) {
    m_titleTimer += dt;
    ++m_titleFrames;
    if (m_titleTimer < 0.5f) return;
    const float fps = static_cast<float>(m_titleFrames) / m_titleTimer;
    m_window.setTitle(std::format("Sponza Renderer - {:.0f} fps ({:.2f} ms) - {}", fps, 1000.0f / fps,
                                  m_context.deviceName));
    m_titleTimer = 0.0f;
    m_titleFrames = 0;
}

int Application::run() {
    if (m_options.validateBrdf) return runBrdfValidation() ? 0 : 4;

    Clock::time_point last = Clock::now();
    int renderedFrames = 0;
    prof::CpuProfiler& profiler = prof::CpuProfiler::get();
    dbg::DebugDraw& debugDraw = dbg::debugDraw();
    const gfx::UiRecorder uiRecorder = [this](VkCommandBuffer cmd) { m_devUi.record(cmd); };
    const gfx::UiRecorder noUi;

    while (!m_window.shouldClose()) {
        if (m_window.minimized()) {
            {
                core::WatchdogPause pause; // waiting for the window to be restored is not a hang
                core::watchdogStage("minimized: waiting for window events");
                m_window.waitEvents();
            }
            processWindowEvents();
            last = Clock::now();
            if (m_options.selfTest && ++m_minimizedWaits >= 3) {
                LOG_INFO("selftest", "restoring minimized window");
                m_window.restore();
            }
            continue;
        }

        bool finished = false;
        {
            CPU_PROFILE_SCOPE("Frame");
            {
                CPU_PROFILE_SCOPE("Poll Events");
                core::watchdogStage("poll window events");
                m_window.pollEvents();
                processWindowEvents();
            }
            core::watchdogStage("update (camera, weather, audio, UI)");

            const Clock::time_point now = Clock::now();
            const float dt = std::min(std::chrono::duration<float>(now - last).count(), 0.1f);
            last = now;

            if (!m_pendingScene.empty()) {
                switchScene(m_pendingScene);
                m_pendingScene.clear();
                last = Clock::now(); // the load is not frame time
            }

            const VkExtent2D extent = m_renderer->extent();
            gfx::RenderView view;
            {
                CPU_PROFILE_SCOPE("Update");
                if (m_options.exploreTest) exploreTestStep(renderedFrames);
                if (m_options.ptAudit) ptAuditStep(renderedFrames);
                if (m_options.glassTest) glassTestStep(renderedFrames);
                if (m_options.historyTest) historyTestStep(renderedFrames);
                if (!m_options.qualityPath.empty()) qualityBenchStep(renderedFrames);
                handleInput(dt);
                {
                    CPU_PROFILE_SCOPE("Weather");
                    updateWeather(m_options.exploreTest ? 1.0f / 60.0f : dt);
                }
                updateFire(dt);
                // Scripted camera motion (repeatable temporal reconstruction tests and benchmarks).
                if (m_options.cameraPanPerFrame != 0.0f) m_camera.yaw += m_options.cameraPanPerFrame;
                if (m_options.cameraDollyPerFrame != 0.0f)
                    m_camera.position += m_camera.forward() * m_options.cameraDollyPerFrame;
                {
                    CPU_PROFILE_SCOPE("Audio");
                    updateAudio(m_options.exploreTest ? 1.0f / 60.0f : dt);
                }
                view.aspect = static_cast<float>(extent.width) / static_cast<float>(std::max(extent.height, 1u));
                view.view = m_camera.view();
                view.projection = m_camera.projection(view.aspect);
                view.position = m_camera.position;
                view.fovY = m_camera.fovY;
                view.nearZ = m_camera.nearZ;
                view.farZ = m_camera.farZ;
                m_settings.cullingViewProjection = m_cullingFrozen ? &m_frozenViewProjection : nullptr;
            }

            {
                CPU_PROFILE_SCOPE("Build Debug Draw");
                debugDraw.beginFrame(view.projection * view.view,
                                     glm::vec2(static_cast<float>(extent.width), static_cast<float>(extent.height)), dt);
                if (m_options.selfTest) selfTestStep(renderedFrames);
                updateDustVolumes();
                if (m_options.alphaTest) alphaTestStep(renderedFrames);
                if (!m_options.measure.empty() && !m_measureStarted && renderedFrames >= 90) {
                    m_measureStarted = true;
                    startExperiment(m_options.measure == "pom" ? Experiment::Parallax : Experiment::Shadows, 40, 300);
                }
                updateExperiment();
                drawSceneDebug();
                buildOverlay();
            }

            // The developer UI costs nothing while hidden: no ImGui frame, no pass.
            const bool ui = m_devUi.visible();
            if (ui) {
                CPU_PROFILE_SCOPE("Build Developer UI");
                m_devUi.beginFrame();
                buildDevUi();
                m_devUi.endFrame();
            }

            // Automated runs: capture the final frame.
            const bool lastTestFrame = m_options.exitAfterFrames > 0 && renderedFrames + 1 >= m_options.exitAfterFrames;
            if (lastTestFrame && !m_options.screenshotPath.empty() && !m_renderer->screenshotPending())
                m_renderer->requestScreenshot(m_options.screenshotPath);
            // Image comparison / stability measurement: HDR readbacks of the final frames.
            const int framesLeft = m_options.exitAfterFrames - renderedFrames;
            const bool stabilityFrame = m_options.stabilityFrames > 0 && m_options.exitAfterFrames > 0 &&
                                        framesLeft <= m_options.stabilityFrames + 1;
            if ((lastTestFrame && (!m_options.hdrCapturePath.empty() || !m_options.hdrReferencePath.empty())) || stabilityFrame)
                m_renderer->requestHdrReadback();
            const uint64_t readbackBefore = m_renderer->hdrReadbackFrame();

            // A debug view the active renderer cannot produce renders "lit" (and says so in the
            // overlay) instead of pretending to show it.
            const bool pathTracedNow = m_settings.renderMode == gfx::RenderMode::PathTraced && m_renderer->rayTracingAvailable();
            const gfx::RenderSettings* frameSettings = &m_settings;
            gfx::RenderSettings fallbackSettings;
            if (!gfx::debugViewSupported(m_settings.debugView, pathTracedNow)) {
                fallbackSettings = m_settings;
                fallbackSettings.debugView = gfx::DebugView::Lit;
                frameSettings = &fallbackSettings;
            }
            const Clock::time_point renderStart = Clock::now();
            const bool rendered = m_renderer->renderFrame(view, *frameSettings, &debugDraw, ui ? uiRecorder : noUi);
            const double renderSeconds = std::chrono::duration<double>(Clock::now() - renderStart).count();
            core::watchdogStage("after render (trail, readbacks, frame limiter)");
            if (rendered) {
                if (!m_options.qualityPath.empty()) qualityBenchAfterFrame(renderedFrames);
                ++renderedFrames;
                guardGpuOverload(renderSeconds);
            }
            writeTrail(renderedFrames, renderSeconds);
            core::watchdogHeartbeat();
            if (m_renderer->hdrReadbackFrame() != readbackBefore) onHdrReadback(stabilityFrame, lastTestFrame);
            updateTitle(dt);

            // Frame limiter (GPU safety): without vsync the GPU would otherwise run flat out at
            // hundreds of frames per second (power spikes). Off for measurement runs.
            {
                const bool measuring = m_options.benchmark || m_options.selfTest || !m_options.measure.empty() ||
                                       !m_options.qualityPath.empty();
                const float cap = m_options.fpsCap >= 0.0f ? m_options.fpsCap : (measuring ? 0.0f : 240.0f);
                if (cap > 0.0f && !m_renderer->vsync()) {
                    const double frameSeconds = 1.0 / static_cast<double>(cap);
                    const double nowSeconds = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
                    double wait = m_lastFrameEnd + frameSeconds - nowSeconds;
                    if (wait > 0.0 && wait < 0.1) {
                        CPU_PROFILE_IDLE_SCOPE("Frame Limiter");
                        if (wait > 0.002) std::this_thread::sleep_for(std::chrono::duration<double>(wait - 0.0015));
                        while (std::chrono::duration<double>(Clock::now().time_since_epoch()).count() < m_lastFrameEnd + frameSeconds)
                            std::this_thread::yield();
                    }
                    m_lastFrameEnd = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
                } else {
                    m_lastFrameEnd = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
                }
            }

            finished = m_options.exitAfterFrames > 0 && renderedFrames >= m_options.exitAfterFrames;
            if (m_measureStarted && m_experiment.kind == Experiment::None) finished = true;
        }
        profiler.endFrame();

        // CPU work history for the developer UI graph.
        for (const prof::CpuThreadFrame& thread : profiler.lastFrame().threads) {
            if (thread.name != "main") continue;
            m_cpuWorkHistory[m_cpuWorkHead] = std::max(thread.totalMs - thread.idleMs, 0.0f);
            m_cpuWorkHead = (m_cpuWorkHead + 1) % m_cpuWorkHistory.size();
        }
        if (m_options.benchmark && renderedFrames > m_options.benchmarkWarmupFrames) accumulateBenchmark();
        if (finished) break;
    }

    const gfx::RenderStats& stats = m_renderer->stats();
    LOG_INFO("app", "Exiting after {} frames. Last frame: {} draw calls, {} triangles, {}/{} draws visible, {} shadow "
             "draw calls",
             renderedFrames, stats.drawCalls, stats.triangles, stats.visibleDraws, stats.totalDraws,
             stats.shadowDrawCalls);
    if (m_options.exitAfterFrames > 0) {
        // Automated runs leave the final timing breakdown in the log.
        LOG_INFO("app", "Frame time: avg {:.3f} ms, min {:.3f} ms, max {:.3f} ms ({:.1f} fps)",
                 profiler.averageFrameMs(), profiler.minFrameMs(), profiler.maxFrameMs(), profiler.fps());
        profiler.dumpToLog("last frame");
        m_renderer->gpuProfiler().dumpToLog("last collected frame");
        const gfx::GpuMemoryStats memory = m_context.queryMemoryStats();
        LOG_INFO("app", "GPU memory: {:.0f} MiB used of {:.0f} MiB budget, {:.0f} MiB allocated by the renderer",
                 memory.usedBytes / 1048576.0, memory.budgetBytes / 1048576.0, memory.allocatedBytes / 1048576.0);
    }
    if (m_options.benchmark) logBenchmark();
    logAudioLevels();
    writeAudioCapture();

    const uint32_t validationErrors = m_context.validationErrors.load();
    const uint32_t validationWarnings = m_context.validationWarnings.load();
    if (m_context.validationEnabled)
        LOG_INFO("app", "Vulkan validation: {} errors, {} warnings", validationErrors, validationWarnings);
    // Automated runs fail on validation errors (2) or, for the self-test, on logged errors (3)
    // so scripts can detect regressions.
    if (m_options.exitAfterFrames > 0 && validationErrors > 0) return 2;
    if ((m_options.selfTest || m_options.alphaTest) && logErrorCount() > 0) return 3;
    if (m_options.glassTest) return m_glassFailures > 0 || !m_glassDone ? 7 : (validationErrors > 0 ? 2 : 0);
    if (m_options.ptAudit) return m_audit.failures > 0 || !m_audit.done ? 6 : (validationErrors > 0 ? 2 : 0);
    if (m_options.exploreTest) {
        LOG_INFO("explore", "Exploration test: {} checks, {} failed", m_exploreTest.checks, m_exploreTest.failures);
        if (m_exploreTest.failures > 0 || m_exploreTest.checks == 0) return 5;
        if (logErrorCount() > 0) return 3;
    }
    return 0;
}

} // namespace core
