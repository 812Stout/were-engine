// Application: owns the window, Vulkan context, renderer, scene and camera and runs the loop.
#pragma once

#include "audio/audio_engine.h"
#include "audio/environment_audio.h"
#include "audio/weather_audio.h"
#include "weather/weather_system.h"
#include "camera/free_camera.h"
#include "core/settings_file.h"
#include "core/window.h"
#include "debug/debug_font.h"
#include "debug/dev_ui.h"
#include "debug/performance_overlay.h"
#include "explore/character_controller.h"
#include "explore/collision_world.h"
#include "renderer/renderer.h"
#include "renderer/vulkan_context.h"
#include "scene/material_overrides.h"
#include "scene/texture_processing.h"

#include <array>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace core {

struct AppOptions {
    std::filesystem::path executableDirectory;
    std::filesystem::path scenePath;
    std::filesystem::path cacheDirectory;
    int width = 1600;
    int height = 900;
    bool useTextureCache = true;
    bool validation = SPZ_DEV_BUILD != 0;
    bool validationSync = false;        // --validation-sync: synchronization validation (implies --validation)
    bool gpuDiagnostics = false;        // opt-in frame/NGX trace and finer GPU markers; no rendering changes
    bool validationGpuAssisted = false; // --validation-gpu: GPU-assisted validation (implies --validation)
    int gpuIndex = -1;
    int cameraIndex = -1;                  // glTF camera to start from, -1 = default view
    // Explicit start view (applied after cameraIndex): eye position and a point to look at.
    std::optional<std::array<float, 6>> cameraLookAt;
    std::filesystem::path hdrCapturePath;    // write the last frame's HDR image (PFM)
    std::filesystem::path hdrReferencePath;  // compare the last frame's HDR image against this PFM
    int stabilityFrames = 0;                 // measure frame-to-frame change over the last N frames
    float cameraYawOffset = 0.0f;     // radians added to the start camera's yaw
    float cameraPanPerFrame = 0.0f;   // radians of yaw added every frame (scripted motion)
    float cameraDollyPerFrame = 0.0f; // metres moved forward every frame
    int exitAfterFrames = -1;              // > 0: run that many frames and exit (automated tests)
    std::filesystem::path screenshotPath;  // written on the last frame of an automated run
    // Scripted run that exercises resize, minimize, vsync and every debug toggle, then exits.
    bool selfTest = false;
    bool alphaTest = false;   // --alpha-test: scripted raster / ray tracing alpha-mask comparison
    // Fixed-length run that logs averaged CPU/GPU timings ("BENCHMARK" lines) at the end.
    bool benchmark = false;
    int benchmarkWarmupFrames = 120;
    // Run the GPU validation of shaders/pbr_brdf.glsl and exit (code 0 = passed, 4 = failed).
    bool validateBrdf = false;

    // HDR environment: empty = look for a .hdr next to the scene; "off" disables it.
    std::filesystem::path environmentPath;
    bool environmentDisabled = false;

    // Settings file. Loaded and saved only in interactive runs (not self-test, benchmark or
    // --frames) so automated results do not depend on what was last clicked.
    std::filesystem::path settingsPath;    // empty = <exe dir>/sponza_settings.ini
    bool useSettingsFile = true;
    bool showUi = false;

    // Values given on the command line win over the settings file.
    std::optional<uint32_t> maxTextureSize; // 0 = source resolution
    std::optional<bool> compressTextures;
    std::optional<bool> vsync;
    std::optional<int> overlayMode;         // 0 = off, 1 = compact, 2 = full
    std::optional<bool> debugDraw;
    std::vector<std::function<void(gfx::RenderSettings&)>> renderOverrides;

    // Hardware ray tracing (ray-traced shadows, path tracing). false = never enable the extensions.
    bool rayTracing = true;
    bool invocationReorder = true; // --no-ser turns shader execution reordering off
    // Ray tracing compile guard (renderer/rt_compile_guard.h).
    bool rtProbe = true;                     // --no-rt-probe: compile unverified configurations in-process
    bool rtCompatReset = false;              // --rt-compat-reset: forget recorded compile results
    bool inferTransmission = true;           // --glass off: FBX glass / bottles stay opaque (A/B diagnostics)
    std::filesystem::path rtProbeResult;     // --rt-probe <file>: this process is the compile check child
    std::filesystem::path executablePath;    // for starting the compile check child

    // Parallax occlusion mapping inputs. None of these touch the scene's files.
    std::vector<std::string> heightMaps;        // "material=image[,scale]" assignments
    std::filesystem::path heightMapList;        // sidecar file with assignments; empty = <exe dir>/height_maps.txt if present
    std::optional<std::string> pomTestMaterial; // material that becomes the procedural test material, "off" = none

    // Run a timing experiment after a warm-up, log "MEASURE" lines and exit: "shadows" or "pom".
    std::string measure;

    // First-person exploration and scene audio.
    bool exploreAtStart = false;             // --explore: start in exploration mode
    bool audioEnabled = true;                // --no-audio: no audio device, no decoding
    std::filesystem::path audioDirectory;    // empty = assets/audio next to the exe or in the source tree
    bool exploreTest = false;                // --explore-test: scripted movement / audio checks, then exit
    // Weather (Phase 7).
    std::string weatherPreset;               // --weather <preset id>: enable weather with this preset
    std::filesystem::path weatherFile;       // --weather-file <file>: enable weather with a saved preset
    float weatherTime = -1.0f;               // --weather-time <hours>: time of day (sun from the clock)
    bool weatherFreeze = false;              // --weather-freeze: no weather animation (reference renders)
    std::string weatherDebug;                // --weather-debug <view>: weather diagnostic view (gfx::weatherDebugViewName)
    // Volumetric fire.
    std::string fireSpec;                    // --fire <file.fire | preset | off>
    std::filesystem::path fireVdb;           // --fire-vdb <file or folder>: play this sequence
    bool fireVdbYUp = false;                 // --fire-vdb-y-up: the sequence is Y up (Houdini) instead of Z up (Blender)
    std::optional<std::array<float, 3>> fireAt; // --fire-at x y z: position of the last of those emitters
    std::string fireQuality;                 // --fire-quality <low|medium|high|ultra|cinematic>
    bool fireFreeze = false;                 // --fire-freeze [n]: burn for n frames, then hold still (reference renders)
    int fireWarmupFrames = 240;
    std::filesystem::path fireBakeDirectory; // --fire-bake <folder>: write the simulation as a VDB sequence
    std::string skyQuality;                  // --sky-quality <low|medium|high|ultra|reference>
    float fpsCap = -1.0f;                    // --fps-cap <fps>: CPU frame limiter (0 = off; default 240 without vsync)
    std::filesystem::path switchScenePath;   // --switch-scene: scene the exploration test switches to
    std::filesystem::path audioCapturePath;  // --audio-capture: mix offline in lockstep, write the result (WAV)
    bool ptAudit = false;                    // --pt-audit: every developer control against the path-traced image
    std::string lookAtMaterial;              // --look-at-material: start looking at an instance of this material
    bool historyTest = false;                // --history-test: G-buffer history resets on scripted events
    bool glassTest = false;                  // --glass-test: measured transmission on assets/test_scenes/glass_test
    int lookAtMaterialIndex = 0;             // ... the n-th instance
    // Reproducible image-quality benchmark (Phase 6): a scripted camera path relative to the
    // start view; either render high-sample references at its checkpoints or evaluate the
    // real-time output against them (PSNR / SSIM / detail / temporal error / flicker / GPU time).
    std::filesystem::path qualityPath;       // --quality-path <file>
    std::filesystem::path qualityDir;        // --quality-dir <dir>: references and results
    bool qualityReference = false;           // --quality-reference: render the references
    int qualityReferenceSpp = 2048;          // --quality-ref-spp
    std::string qualityLabel = "run";        // --quality-label: name of this configuration in the results
    bool qualitySaveHdr = false;             // --quality-save-hdr: also write the checkpoint outputs (PFM, exposure applied)
    int qualityCaptureFrom = -1;             // --quality-capture <from> <to>: every frame of the range as JPEG
    int qualityCaptureTo = -1;
};

class Application {
public:
    explicit Application(const AppOptions& options);
    ~Application();

    // Returns the process exit code.
    int run();

private:
    void registerSettings();
    void updateDustVolumes();
    bool settingsFileEnabled() const;
    void loadSettings();
    void saveSettings();
    void resetSettings();

    void handleInput(float dt);
    void selectSceneCamera(int index);
    void updateTitle(float dt);
    void drawSceneDebug();
    void buildOverlay();
    void buildDevUi();
    void selfTestStep(int frame);
    void selfTestPhase4(int frame);
    void alphaTestStep(int frame);
    // Self-test HDR captures: request in one step, collect in the next.
    void requestTestImage(int slot);
    bool collectTestImage(int frame);
    void accumulateBenchmark();
    void logBenchmark();
    void setShadingModel(gfx::ShadingModel model);
    bool runBrdfValidation();
    void freezeCulling(bool frozen);
    std::filesystem::path findEnvironment() const;
    scene::TextureLoadOptions textureOptions() const;
    // Rebuilds and re-uploads all textures with the current size/compression settings.
    void reloadTextures();
    // Re-applies height map assignments and the test material to the CPU scene (no upload).
    void applyMaterialOverrides();
    void onHdrReadback(bool stabilityFrame, bool lastFrame);
    int findMaterial(const std::string& name) const;

    // A/B GPU timing: renders the same view with a feature switched between its variants and
    // averages the measured GPU times of each, then restores the settings.
    enum class Experiment { None, Shadows, Parallax };
    void startExperiment(Experiment kind, int settleFrames, int measureFrames);
    void updateExperiment();
    void logExperiment(Experiment kind) const;

    // --- devui panels (application_ui.cpp) ------------------------------------------------
    void uiRendering();
    void uiLighting();
    void uiShadows();
    void uiTextures();
    void uiDebugVisualization();
    void uiProfiling();
    void uiRayTracing();
    void uiParallax();
    void uiExploration();
    void uiWeather();
    void uiFire();
    // Volumetric fire (application_fire.cpp).
    void initFire();
    void loadSceneFires();
    void updateFire(float dt);
    void bakeFireFrame();
    glm::vec3 fireSpawnPoint() const;
    std::filesystem::path fireConfigFile() const;
    // Weather (application_weather.cpp).
    void initWeather();
    void prepareWeatherForScene();
    void updateWeather(float dt);
    std::filesystem::path weatherConfigFile(const char* suffix) const;
    std::filesystem::path weatherPresetDirectory() const;

    // --- exploration, audio, scene switching (application_explore.cpp) ----------------------
    void discoverScenes();
    void initAudio();
    // Collision world and scene audio for the loaded scene (needs its CPU geometry).
    void prepareSceneSystems();
    float estimateWorldScale() const;
    explore::ControllerSettings effectiveController() const; // m_controller in scene units
    void releaseCpuSceneData();
    void resetDefaultView();
    bool findSpawnPoint(glm::vec3& feet, float& yaw) const;
    bool lookAtMaterial(const std::string& name, int which);
    void setExploration(bool enabled);
    bool spawnPlayerAtCamera();
    void updateExploration(float dt, bool keyboard);
    void updateAudio(float dt);
    bool switchScene(const std::filesystem::path& path);
    std::filesystem::path findAudioDirectory() const;
    std::filesystem::path audioConfigFile(const char* suffix) const;
    void exploreTestStep(int frame);
    void exploreCheck(const char* name, bool passed, const std::string& detail);
    void writeAudioCapture();
    void buildAuditItems();
    void ptAuditStep(int frame);
    void glassTestStep(int frame);
    void historyTestStep(int frame);
    bool loadQualityPath(const std::filesystem::path& path);
    void qualityBenchStep(int frame);
    void qualityBenchAfterFrame(int frame);
    void qualityBenchApplyPose(int frame);
    void qualityBenchFinish();
    void logAudioLevels();
    // Exploration test: bus level (dBFS RMS) over frames [from, to), channel -1 = both.
    float busDb(audio::Bus bus, int from, int to, int channel = -1) const;
    // Largest change between consecutive 'window'-frame RMS levels of a bus over [from, to).
    float busMaxStepDb(audio::Bus bus, int from, int to, int window, int* atFrame = nullptr) const;
    float busRangeDb(audio::Bus bus, int from, int to, int window) const;
    AppOptions m_options;
    Window m_window;
    dbg::DebugFont m_debugFont;
    gfx::VulkanContext m_context;
    std::unique_ptr<gfx::Renderer> m_renderer;
    double m_weatherDiagTimer = 2.0; // seconds to the next weather lighting log line
    std::unique_ptr<scene::Scene> m_scene;
    dbg::DevUi m_devUi;

    camera::FreeCamera m_camera;
    std::filesystem::path m_scenePath;  // scene currently loaded
    gfx::RenderSettings m_settings;
    bool m_mouseLookToggle = false;
    int m_screenshotCounter = 0;

    // State mirrored by the settings file (besides m_settings).
    uint32_t m_maxTextureSize = 2048;
    bool m_compressTextures = true;
    bool m_vsync = true;
    int m_overlayMode = 1;
    bool m_sceneDebugDraw = false;
    bool m_showCascadeBounds = false;
    bool m_showLightRanges = false;
    bool m_uiVisibleSetting = false;
    SettingsFile m_settingsFile;
    std::filesystem::path m_settingsPath;

    // Texture settings as chosen in the UI, applied with an explicit reload.
    uint32_t m_pendingTextureSize = 2048;
    bool m_pendingCompression = true;
    std::string m_textureStatus;

    dbg::PerformanceOverlay m_overlay;
    bool m_cullingFrozen = false;
    glm::mat4 m_frozenViewProjection{1.0f};
    gfx::GpuMemoryStats m_memoryStats;
    int m_memoryStatsCountdown = 0;
    int m_minimizedWaits = 0;
    // Focus / minimize state, logged on change and carried by the status trail (core/window_state.h).
    WindowStateTracker m_windowState;
    void processWindowEvents();
    int m_selfTestLastFrame = -1;
    uint64_t m_selfTestVolumetricBytes = 0;
    VkDescriptorSet m_brdfLutTexture = VK_NULL_HANDLE; // ImGui handle, when generated
    int m_uiTabRequest = -1;                           // self-test: select a developer UI tab

    // Parallax occlusion mapping: explicit height data only (see scene/material_overrides.h).
    scene::MaterialBaseState m_materialBase;            // the scene's materials as loaded
    std::vector<scene::HeightMapAssignment> m_heightMaps;
    bool m_pomTestEnabled = false;                      // procedural test material applied
    int m_pomTestMaterial = 0;
    dbg::HdrImage m_stabilityPrevious;
    double m_stabilitySum = 0.0;
    double m_stabilityMax = 0.0;
    int m_stabilityCount = 0;                          // index of the material it replaces
    std::string m_pomStatus;
    int m_uiMaterial = 0;                               // material selected in the Parallax Mapping tab
    std::array<char, 512> m_heightMapPathInput{};
    float m_heightMapScaleInput = 1.0f;

    struct ExperimentResult {
        const char* label = "";
        double frameMs = 0.0;   // whole GPU frame
        double sceneMs = 0.0;   // "Scene Pass"
        double shadowMs = 0.0;  // "Shadows" (shadow map rendering)
        uint32_t samples = 0;
    };
    struct ExperimentState {
        Experiment kind = Experiment::None;
        int phase = 0;
        int phaseCount = 0;
        int frame = 0;
        int settleFrames = 0;
        int measureFrames = 0;
        gfx::RenderSettings saved;
    } m_experiment;
    std::array<ExperimentResult, 3> m_shadowTiming{}; // off, shadow maps, ray traced
    std::array<ExperimentResult, 2> m_pomTiming{};    // off, on
    bool m_shadowTimingValid = false;
    bool m_pomTimingValid = false;
    bool m_measureStarted = false;

    // Self-test bookkeeping for the path tracer checks.
    uint32_t m_selfTestSamples = 0;
    uint32_t m_selfTestResets = 0;
    std::array<dbg::HdrImage, 8> m_testImages;
    int m_testImagePending = -1;
    int m_testImageRequestFrame = -1;
    double m_testMeans[4] = {};

    // Main-thread CPU work per frame (excluding vsync/GPU waits), for the UI graph.
    std::array<float, 240> m_cpuWorkHistory{};
    size_t m_cpuWorkHead = 0;

    // Start-up timings (seconds).
    double m_sceneLoadSeconds = 0.0;
    double m_sceneUploadSeconds = 0.0;
    double m_environmentSeconds = 0.0;
    double m_startupSeconds = 0.0;

    // Benchmark accumulation (after the warm-up frames).
    struct BenchmarkTotals {
        uint32_t frames = 0;
        double frameMs = 0.0;
        double cpuWorkMs = 0.0;
        double gpuMs = 0.0;
        uint32_t gpuFrames = 0;
        std::map<std::string, std::pair<double, uint32_t>> passes; // name -> (sum ms, samples)
        std::vector<float> frameSamples; // per-frame CPU frame time (ms), for percentiles and 1 % lows
        std::vector<float> gpuSamples;   // per-frame GPU time (ms)
        std::vector<std::vector<std::pair<std::string, float>>> gpuPassSamples; // per-frame pass times, aligned with gpuSamples
    } m_bench;

    float m_titleTimer = 0.0f;
    int m_titleFrames = 0;

    // --- exploration and audio ---------------------------------------------------------------
    // The scene audio refers to the audio engine and the collision world: it is declared after
    // both, so it is destroyed first (members are destroyed in reverse declaration order).
    explore::CollisionWorld m_collision;
    explore::CharacterController m_player;
    explore::ControllerSettings m_controller;   // real-world metres
    float m_worldScale = 1.0f;                  // scene units per real metre
    bool m_exploring = false;
    glm::vec3 m_lastSafeFeet{0.0f};
    float m_safeTimer = 0.0f;
    std::vector<explore::FootstepEvent> m_stepEvents;
    std::optional<explore::ControllerInput> m_scriptedInput; // exploration test drives the controller
    audio::AudioEngine m_audioEngine;
    audio::EnvironmentAudio m_sceneAudio;
    // --- volumetric fire -----------------------------------------------------------------------
    std::vector<fire::FireEmitter> m_fireEmitters;
    bool m_firePaused = false;
    bool m_fireShowBoxes = false;
    bool m_fireNeedsPlacing = false;
    uint32_t m_fireResetCounter = 0;
    int m_fireFreezeWarmup = 0;
    int m_fireBakeSkip = 0;
    int m_fireBakeFrame = 0;
    int m_uiFireEmitter = 0;
    uint32_t m_uiFireResolution = 128;
    glm::vec3 m_uiFireSize{0.0f};
    uint32_t m_uiFirePathId = 0;
    char m_uiFirePath[512] = "";
    std::string m_fireStatus;

    // --- weather (Phase 7) ---------------------------------------------------------------------
    weather::WeatherSystem m_weather;           // owns the hydrology worker thread
    audio::WeatherAudio m_weatherAudio;         // after the audio engine: destroyed first
    float m_sceneGroundLevel = 0.0f;            // scene units
    bool m_weatherFrozen = false;
    float m_weatherTimeFlow = 0.0f;             // hours per second
    int m_uiWeatherPreset = static_cast<int>(weather::WeatherPreset::PartlyCloudy);
    std::string m_weatherStatus;
    char m_weatherPresetName[64] = "my_preset";
    double m_surroundingsTimer = 0.0;
    float m_surroundConcrete = 1.0f, m_surroundMetal = 0.0f, m_surroundGlass = 0.0f;
    float m_weatherAudioVolume = 1.0f;
    // Scene audio settings the weather overrides while it is on (restored when it is turned off).
    bool m_weatherWasEnabled = false;
    float m_baseBirdVolume = 0.0f, m_baseAmbienceVolume = 0.0f;
    audio::WindParameters m_baseWind;
    double m_lastFrameEnd = 0.0;                // frame limiter
    // Crash evidence and GPU overload guard (see CRASH_INVESTIGATION_REPORT.md).
    double m_trailSeconds = -1.0e9;             // when the last status line was committed to the log
    double m_worstFrameSeconds = 0.0;           // slowest renderFrame() since the last status line
    int m_slowFrames = 0;                       // consecutive frames slower than the overload limit
    int m_overloadStage = 0;                    // 0 none, 1 switched to the rasterizer, 2 weather off
    void writeTrail(int renderedFrames, double frameSeconds);
    void guardGpuOverload(double frameSeconds);
    audio::EnvironmentAudioSettings m_audioSettings;
    std::filesystem::path m_audioDirectory;
    std::vector<std::pair<std::string, std::filesystem::path>> m_sceneChoices;
    std::filesystem::path m_pendingScene;
    std::string m_sceneStatus;
    std::string m_audioStatus;
    // Output levels: per frame (exploration test), smoothed for the UI, accumulated for the log.
    std::vector<std::array<audio::BusLevel, 5>> m_levelHistory;
    std::array<float, 5> m_uiLevelDb{-120.0f, -120.0f, -120.0f, -120.0f, -120.0f};
    std::array<double, 5> m_logLevelSum{};
    std::array<float, 5> m_logPeak{};
    double m_logLevelSeconds = 0.0;
    float m_levelLogTimer = 0.0f;
    std::vector<float> m_audioCapture;   // interleaved stereo, offline mode
    double m_audioFrameDebt = 0.0;
    int m_uiSurfaceMaterial = -1;
    int m_inspectMaterial = 0;

    // Path tracing control audit (application_audit.cpp).
    struct AuditItem {
        enum class Expect { Changes, RasterOnly, Post, NotApplicable };
        std::string group;
        std::string name;
        Expect expect;
        std::function<void(gfx::RenderSettings&)> a, b;
        bool reconstruct = false;
        bool ldr = false;
        bool moveCamera = false;
        bool noiseTolerant = false; // DLSS-RR items: compared against its run-to-run noise, not bit identity
    };
    struct PtAudit {
        bool started = false, done = false, capturing = false, cameraMove = false, materialSaved = false;
        std::vector<AuditItem> items;
        std::vector<std::string> viewNames;
        size_t item = 0;
        int side = 0, frames = 0, failures = 0, materialItem = 0, material = 0;
        uint64_t readbackBefore = 0;
        gfx::RenderSettings base;
        camera::FreeCamera baseCamera;
        dbg::HdrImage hdrA, hdrB;
        std::vector<uint8_t> ldrA, ldrB;
        std::filesystem::path screenshotPath;
        scene::Material savedMaterial;
    } m_audit;
    bool m_glassDone = false;
    struct HistoryEvent { int frame; std::string expect; }; // expect: reset reason, or "" = no reset
    std::vector<HistoryEvent> m_historyEvents;
    std::vector<std::pair<int, std::string>> m_historyResets; // observed: frame, reason
    uint32_t m_historyResetCount = 0;
    uint64_t m_historyMotionResets = 0;
    int m_historyFailures = 0;
    int m_glassPhase = 0;
    int m_glassStart = 0;
    dbg::HdrImage m_glassWith;
    int m_glassFailures = 0;
    uint64_t m_glassReadbackBefore = 0;

    // Quality benchmark (application_bench.cpp).
    struct QualityKey {
        int frame = 0;
        glm::vec3 offset{0.0f}; // metres: forward, right, up (start view's heading)
        float yawDeg = 0.0f;
        float pitchDeg = 0.0f;
    };
    struct QualityCheck {
        int frame = 0;
        std::string label;
    };
    struct QualityBench {
        std::vector<QualityKey> keys;
        std::vector<QualityCheck> checks;
        int stillFrom = -1, stillTo = -1;
        int length = 0;
        glm::vec3 startPosition{0.0f};
        float startYaw = 0.0f, startPitch = 0.0f;
        glm::vec3 startForward{0.0f, 0.0f, -1.0f};
        bool started = false;
        bool done = false;
        int pendingFrame = -1;
        uint64_t readbackBefore = 0;
        std::map<int, dbg::HdrImage> outputs;
        dbg::HdrImage stillPrevious;
        double stillSum = 0.0, stillMax = 0.0;
        int stillCount = 0;
        std::map<std::string, std::pair<double, int>> passes;
        double gpuMs = 0.0;
        int gpuFrames = 0;
        double psnrSum = 0.0, ssimSum = 0.0, temporalSum = 0.0, gradSum = 0.0;
        int metricCount = 0;
        std::vector<int> refFrames;
        size_t refIndex = 0;
        int refPhaseStart = 0;
        bool refRequested = false;
    };
    QualityBench m_quality;

    // Exploration test bookkeeping.
    struct ExploreTestState {
        int failures = 0;
        int checks = 0;
        int stepEvents = 0, sprintStepEvents = 0, jumpEvents = 0, landEvents = 0;
        float lastLandSpeed = 0.0f;
        int airborneStepEvents = 0;
        glm::vec3 mark{0.0f};
        glm::vec3 openSpot{0.0f};
        float markTime = 0.0f;
        int markSteps = 0;
        float maxHeight = 0.0f;
        float value[8] = {};
        int sampleCount = 0;
        double time = 0.0;
        int frame = -1;
        int birdEmitter = -1;
        int savedMaxCalls = 3;
        float outdoorBefore = 0.0f, windBefore = -120.0f, ambienceBefore = -120.0f;
        float facingInto = 0.0f, facingAway = 0.0f;
        bool coveredFound = false;
        glm::vec3 coveredSpot{0.0f};
        float coveredRoof = 0.0f, coveredAmbience = -120.0f, coveredWind = -120.0f;
        int coveredOpen = 0;
        std::vector<float> ambienceGain, windGain;   // commanded layer gains per frame
        std::vector<float> outdoor;                  // smoothed outdoor amount per frame
        std::vector<double> stepTimes;               // test time of every step event
        // Steps per second from the spacing of the steps in [from, to] (no counting quantisation).
        float cadence(double from, double to) const {
            double first = -1.0, last = -1.0;
            int n = 0;
            for (double s : stepTimes)
                if (s >= from && s <= to) {
                    if (first < 0.0) first = s;
                    last = s;
                    ++n;
                }
            return n >= 2 && last > first ? static_cast<float>((n - 1) / (last - first)) : 0.0f;
        }
        float meanOutdoor(int from, int to) const {
            float sum = 0.0f;
            int n = 0;
            for (int f = std::max(from, 0); f < std::min(to, static_cast<int>(outdoor.size())); ++f, ++n) sum += outdoor[static_cast<size_t>(f)];
            return n ? sum / static_cast<float>(n) : 0.0f;
        }
        float maxGainStep(const std::vector<float>& gains, int from, int to, int window) const;
    } m_exploreTest;
};

} // namespace core
