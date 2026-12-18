#include "core/application.h"
#include "core/assert.h"
#include "core/log.h"
#include "core/hang_watchdog.h"
#include "core/window_state.h"
#include "debug/scene_validation.h"
#include "renderer/gpu_breadcrumbs.h"
#include "renderer/rt_compile_guard.h"
#include "renderer/vk_common.h"
#include "renderer/render_safety_test.h"
#include "fire/fire_test.h"
#include "weather/weather_test.h"

#include <chrono>
#include <thread>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <functional>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {


std::filesystem::path executableDirectory(const char* argv0) {
#ifdef _WIN32
    wchar_t buffer[MAX_PATH * 4];
    const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
    if (length > 0 && length < std::size(buffer)) return std::filesystem::path(buffer).parent_path();
#endif
    std::error_code ec;
    const std::filesystem::path path = std::filesystem::absolute(argv0, ec);
    return ec ? std::filesystem::current_path() : path.parent_path();
}

void printUsage() {
    std::puts(
        "Sponza Renderer - Vulkan 1.3\n"
        "\n"
        "Usage: sponza_renderer [options]\n"
        "  --scene <file.gltf|.fbx>   Scene to load (default: Intel Sponza; FBX for the Amazon Lumberyard Bistro)\n"
        "  --environment <file.hdr|off>  HDR environment (default: the .hdr next to the scene)\n"
        "  --width <px> --height <px> Window size (default 1600x900)\n"
        "  --max-texture-size <px>    Texture size cap (default 2048, 0 = source size)\n"
        "  --texture-compression <auto|off>  BC7/BC5 block compression (default auto)\n"
        "  --cache-dir <dir>          Prepared texture cache directory\n"
        "  --no-texture-cache         Always prepare textures from the source PNGs\n"
        "  --validation / --no-validation   Vulkan validation layers (default: on in dev builds)\n"
        "  --validation-sync          + synchronization validation (hazards between GPU commands)\n"
        "  --validation-gpu           + GPU-assisted validation (out-of-bounds shader accesses; much slower)\n"
        "  --vsync <0|1>              Vertical sync (default 1)\n"
        "  --gpu <index>              Use a specific physical device\n"
        "  --camera <index>           Start from a camera defined in the scene\n"
        "  --look-at <ex> <ey> <ez> <tx> <ty> <tz>  Start at an eye position looking at a target\n"
        "\n"
        "Rendering (also adjustable at runtime, see F10):\n"
        "  --shadows <0|1>  --shadow-res <px>  --cascades <1-4>  --pcf <0-3>\n"
        "  --fxaa <0|1>  --exposure <EV>  --env-lighting <0|1>  --sky <0|1>\n"
        "  --tonemapper <aces|reinhard|clamp|aces-hill|agx>\n"
        "  --volumetrics <preset>     Light shafts: off low medium high (default) ultra custom\n"
        "  --volumetric-density <x>  --volumetric-haze <1/m>  --volumetric-anisotropy <g>  --volumetric-intensity <x>\n"
        "  --volumetric-debug <0-2>   1 = the scattered light alone, 2 = the transmittance\n"
        "  --optics <0|1>             Camera lens effects: bloom, lens flare, vignette (default 1)\n"
        "  --bloom <0..1>  --lens-flare <strength>  --white-balance <kelvin>\n"
        "  --shading <legacy|pbr>     PBR requires shaders/pbr_brdf.glsl to be implemented\n"
        "  --debug-view <index>       Start in a debug view (see F3)\n"
        "  --hiz-level <n>            Hi-Z level shown by the Hi-Z debug views\n"
        "  --transparent <0|1>        0 skips alpha-blended draws (G-buffer checks; default 1)\n"
        "  --ssilvb <0|1>  --ssr <0|1>  --ssl-temporal <0|1>  --ssl-denoise <0|1>\n"
        "                             Hybrid mode: screen-space indirect light / reflections (default 1)\n"
        "  --ssilvb-radius <m>  --ssilvb-slices <n>  --ssilvb-steps <n>   SSILVB gather settings\n"
        "\n"
        "Ray tracing (needs a GPU with hardware ray tracing; otherwise ignored):\n"
        "  --no-ray-tracing           Do not use hardware ray tracing even if available\n"
        "  --no-ser                   Do not use shader execution reordering in the path tracer\n"
        "  --rt-compat-reset          Forget the recorded ray tracing compile results (gpu_compat.ini) and check again\n"
        "  --no-rt-probe              Compile unverified ray tracing configurations in-process (no check process)\n"
        "  --rt-guard-test            CPU-only test of the ray tracing compile guard's decisions (exit 0 = passed)\n"
        "  --gpu-breadcrumb-test      CPU-only test of the GPU hang breadcrumb report (exit 0 = passed)\n"
        "  --glass <on|off>           FBX: transmission inferred from material names (default on; off = glass and bottles opaque)\n"
        "  --render-mode <raster|hybrid|pt>  Rasterizer (default), adaptive hybrid (in development) or path tracer\n"
        "  --shadow-technique <maps|rt|compare>  Sun shadows: shadow maps, ray traced, split screen\n"
        "  --rt-soft <rays>           Soft ray-traced shadows with this many rays (0 = hard)\n"
        "  --sun-radius <degrees>     Angular radius of the sun's disc (default 0.27)\n"
        "  --pt-spp <n>  --pt-bounces <n>  --pt-max-samples <n>  --pt-seed <n>\n"
        "  --pt-nee <0|1>  --pt-mis <0|1>  --pt-rr <0|1>  --pt-clamp <value>  --pt-deterministic <0|1>\n"
        "  --pt-lights <uniform|power>  --pt-env-nee <0|1>  --pt-env-nee-bounces <n>  --pt-emissive-nee <0|1>\n"
        "  --pt-rr-start <bounce>     First bounce at which Russian roulette may end a path (default 2)\n"
        "  --denoise <0|1>            Spatial (a-trous) denoising of the path tracer\n"
        "  --temporal <0|1>           Temporal reprojection/accumulation (both 0 = unbiased reference accumulation)\n"
        "  --denoise-quality <low|medium|high>  --taa <0|1>  --jitter <0|1>  --history-cap <frames>\n"
        "  --denoise-compare <0|1>    Split screen: raw samples left, denoised right\n"
        "  --denoiser <custom|dlss-rr> Reconstruction backend (default dlss-rr; custom where DLSS-RR is unavailable)\n"
        "  --render-safety-test       CPU-only reconstruction and saved-setting tests\n"
        "  --gpu-diagnostics          Frame/NGX CPU trace and finer GPU markers (affects timing)\n"
        "  --rr-preset <0|4|5|6>      DLSS-RR render preset: 0 default, 4 D, 5 E, 6 F\n"
        "  --rr-scale <0.333..1>      DLSS-RR render scale: 1 DLAA, 0.667 quality, 0.5 performance\n"
        "  --camera-yaw <rad>         Turn the start camera by this angle\n"
        "  --camera-pan <rad>         Turn the camera by this angle every frame (repeatable motion tests)\n"
        "  --camera-dolly <m>         Move the camera forward by this distance every frame\n"
        "  --hdr-capture <file.pfm>   Save the last frame's HDR image (before tone mapping)\n"
        "  --hdr-reference <file.pfm> Compare the last frame's HDR image with a reference: relMSE, PSNR, SSIM\n"
        "  --stability-frames <n>     Mean frame-to-frame luminance change over the last n frames\n"
        "\n"
        "Parallax occlusion mapping (rasterizer; only materials with an assigned height map):\n"
        "  --pom <0|1>  --pom-preset <low|medium|high|ultra>  --pom-height <metres>\n"
        "  --pom-layers <min> <max>   --pom-self-shadow <0|1>\n"
        "  --height-map <material=image[,scale]>  Assign a greyscale height map to a material\n"
        "  --height-maps <file>       Text file with one '<material> = <image> [scale]' per line\n"
        "  --pom-test-material <name|off>  Replace a material by the procedural test material\n"
        "  --no-vertex-colors         Ignore the COLOR_0 vertex attribute\n"
        "\n"
        "Exploration and audio:\n"
        "  --explore                  Start in the first-person exploration mode (X toggles at runtime)\n"
        "  --no-audio                 No audio device, no audio decoding\n"
        "  --audio-dir <dir>          Audio asset folder (default: assets/audio next to the exe or in the source tree)\n"
        "  --explore-test             Scripted walking / jumping / collision / audio checks, then exit\n"
        "                             (exit code 5 on failed checks)\n"
        "  --switch-scene <file>      Scene the exploration test switches to at the end (audio must keep playing)\n"
        "  --audio-capture <file.wav> Mix the audio offline in lockstep with the frames and save it (no device)\n"
        "  --pt-audit                 Measure every developer control against the path-traced image (exit 6 on a mismatch)\n"
        "\n"
        "Debugging and testing:\n"
        "  --overlay <0|1|2>          Text overlay: off, compact, full (default 1)\n"
        "  --debug-draw               Start with scene debug helpers visible\n"
        "  --ui                       Start with the developer UI (F10) visible\n"
        "  --settings <file>          Settings file (default: sponza_settings.ini next to the exe)\n"
        "  --no-settings              Do not read or write the settings file\n"
        "  --frames <n>               Render n frames, then exit\n"
        "  --screenshot <file.png>    Save the last frame (implies --frames 60 if not given)\n"
        "  --benchmark                Average timings after a warm-up, log BENCHMARK lines (600 frames\n"
        "                             unless --frames is given)\n"
        "  --validate-brdf            Validate shaders/pbr_brdf.glsl on the GPU and exit (0 = passed)\n"
        "  --measure <shadows|pom>    A/B GPU timing of the feature's variants, log MEASURE lines, exit\n"
        "  --self-test                Scripted run over every feature; exit code 2 on Vulkan\n"
        "                             validation errors, 3 on logged errors\n"
        "  --alpha-test               Compare alpha-masked surfaces between rasterization, shadow maps,\n"
        "                             ray-traced shadows and the path tracer (for assets/test_scenes/alpha_test)\n"
        "  --history-test             G-buffer history resets on scripted events (mode switch, camera cut,\n"
        "                             resize, scene reload); logs HISTORY TEST: PASS/FAIL, then exits\n"
        "  --weather-test             CPU-only weather / atmosphere / hydrology checks (no window, no GPU), then exit\n"
        "  --scene-validate <file>    CPU-only check of the scene data the GPU reads (index ranges, materials,\n"
        "                             textures, non-finite values), then exit\n"
        "  --hydrology-scene <file> [scale]  CPU-only hydrology run on a scene's geometry (sheltered ground,\n"
        "                             drips; top-down maps hydrology_<scene>_*.png), then exit\n"
        "  --weather off              Start without weather even if the saved settings enable it\n"
        "  --weather <preset>         Enable weather with a preset: clear partly_cloudy towering_cumulus\n"
        "                             golden_hour_cumulonimbus overcast light_rain heavy_rain thunderstorm fog snow\n"
        "                             (or the name of a saved preset in assets/weather_presets)\n"
        "  --weather-file <file>      Enable weather with a saved preset file\n"
        "  --weather-time <hours>     Time of day (the sun follows the clock)\n"
        "  --weather-freeze           No weather animation (converged reference renders)\n"
        "  --sky-quality <preset>     Sky / cloud quality: low medium high (default) ultra reference\n"
        "                             (reference: full-resolution sky view, explicit integration, no LUT shortcuts)\n"
        "  --weather-debug <view>     Weather diagnostic view: cloud_coverage march_steps history volumetric\n"
        "                             rain_exposure wetness runoff drips\n"
        "  --fire <file|preset|off>   Volumetric fire: an emitter file (.fire), or one of campfire torch bonfire blaze smoke\n"
        "                             placed in front of the camera. Default: assets/fire_config/<scene>.fire, else\n"
        "                             the .fire file next to the scene\n"
        "  --fire-vdb <path>          Play an OpenVDB / NanoVDB file or a folder of frames (Blender, Houdini)\n"
        "  --fire-vdb-y-up            ... that is Y up (Houdini) instead of Z up (Blender)\n"
        "  --fire-at <x> <y> <z>      Position of that fire\n"
        "  --fire-quality <preset>    low medium high (default) ultra cinematic\n"
        "  --fire-freeze <frames>     Burn for that many frames, then hold still (converged reference renders)\n"
        "  --fire-bake <folder>       Write the simulated fire as a VDB sequence (30 frames per second)\n"
        "  --fire-test                CPU-only checks of the fire data paths (no window, no GPU), then exit\n"
        "  --fps-cap <fps>            Frame limiter without vsync (default 240 interactive, off for measurement runs; 0 = off)\n"
        "  --log-level <trace|debug|info|warn|error>\n"
        "  --help\n");
}

// The volumetric fire and camera lens options; false = not one of them. Apart from main()'s chain
// because MSVC nests every `else if` and stops at 128 levels (C1061).
bool parseFireOrLensOption(const std::string& arg, const std::function<const char*()>& value, core::AppOptions& options, bool& badArguments) {
    if (arg == "--volumetrics") {
        const std::string name = value();
        bool known = name == "off";
        if (known) options.renderOverrides.push_back([](gfx::RenderSettings& s) { s.volumetrics.enabled = false; });
        for (uint32_t i = 0; i < static_cast<uint32_t>(gfx::VolumetricQuality::Count); ++i) {
            const gfx::VolumetricQuality quality = static_cast<gfx::VolumetricQuality>(i);
            if (name != gfx::volumetricQualityName(quality)) continue;
            known = true;
            options.renderOverrides.push_back([quality](gfx::RenderSettings& s) {
                s.volumetrics.enabled = true;
                s.volumetrics.quality = quality;
            });
        }
        if (!known) badArguments = true;
    } else if (arg == "--volumetric-density") {
        const float density = std::clamp(static_cast<float>(std::atof(value())), 0.0f, 20.0f);
        options.renderOverrides.push_back([density](gfx::RenderSettings& s) { s.volumetrics.density = density; });
    } else if (arg == "--volumetric-anisotropy") {
        const float g = std::clamp(static_cast<float>(std::atof(value())), -0.95f, 0.95f);
        options.renderOverrides.push_back([g](gfx::RenderSettings& s) { s.volumetrics.anisotropy = g; });
    } else if (arg == "--volumetric-intensity") {
        const float intensity = std::clamp(static_cast<float>(std::atof(value())), 0.0f, 20.0f);
        options.renderOverrides.push_back([intensity](gfx::RenderSettings& s) { s.volumetrics.sunIntensity = intensity; });
    } else if (arg == "--volumetric-haze") {
        const float haze = std::clamp(static_cast<float>(std::atof(value())), 0.0f, 1.0f);
        options.renderOverrides.push_back([haze](gfx::RenderSettings& s) { s.volumetrics.haze = haze; });
    } else if (arg == "--volumetric-debug") {
        const uint32_t view = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 2));
        options.renderOverrides.push_back([view](gfx::RenderSettings& s) { s.volumetrics.debugView = view; });
    } else if (arg == "--optics") {
        const bool on = std::atoi(value()) != 0;
        options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.optics.enabled = on; });
    } else if (arg == "--bloom") {
        const float strength = std::clamp(static_cast<float>(std::atof(value())), 0.0f, 1.0f);
        options.renderOverrides.push_back([strength](gfx::RenderSettings& s) {
            s.optics.bloom = strength > 0.0f;
            s.optics.bloomStrength = strength;
        });
    } else if (arg == "--lens-flare") {
        const float strength = std::clamp(static_cast<float>(std::atof(value())), 0.0f, 20.0f);
        options.renderOverrides.push_back([strength](gfx::RenderSettings& s) {
            s.optics.lensFlare = strength > 0.0f;
            s.optics.ghostIntensity = s.optics.starburst = strength;
        });
    } else if (arg == "--white-balance") {
        const float kelvin = std::clamp(static_cast<float>(std::atof(value())), 1800.0f, 15000.0f);
        options.renderOverrides.push_back([kelvin](gfx::RenderSettings& s) { s.optics.whiteBalance = kelvin; });
    } else if (arg == "--tonemapper") {
        const std::string name = value();
        const char* const names[] = {"aces", "reinhard", "clamp", "aces-hill", "agx"};
        uint32_t index = 0;
        while (index < std::size(names) && name != names[index]) ++index;
        if (index == std::size(names)) badArguments = true;
        else options.renderOverrides.push_back([index](gfx::RenderSettings& s) { s.tonemapper = static_cast<gfx::Tonemapper>(index); });
    }
    else if (arg == "--fire") options.fireSpec = value();
    else if (arg == "--fire-vdb") options.fireVdb = value();
    else if (arg == "--fire-vdb-y-up") options.fireVdbYUp = true;
    else if (arg == "--fire-at") {
        std::array<float, 3> at{};
        for (float& v : at) v = static_cast<float>(std::atof(value()));
        options.fireAt = at;
    }
    else if (arg == "--fire-quality") options.fireQuality = value();
    else if (arg == "--fire-freeze") {
        options.fireFreeze = true;
        options.fireWarmupFrames = std::max(std::atoi(value()), 0);
    }
    else if (arg == "--fire-bake") options.fireBakeDirectory = value();
    else return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    core::AppOptions options;
    bool watchdogTest = false; // --watchdog-test: CPU-only check of the hang watchdog's dump
    bool deviceLossTest = false; // --device-loss-test: CPU-only check of the device-loss exit path
    bool gpuHangTest = false;    // --gpu-hang-test: CPU-only check of the GPU-hang (timeout) exit path
    bool crashReporterTest = false; // --crash-reporter-test: CPU-only check of the crash line in the log
    std::string rtProbeFake;        // --rt-probe-fake <mode>: stand-in compile check child (CPU only)
    options.executableDirectory = executableDirectory(argv[0]);
#ifdef _WIN32
    {
        wchar_t buffer[MAX_PATH * 4];
        const DWORD length = GetModuleFileNameW(nullptr, buffer, static_cast<DWORD>(std::size(buffer)));
        if (length > 0 && length < std::size(buffer)) options.executablePath = buffer;
    }
#endif
    options.scenePath = SPZ_DEFAULT_SCENE;
    options.cacheDirectory = SPZ_DEFAULT_CACHE_DIR;

    core::LogConfig logConfig;
    logConfig.filePath = (options.executableDirectory / "sponza_renderer.log").string();

    bool badArguments = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
                badArguments = true;
                return "";
            }
            return argv[++i];
        };
        if (parseFireOrLensOption(arg, value, options, badArguments)) continue;
        bool parsed = true; // by the first half of the long chain below
        // Outside the else-if chain below: MSVC limits how deeply that chain may nest (C1061).
        if (arg == "--sky-quality") {
            options.skyQuality = value();
            continue;
        }
        if (arg == "--gpu-hang-test") {
            gpuHangTest = true;
            continue;
        }
        if (arg == "--history-test") { options.historyTest = true; continue; }
        if (arg == "--hiz-level") { // level shown by the Hi-Z debug views
            const uint32_t level = static_cast<uint32_t>(std::max(0, std::atoi(value())));
            options.renderOverrides.push_back([level](gfx::RenderSettings& s) { s.hybrid.hizDebugLevel = level; });
            continue;
        }
        if (arg == "--ssilvb" || arg == "--ssr" || arg == "--ssl-temporal" || arg == "--ssl-denoise") { // hybrid stage 2 toggles
            const bool on = std::atoi(value()) != 0;
            const std::string name = arg;
            options.renderOverrides.push_back([on, name](gfx::RenderSettings& s) {
                if (name == "--ssilvb") s.hybrid.ssilvb = on;
                else if (name == "--ssr") s.hybrid.ssr = on;
                else if (name == "--ssl-temporal") s.hybrid.temporal = on;
                else s.hybrid.denoise = on;
            });
            continue;
        }
        if (arg == "--ssilvb-radius" || arg == "--ssilvb-slices" || arg == "--ssilvb-steps" || arg == "--ssilvb-thickness") {
            const float v = static_cast<float>(std::atof(value()));
            const std::string name = arg;
            options.renderOverrides.push_back([v, name](gfx::RenderSettings& s) {
                if (name == "--ssilvb-radius") s.hybrid.ssilvbRadius = std::max(v, 0.05f);
                else if (name == "--ssilvb-thickness") s.hybrid.ssilvbThickness = std::max(v, 0.01f);
                else if (name == "--ssilvb-slices") s.hybrid.ssilvbSlices = static_cast<uint32_t>(std::max(v, 1.0f));
                else s.hybrid.ssilvbSteps = static_cast<uint32_t>(std::max(v, 1.0f));
            });
            continue;
        }
        if (arg == "--transparent") { // diagnostic: 0 skips alpha-blended draws
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.drawTransparent = on; });
            continue;
        }
        if (arg == "--rr-scale") {
            const float scale = static_cast<float>(std::atof(value()));
            if (!(scale >= 0.333f && scale <= 1.0f)) badArguments = true;
            const float clamped = std::clamp(scale, 0.333f, 1.0f);
            options.renderOverrides.push_back([clamped](gfx::RenderSettings& s) { s.pathTracer.denoiser.rrRenderScale = clamped; });
            continue;
        }
        // Ray tracing compile guard (renderer/rt_compile_guard.h).
        if (arg == "--rt-guard-test") return gfx::runRtCompileGuardTest(); // CPU only
        if (arg == "--gpu-breadcrumb-test") return gfx::runBreadcrumbTest(); // CPU only
        if (arg == "--render-safety-test") return gfx::runRenderSafetyTest(); // CPU only
        if (arg == "--gpu-diagnostics") { options.gpuDiagnostics = true; continue; }
        if (arg == "--window-state-test") return core::runWindowStateTest(); // CPU only
        if (arg == "--rt-probe-fake") {
            rtProbeFake = value(); // CPU-only stand-in for the compile check child (--rt-guard-test)
            continue;
        }
        if (arg == "--crash-reporter-test") {
            crashReporterTest = true;
            continue;
        }
        if (arg == "--rt-probe") {
            options.rtProbeResult = value(); // this process is the compile check child
            continue;
        }
        if (arg == "--no-rt-probe") {
            options.rtProbe = false;
            continue;
        }
        if (arg == "--glass") {
            const std::string mode = value();
            if (mode != "on" && mode != "off") badArguments = true;
            options.inferTransmission = mode != "off";
            continue;
        }
        if (arg == "--rt-compat-reset") {
            options.rtCompatReset = true;
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--weather-test") {
            return weather::runWeatherTest();
        } else if (arg == "--fire-test") {
            return fire::runFireTest();
        } else if (arg == "--scene-validate") {
        {
            // CPU only: --scene-validate <file> [glass-off]
            const std::filesystem::path scenePath = value();
            const bool glassOff = i + 1 < argc && std::string(argv[i + 1]) == "glass-off";
            return dbg::runSceneValidation(scenePath, !glassOff);
        }
        } else if (arg == "--device-loss-test") {
            deviceLossTest = true;
        } else if (arg == "--watchdog-test") {
            watchdogTest = true;
        } else if (arg == "--hydrology-scene") {
            // CPU only: --hydrology-scene <scene file> [scene units per metre]
            const std::filesystem::path scenePath = value();
            float scale = 1.0f;
            if (i + 1 < argc && argv[i + 1][0] != '-') scale = static_cast<float>(std::atof(argv[++i]));
            return weather::runHydrologySceneTest(scenePath, scale > 0.0f ? scale : 1.0f);
        } else if (arg == "--scene") options.scenePath = value();
        else if (arg == "--width") options.width = std::atoi(value());
        else if (arg == "--height") options.height = std::atoi(value());
        else if (arg == "--max-texture-size") options.maxTextureSize = static_cast<uint32_t>(std::atoi(value()));
        else if (arg == "--environment") {
            const std::string path = value();
            if (path == "off") options.environmentDisabled = true;
            else options.environmentPath = path;
        } else if (arg == "--settings") options.settingsPath = value();
        else if (arg == "--no-settings") options.useSettingsFile = false;
        else if (arg == "--ui") options.showUi = true;
        else if (arg == "--benchmark") options.benchmark = true;
        else if (arg == "--validate-brdf") options.validateBrdf = true;
        else if (arg == "--shadows") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.shadows.enabled = on; });
        } else if (arg == "--shadow-res") {
            const uint32_t res = static_cast<uint32_t>(std::atoi(value()));
            options.renderOverrides.push_back([res](gfx::RenderSettings& s) { s.shadows.resolution = res; });
        } else if (arg == "--cascades") {
            const uint32_t count = static_cast<uint32_t>(std::clamp(std::atoi(value()), 1, 4));
            options.renderOverrides.push_back([count](gfx::RenderSettings& s) { s.shadows.cascadeCount = count; });
        } else if (arg == "--pcf") {
            const uint32_t radius = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 3));
            options.renderOverrides.push_back([radius](gfx::RenderSettings& s) { s.shadows.pcfRadius = radius; });
        } else if (arg == "--fxaa") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.fxaa = on; });
        } else if (arg == "--exposure") {
            const float ev = static_cast<float>(std::atof(value()));
            options.renderOverrides.push_back([ev](gfx::RenderSettings& s) { s.exposureEv = ev; });
        } else if (arg == "--env-lighting") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.environmentLighting = on; });
        } else if (arg == "--sky") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.showSky = on; });
        } else if (arg == "--shading") {
            const std::string model = value();
            if (model != "legacy" && model != "pbr") badArguments = true;
            const gfx::ShadingModel shading = model == "pbr" ? gfx::ShadingModel::Pbr : gfx::ShadingModel::Legacy;
            options.renderOverrides.push_back([shading](gfx::RenderSettings& s) { s.shadingModel = shading; });
        }
        else if (arg == "--cache-dir") options.cacheDirectory = value();
        else if (arg == "--no-texture-cache") options.useTextureCache = false;
        else if (arg == "--texture-compression") options.compressTextures = std::string(value()) != "off";
        else if (arg == "--validation") options.validation = true;
        else if (arg == "--no-validation") options.validation = false;
        else if (arg == "--validation-sync") options.validationSync = true;
        else if (arg == "--validation-gpu") options.validationGpuAssisted = true;
        else if (arg == "--vsync") options.vsync = std::atoi(value()) != 0;
        else if (arg == "--gpu") options.gpuIndex = std::atoi(value());
        else if (arg == "--camera") options.cameraIndex = std::atoi(value());
        else if (arg == "--look-at") {
            std::array<float, 6> view{};
            for (float& component : view) component = static_cast<float>(std::atof(value()));
            options.cameraLookAt = view;
        }
        else if (arg == "--overlay") options.overlayMode = std::atoi(value());
        else if (arg == "--debug-draw") options.debugDraw = true;
        else if (arg == "--debug-view") {
            const int view = std::clamp(std::atoi(value()), 0, static_cast<int>(gfx::DebugView::Count) - 1);
            options.renderOverrides.push_back(
                [view](gfx::RenderSettings& s) { s.debugView = static_cast<gfx::DebugView>(view); });
        } else if (arg == "--culling") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) {
                s.frustumCulling = on;
                s.shadows.cullCasters = on;
            });
        } else if (arg == "--no-vertex-colors") {
            options.renderOverrides.push_back([](gfx::RenderSettings& s) { s.useVertexColors = false; });
        }
        else if (arg == "--no-ray-tracing") options.rayTracing = false;
        else if (arg == "--no-ser") options.invocationReorder = false;
        else if (arg == "--render-mode") {
            const std::string mode = value();
            if (mode != "raster" && mode != "pt" && mode != "hybrid") badArguments = true;
            const gfx::RenderMode renderMode = mode == "pt"       ? gfx::RenderMode::PathTraced
                                               : mode == "hybrid" ? gfx::RenderMode::Hybrid
                                                                  : gfx::RenderMode::Raster;
            options.renderOverrides.push_back([renderMode](gfx::RenderSettings& s) { s.renderMode = renderMode; });
        } else if (arg == "--shadow-technique") {
            const std::string name = value();
            if (name != "maps" && name != "rt" && name != "compare") badArguments = true;
            const gfx::ShadowTechnique technique = name == "rt"        ? gfx::ShadowTechnique::RayTraced
                                                   : name == "compare" ? gfx::ShadowTechnique::Compare
                                                                       : gfx::ShadowTechnique::ShadowMaps;
            options.renderOverrides.push_back([technique](gfx::RenderSettings& s) { s.shadows.technique = technique; });
        } else if (arg == "--rt-soft") {
            const uint32_t rays = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 16));
            options.renderOverrides.push_back([rays](gfx::RenderSettings& s) {
                s.shadows.rtSoft = rays > 0;
                if (rays > 0) s.shadows.rtSoftRays = rays;
            });
        } else if (arg == "--sun-radius") {
            const float radius = static_cast<float>(std::atof(value()));
            options.renderOverrides.push_back([radius](gfx::RenderSettings& s) { s.sunAngularRadius = radius; });
        } else if (arg == "--pt-spp") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 1, 64));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.samplesPerFrame = n; });
        } else if (arg == "--pt-bounces") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 64));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.maxBounces = n; });
        } else if (arg == "--pt-max-samples") {
            const uint32_t n = static_cast<uint32_t>(std::max(std::atoi(value()), 0));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.maxSamples = n; });
        } else if (arg == "--pt-seed") {
            const uint32_t n = static_cast<uint32_t>(std::max(std::atoi(value()), 0));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.seed = n; });
        } else if (arg == "--pt-nee") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.sunNee = on; });
        } else if (arg == "--pt-mis") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.sunMis = on; });
        } else if (arg == "--pt-rr") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.russianRoulette = on; });
        } else if (arg == "--pt-clamp") {
            const float clamp = static_cast<float>(std::atof(value()));
            options.renderOverrides.push_back([clamp](gfx::RenderSettings& s) { s.pathTracer.radianceClamp = clamp; });
        } else if (arg == "--pt-lights") {
            const std::string name = value();
            if (name != "uniform" && name != "power") badArguments = true;
            const gfx::LightSampling strategy = name == "uniform" ? gfx::LightSampling::Uniform : gfx::LightSampling::Power;
            options.renderOverrides.push_back([strategy](gfx::RenderSettings& s) { s.pathTracer.lightSampling = strategy; });
        } else if (arg == "--pt-env-nee") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.environmentNee = on; });
        } else if (arg == "--pt-emissive-nee") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.emissiveNee = on; });
        } else if (arg == "--pt-ris") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 32));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.risCandidates = n; });
        } else if (arg == "--pt-rr-start") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 64));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.rouletteStartBounce = n; });
        } else if (arg == "--denoiser") {
            const std::string name = value();
            if (name != "custom" && name != "dlss-rr") badArguments = true;
            const gfx::DenoiserBackend backend =
                name == "custom" ? gfx::DenoiserBackend::Custom : gfx::DenoiserBackend::DlssRayReconstruction;
            options.renderOverrides.push_back([backend](gfx::RenderSettings& s) { s.pathTracer.denoiser.backend = backend; });
        } else if (arg == "--rr-preset") {
            const uint32_t preset = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 6));
            if (preset != 0 && preset < 4) badArguments = true;
            options.renderOverrides.push_back([preset](gfx::RenderSettings& s) { s.pathTracer.denoiser.rrPreset = preset; });
        } else if (arg == "--denoise") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.spatial = on; });
        } else if (arg == "--temporal") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.temporal = on; });
        } else if (arg == "--denoise-quality") {
            const std::string name = value();
            if (name != "low" && name != "medium" && name != "high") badArguments = true;
            const gfx::DenoiserQuality quality = name == "low"    ? gfx::DenoiserQuality::Low
                                                 : name == "high" ? gfx::DenoiserQuality::High
                                                                  : gfx::DenoiserQuality::Medium;
            options.renderOverrides.push_back(
                [quality](gfx::RenderSettings& s) { gfx::applyDenoiserQuality(s.pathTracer.denoiser, quality); });
        } else if (arg == "--halton-jitter") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.haltonJitter = on; });
        } else if (arg == "--specular-signal") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.specularSignal = on; });
        } else if (arg == "--taa") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.taa = on; });
        } else if (arg == "--jitter") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.jitter = on; });
        } else if (arg == "--history-cap") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 1, 4096));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.denoiser.historyCap = n; });
        } else if (arg == "--denoise-compare") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.denoiser.compare = on; });
        } else if (arg == "--hdr-capture") {
            options.hdrCapturePath = value();
        } else if (arg == "--hdr-reference") {
            options.hdrReferencePath = value();
        } else if (arg == "--stability-frames") {
            options.stabilityFrames = std::max(std::atoi(value()), 0);
        } else if (arg == "--camera-yaw") {
            options.cameraYawOffset = static_cast<float>(std::atof(value()));
        } else if (arg == "--pt-env-nee-bounces") {
            const uint32_t n = static_cast<uint32_t>(std::clamp(std::atoi(value()), 0, 64));
            options.renderOverrides.push_back([n](gfx::RenderSettings& s) { s.pathTracer.environmentNeeMaxBounce = n; });
        } else if (arg == "--camera-pan") {
            options.cameraPanPerFrame = static_cast<float>(std::atof(value()));
        } else if (arg == "--camera-dolly") {
            options.cameraDollyPerFrame = static_cast<float>(std::atof(value()));
        } else if (arg == "--pt-deterministic") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.pathTracer.deterministic = on; });
        } else if (arg == "--pom") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.parallax.enabled = on; });
        } else if (arg == "--pom-preset") {
            const std::string name = value();
            const gfx::ParallaxPreset preset = name == "low"      ? gfx::ParallaxPreset::Low
                                               : name == "high"   ? gfx::ParallaxPreset::High
                                               : name == "ultra"  ? gfx::ParallaxPreset::Ultra
                                                                  : gfx::ParallaxPreset::Medium;
            if (name != "low" && name != "medium" && name != "high" && name != "ultra") badArguments = true;
            options.renderOverrides.push_back([preset](gfx::RenderSettings& s) { gfx::applyParallaxPreset(s.parallax, preset); });
        } else if (arg == "--pom-height") {
            const float height = static_cast<float>(std::atof(value()));
            options.renderOverrides.push_back([height](gfx::RenderSettings& s) { s.parallax.heightScale = height; });
        } else if (arg == "--pom-layers") {
            const uint32_t minLayers = static_cast<uint32_t>(std::clamp(std::atoi(value()), 1, 256));
            const uint32_t maxLayers = static_cast<uint32_t>(std::clamp(std::atoi(value()), 1, 256));
            options.renderOverrides.push_back([minLayers, maxLayers](gfx::RenderSettings& s) {
                s.parallax.minLayers = minLayers;
                s.parallax.maxLayers = std::max(maxLayers, minLayers);
                s.parallax.preset = gfx::ParallaxPreset::Custom;
            });
        } else if (arg == "--pom-self-shadow") {
            const bool on = std::atoi(value()) != 0;
            options.renderOverrides.push_back([on](gfx::RenderSettings& s) { s.parallax.selfShadow = on; });
        } else if (arg == "--height-map") options.heightMaps.push_back(value());
        else if (arg == "--height-maps") options.heightMapList = value();
        else if (arg == "--pom-test-material") options.pomTestMaterial = std::string(value());
        else if (arg == "--measure") {
            options.measure = value();
            if (options.measure != "shadows" && options.measure != "pom") badArguments = true;
        }
        else parsed = false;
        if (parsed) continue;
        // The second half, for the same limit of 128 levels (C1061).
        if (arg == "--explore") options.exploreAtStart = true;
        else if (arg == "--no-audio") options.audioEnabled = false;
        else if (arg == "--audio-dir") options.audioDirectory = value();
        else if (arg == "--explore-test") options.exploreTest = true;
        else if (arg == "--weather") options.weatherPreset = value();
        else if (arg == "--weather-file") options.weatherFile = value();
        else if (arg == "--weather-time") options.weatherTime = static_cast<float>(std::atof(value()));
        else if (arg == "--weather-freeze") options.weatherFreeze = true;
        else if (arg == "--weather-debug") options.weatherDebug = value();
        else if (arg == "--fps-cap") options.fpsCap = static_cast<float>(std::atof(value()));
        else if (arg == "--switch-scene") options.switchScenePath = value();
        else if (arg == "--audio-capture") options.audioCapturePath = value();
        else if (arg == "--pt-audit") options.ptAudit = true;
        else if (arg == "--glass-test") options.glassTest = true;
        else if (arg == "--quality-path") options.qualityPath = value();
        else if (arg == "--quality-dir") options.qualityDir = value();
        else if (arg == "--quality-reference") options.qualityReference = true;
        else if (arg == "--quality-ref-spp") options.qualityReferenceSpp = std::max(1, std::atoi(value()));
        else if (arg == "--quality-label") options.qualityLabel = value();
        else if (arg == "--quality-save-hdr") options.qualitySaveHdr = true;
        else if (arg == "--quality-capture") {
            options.qualityCaptureFrom = std::atoi(value());
            options.qualityCaptureTo = std::atoi(value());
        }
        else if (arg == "--look-at-material") options.lookAtMaterial = value();
        else if (arg == "--look-at-material-index") options.lookAtMaterialIndex = std::atoi(value());
        else if (arg == "--self-test") options.selfTest = true;
        else if (arg == "--alpha-test") options.alphaTest = true;
        else if (arg == "--frames") options.exitAfterFrames = std::atoi(value());
        else if (arg == "--screenshot") options.screenshotPath = value();
        else if (arg == "--log-level") {
            const std::string level = value();
            if (level == "trace") logConfig.minLevel = core::LogLevel::Trace;
            else if (level == "debug") logConfig.minLevel = core::LogLevel::Debug;
            else if (level == "info") logConfig.minLevel = core::LogLevel::Info;
            else if (level == "warn") logConfig.minLevel = core::LogLevel::Warn;
            else if (level == "error") logConfig.minLevel = core::LogLevel::Error;
            else badArguments = true;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            badArguments = true;
        }
    }
    if (options.selfTest) options.exitAfterFrames = 1210;
    if (options.alphaTest) options.exitAfterFrames = 48;
    if (options.exploreTest) options.exitAfterFrames = 1900;
    if (options.historyTest) {
        options.exitAfterFrames = 400; // ends itself after the last scripted event
        options.audioEnabled = false;
    }
    if (options.glassTest) {
        options.exitAfterFrames = 2000; // ends itself after the measurement
        options.audioEnabled = false;
    }
    if (options.ptAudit) {
        options.exitAfterFrames = 100000; // ends itself when every control is measured
        options.audioEnabled = false;
    }
    // Timing runs stay silent and do not decode audio.
    if (options.benchmark || !options.measure.empty() || options.alphaTest) options.audioEnabled = false;
    if (options.benchmark && options.exitAfterFrames <= 0) options.exitAfterFrames = 600;
    if (badArguments || options.width <= 0 || options.height <= 0) {
        printUsage();
        return 64;
    }
    if (!options.screenshotPath.empty() && options.exitAfterFrames <= 0) options.exitAfterFrames = 60;

    if (!rtProbeFake.empty()) return gfx::runRtProbeFake(rtProbeFake, options.rtProbeResult, !options.invocationReorder);
    const bool rtProbeChild = !options.rtProbeResult.empty();
    if (rtProbeChild) {
        // Compile check child: its own log (the main log and its crash marker stay untouched), no
        // Windows error dialog if the driver crashes it (the parent reads the outcome).
        logConfig.filePath = (options.executableDirectory / "sponza_renderer.rt-probe.log").string();
        logConfig.toConsole = false;
#ifdef _WIN32
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    }
    core::setCurrentThreadName("main");
    core::logInit(logConfig);
    core::installCrashReporter();
    if (rtProbeChild) LOG_INFO("rt", "Ray tracing compile check process (result file {})", options.rtProbeResult.string());
    LOG_INFO("app", "Sponza Renderer starting ({} build, asserts {}, profiling {})",
             SPZ_DEV_BUILD ? "development" : "release", SPZ_ENABLE_ASSERTS ? "on" : "off",
             SPZ_ENABLE_PROFILING ? "on" : "off");

    if (!core::logPreviousRunCrashed().empty())
        LOG_WARN("app", "The previous run did not shut down (crash, system hang or power loss). Its log was kept: {}",
                 core::logPreviousRunCrashed());

    if (deviceLossTest) {
        // CPU only: the real device-loss path (no device exists, so no checkpoints / fault report):
        // it must log the report, commit the log and end the process with exit code 70.
        LOG_INFO("app", "Device loss test: calling the device-loss handler");
        gfx::throwVkError(VK_ERROR_DEVICE_LOST, "device loss test", __FILE__, __LINE__);
        return 71; // not reached when the handler works
    }
    if (crashReporterTest) {
        // CPU only: a real access violation in this process. The reporter must log one CRASH line
        // naming the exception, the module and the stage; in test mode it then ends the process with
        // exit code 75 instead of handing over to Windows Error Reporting (no crash dump).
        core::setCrashReporterTestMode(true);
        core::watchdogStage("crash reporter test: deliberate null write");
        LOG_INFO("app", "Crash reporter test: writing through a null pointer");
        core::crashForTest();
        return 76; // not reached
    }
    if (gpuHangTest) {
        // CPU only: the path a frame-fence or acquire timeout takes. It must not unwind (the
        // teardown would wait on the hung GPU without a timeout): report, commit the log, exit 70.
        LOG_INFO("app", "GPU hang test: calling the GPU-hang handler");
        gfx::exitAfterGpuHang("gpu hang test");
    }
    if (watchdogTest) {
        // CPU only: the hang watchdog must write a process dump when the heartbeat stops.
        const std::string base = "sponza_renderer_watchdogtest";
        core::startHangWatchdog(options.executableDirectory, base, 1.5);
        core::watchdogStage("watchdog test: simulated hang");
        core::watchdogHeartbeat();
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        core::stopHangWatchdog();
        std::filesystem::path dump;
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(options.executableDirectory, ec))
            if (entry.path().filename().string().rfind(base + ".hang-", 0) == 0) dump = entry.path();
        const uintmax_t bytes = dump.empty() ? 0 : std::filesystem::file_size(dump, ec);
        std::printf("watchdog test: %s (%s, %.1f MB)\n", !dump.empty() && bytes > 0 ? "dump written" : "NO DUMP", dump.string().c_str(),
                    static_cast<double>(bytes) / 1e6);
        if (!dump.empty()) std::filesystem::remove(dump, ec); // the test's own file
        core::logShutdown();
        return !dump.empty() && bytes > 0 ? 0 : 9;
    }
    core::startHangWatchdog(options.executableDirectory, rtProbeChild ? "sponza_renderer.rt-probe" : "sponza_renderer", 10.0);
    int exitCode = 0;
    try {
        core::Application app(options);
        exitCode = app.run();
    } catch (const std::exception& e) {
        LOG_FATAL("app", "Unrecoverable error: {}", e.what());
        exitCode = 1;
    } catch (...) {
        LOG_FATAL("app", "Unrecoverable error: unknown exception");
        exitCode = 1;
    }

    core::stopHangWatchdog();
    LOG_INFO("app", "Shut down cleanly with exit code {} ({} warnings, {} errors logged)", exitCode,
             core::logWarningCount(), core::logErrorCount());
    core::logShutdown();
    return exitCode;
}
