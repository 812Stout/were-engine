// Weather integration (Phase 7): command-line options, the per-scene hydrology grid, the per-frame
// simulation step that feeds the renderer and the audio, and the developer UI's Weather tab.
#include "core/application.h"
#include "core/log.h"
#include "explore/collision_world.h"
#include "scene/scene.h"
#include "weather/atmosphere_model.h"

#include <imgui.h>

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <format>

namespace core {

namespace {

void weatherHelp(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

bool findPreset(const std::string& id, weather::WeatherPreset& out) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(weather::WeatherPreset::Count); ++i) {
        const auto preset = static_cast<weather::WeatherPreset>(i);
        if (id == weather::presetId(preset)) {
            out = preset;
            return true;
        }
    }
    return false;
}

} // namespace

std::filesystem::path Application::weatherConfigFile(const char* suffix) const {
    return weatherPresetDirectory().parent_path() / "weather_config" / (m_scenePath.stem().string() + suffix);
}

std::filesystem::path Application::weatherPresetDirectory() const {
    std::error_code ec;
    if (!m_audioDirectory.empty()) return m_audioDirectory.parent_path() / "weather_presets";
    const std::filesystem::path beside = m_options.executableDirectory / "assets";
    if (std::filesystem::is_directory(beside, ec)) return beside / "weather_presets";
    return std::filesystem::path(SPZ_SOURCE_DIR) / "assets" / "weather_presets";
}

void Application::initWeather() {
    weather::WeatherParams params = m_weather.current();
    bool apply = false;
    // "--weather off": start without weather even if the saved settings have it enabled (staged
    // crash testing must be able to start the engine with the weather code idle).
    const bool forceOff = m_options.weatherPreset == "off";
    if (forceOff) {
        m_settings.weather.enabled = false;
        LOG_INFO("weather", "Weather switched off on the command line (--weather off)");
    } else if (!m_options.weatherPreset.empty()) {
        weather::WeatherPreset preset;
        if (findPreset(m_options.weatherPreset, preset)) {
            params = weather::presetParams(preset);
            m_uiWeatherPreset = static_cast<int>(preset);
            apply = true;
        } else {
            std::string error;
            const std::filesystem::path file = weatherPresetDirectory() / (m_options.weatherPreset + ".txt");
            if (weather::loadParams(file, params, &error)) apply = true;
            else LOG_WARN("weather", "Unknown weather preset '{}' ({})", m_options.weatherPreset, error);
        }
    }
    if (!m_options.weatherFile.empty()) {
        std::string error;
        if (weather::loadParams(m_options.weatherFile, params, &error)) apply = true;
        else LOG_WARN("weather", "Weather file not loaded: {}", error);
    }
    if (m_options.weatherTime >= 0.0f) {
        params.sunFromTime = 1.0f;
        params.timeOfDay = std::fmod(m_options.weatherTime, 24.0f);
        apply = true;
    }
    if (apply && !forceOff) {
        m_weather.setParams(params);
        m_settings.weather.enabled = true;
    }
    if (!m_options.weatherDebug.empty()) {
        bool found = false;
        for (uint32_t i = 0; i < static_cast<uint32_t>(gfx::WeatherDebugView::Count); ++i)
            if (m_options.weatherDebug == gfx::weatherDebugViewName(static_cast<gfx::WeatherDebugView>(i))) {
                m_settings.weather.debugView = static_cast<gfx::WeatherDebugView>(i);
                found = true;
            }
        if (!found) LOG_WARN("weather", "Unknown weather diagnostic view '{}'", m_options.weatherDebug);
    }
    if (!m_options.skyQuality.empty()) {
        bool found = false;
        for (uint32_t i = 0; i < static_cast<uint32_t>(gfx::SkyQuality::Count); ++i)
            if (m_options.skyQuality == gfx::skyQualityName(static_cast<gfx::SkyQuality>(i))) {
                gfx::applySkyQuality(m_settings.weather, static_cast<gfx::SkyQuality>(i));
                found = true;
            }
        if (!found) LOG_WARN("weather", "Unknown sky quality '{}' (low, medium, high, ultra, reference)", m_options.skyQuality);
        else LOG_INFO("weather", "Sky quality '{}': {} view steps, {} light steps, sky view 1/{} resolution, quarter rate {}", m_options.skyQuality,
                      m_settings.weather.viewSteps, m_settings.weather.lightSteps, m_settings.weather.skyResolutionDivisor,
                      m_settings.weather.quarterRate);
    }
    if (m_options.weatherFreeze) {
        m_weatherFrozen = true;
        m_weather.setDeterministic(1);
    }
    m_weather.update(0.0f);
    if (m_settings.weather.enabled)
        LOG_INFO("weather", "Weather enabled: sun elevation {:.1f} deg, coverage {:.2f}, rain {:.1f} mm/h{}", m_weather.frame().sunElevation,
                 params.cloudCoverage, params.rainIntensity, m_weatherFrozen ? " (frozen)" : "");
}

void Application::prepareWeatherForScene() {
    if (!m_collision.valid()) return;
    const core::AABB bounds = m_collision.bounds();
    const std::vector<glm::vec3> samples = explore::sampleTopSurfaces(m_collision, 48, 0.7f);
    m_sceneGroundLevel = samples.empty() ? bounds.min.y : explore::estimateGroundLevel(samples);

    std::vector<weather::DrainPoint> drains;
    const std::filesystem::path drainFile = weatherConfigFile("_drains.txt");
    std::error_code ec;
    if (std::filesystem::exists(drainFile, ec)) {
        std::string error;
        if (!weather::loadDrains(drainFile, drains, &error)) LOG_WARN("weather", "Drains not loaded: {}", error);
    }
    const float top = bounds.max.y + 1.0f;
    const float depth = bounds.extent().y + 2.0f;
    const explore::CollisionWorld* world = &m_collision;
    const float bottom = bounds.min.y - 1.0f;
    const float step = 0.02f * m_worldScale; // 2 cm below each hit, so the next ray does not hit it again
    m_weather.hydrology().build(
        bounds.min, bounds.max, m_worldScale, 384,
        [world, top, depth](float x, float z, float& y, float& normalY) {
            explore::RayHit hit;
            if (!world->raycast(glm::vec3(x, top, z), glm::vec3(0.0f, -1.0f, 0.0f), depth, hit)) return false;
            y = hit.position.y;
            normalY = hit.normal.y;
            return true;
        },
        drains,
        // Sheltered ground candidates: up-facing surfaces below the top one (under an arcade roof,
        // an awning, a balcony); the hydrology picks the one connected to open ground. At most 8
        // surfaces are crossed (bounded). (weather_test.cpp --hydrology-scene uses the same query.)
        [world, bottom, step](float x, float z, float topY, float* heights, float* ceilings, int maxCount) {
            float y = topY - step;
            // Keeps the LOWEST maxCount of up to 16 up-facing surfaces: the ground is near the bottom
            // of the stack under a roof (tiles, upper floors and cornices come first).
            float found[16], above[16];
            float previous = topY;
            int total = 0;
            for (int i = 0; i < 16 && y > bottom; ++i) {
                explore::RayHit hit;
                if (!world->raycast(glm::vec3(x, y, z), glm::vec3(0.0f, -1.0f, 0.0f), y - bottom, hit)) break;
                if (hit.normal.y > 0.5f) {
                    above[total] = previous; // the surface directly above this one shelters it
                    found[total++] = hit.position.y;
                }
                previous = hit.position.y;
                y = hit.position.y - step;
            }
            const int count = std::min(total, maxCount);
            for (int k = 0; k < count; ++k) {
                heights[k] = found[total - count + k];
                ceilings[k] = above[total - count + k];
            }
            return count;
        },
        m_sceneGroundLevel);
    LOG_INFO("weather", "Scene ground level {:.2f} (scene units), {} authored drains{}, hydrology grid building on its worker",
             m_sceneGroundLevel, drains.size(), drains.empty() ? std::string(" (none in ") + drainFile.filename().string() + ")" : "");
}

void Application::updateWeather(float dt) {
    gfx::WeatherRenderOptions& options = m_settings.weather;
    const bool enabled = options.enabled;
    m_weather.setTimeFlow(m_weatherFrozen ? 0.0f : m_weatherTimeFlow);
    // The lighting the GPU measured from what it rendered (sky light, the clouds' beam transmittance
    // and statistics) replaces the CPU estimates in exposure, drying and the UI.
    m_weather.setGpuLighting(enabled && m_renderer ? m_renderer->weatherLightingFeedback() : weather::GpuLightingFeedback{});
    m_weather.update(m_weatherFrozen ? 0.0f : dt);
    const weather::WeatherFrame& f = m_weather.frame();
    const weather::WeatherParams& p = f.params;

    if (enabled && !m_weatherFrozen) {
        weather::HydrologyInputs in;
        in.rainIntensity = f.rainIntensity;
        in.snowIntensity = f.snowIntensity;
        in.puddleAmount = p.puddleAmount;
        in.drainageIntensity = p.drainageIntensity;
        in.sunIrradiance = f.sunIrradiance.y * std::max(f.sunDirection.y, 0.0f) * (1.0f - f.overcast);
        in.windSpeed = glm::length(f.windVector);
        in.timeScale = p.hydrologyTimeScale;
        in.windX = f.windVector.x;
        in.windZ = f.windVector.y;
        m_weather.hydrology().submit(dt, in);
    }
    if (enabled) {
        // Lighting diagnostics in the log every 10 s (automated runs and bug reports record them).
        m_weatherDiagTimer -= dt;
        if (m_weatherDiagTimer <= 0.0) {
            m_weatherDiagTimer = 10.0;
            const auto lum = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
            LOG_INFO("weather",
                     "Lighting ({}): sun {:.2f} deg, direct {:.3f} x cloud beam T {:.4f} (region {:.4f}), cloud tau {:.1f} cover {:.2f}, "
                     "diffuse sky {:.4g} = {:.4g} lux (clear {:.4g}), ground {:.4g} = {:.4g} lux, extinction {:.3f}/km (rain {:.3f}), rain {:.1f} mm/h, "
                     "exposure {:+.2f} EV",
                     f.gpuMeasured ? "measured" : "estimated", f.sunElevation, lum(f.sunIrradiance), f.directTransmittance, 1.0f - f.overcast,
                     f.cloudStats.tauMean, f.cloudStats.cover, lum(f.diffuseIrradiance), lum(f.diffuseIrradiance) * astro::kLuxPerUnit,
                     lum(f.skyIrradiance), lum(f.groundIrradiance), lum(f.groundIrradiance) * astro::kLuxPerUnit,
                     f.groundExtinction * 1000.0f, f.rainExtinction * 1000.0f, f.rainIntensity, f.exposureEv);
            LOG_INFO("weather",
                     "Sky: JD {:.4f}, LST {:.3f} h; sun alt {:.2f} az {:.1f}; moon alt {:.2f} az {:.1f}, {:.1f} % lit, diameter {:.3f} deg, "
                     "moonlight {:.4f} lux (ground, horizontal); key light {}; artificial zenith {:.2f} mag/arcsec^2; meter {:.3g}",
                     f.julianDayUt, f.sky.lstDeg / 15.0, f.sky.sunApparentAltitudeDeg, f.sky.sunAzimuthDeg, f.sky.moonApparentAltitudeDeg,
                     f.sky.moonAzimuthDeg, f.sky.moonIlluminatedFraction * 100.0, 2.0 * f.sky.moonAngularRadiusDeg,
                     lum(f.moonAtGround) * std::max(f.moonDirection.y, 0.0f) * astro::kLuxPerUnit, f.keyLight == 0 ? "sun" : "moon",
                     f.artificialZenithMagnitude, f.meteredIlluminance);
        }
    }
    m_settings.weatherFrame = enabled ? &f : nullptr;
    m_settings.hydrology = enabled ? &m_weather.hydrology() : nullptr;
    m_settings.worldScale = m_worldScale;
    m_settings.sceneGroundLevel = m_sceneGroundLevel;

    // --- audio ---------------------------------------------------------------------------------
    // The weather drives the wind, birds and ambience levels while it is on; the user's own values
    // are captured when it turns on and restored when it turns off.
    if (!enabled) {
        if (m_weatherWasEnabled) {
            m_audioSettings.birds = m_baseBirdVolume;
            m_audioSettings.ambience = m_baseAmbienceVolume;
            m_audioSettings.wind = m_baseWind;
            m_weatherAudio.silence();
        }
        m_weatherWasEnabled = false;
        return;
    }
    if (!m_weatherWasEnabled) {
        m_baseBirdVolume = m_audioSettings.birds;
        m_baseAmbienceVolume = m_audioSettings.ambience;
        m_baseWind = m_audioSettings.wind;
        m_weatherWasEnabled = true;
    }
    // The weather's wind drives the existing wind ambience and microphone buffeting.
    const float wind = glm::length(f.windVector);
    m_audioSettings.wind.speed = wind;
    if (wind > 0.01f) m_audioSettings.wind.direction = glm::vec3(f.windVector.x, 0.0f, f.windVector.y) / wind;
    m_audioSettings.wind.gustiness = std::clamp(p.gustiness, 0.0f, 1.0f);
    // Birds fall silent in rain and storms; the park ambience is masked by the rain.
    const float wet = std::clamp(f.rainIntensity / 4.0f + f.snowIntensity + p.lightningFrequency * 0.2f, 0.0f, 1.0f);
    m_audioSettings.birds = m_baseBirdVolume * (1.0f - wet);
    m_audioSettings.ambience = m_baseAmbienceVolume * (1.0f - 0.6f * wet);

    audio::ListenerState listener;
    listener.position = m_camera.position;
    listener.forward = m_camera.forward();
    listener.up = glm::normalize(glm::cross(m_camera.right(), listener.forward));
    const glm::vec3 feet = m_camera.position - glm::vec3(0.0f, 1.6f * m_worldScale, 0.0f);

    // What surrounds the listener (twice a second): metal / glass / other hard surfaces.
    m_surroundingsTimer -= dt;
    if (m_surroundingsTimer <= 0.0 && m_collision.valid() && m_scene) {
        m_surroundingsTimer = 0.5;
        int metal = 0, glass = 0, total = 0;
        for (int i = 0; i < 12; ++i) {
            const float angle = static_cast<float>(i) / 12.0f * glm::two_pi<float>();
            const glm::vec3 dir = glm::normalize(glm::vec3(std::cos(angle), i % 2 == 0 ? -0.8f : 0.0f, std::sin(angle)));
            explore::RayHit hit;
            if (!m_collision.raycast(m_camera.position, dir, 12.0f * m_worldScale, hit) || hit.material < 0 ||
                hit.material >= static_cast<int>(m_scene->materials.size()))
                continue;
            std::string name = m_scene->materials[static_cast<size_t>(hit.material)].name;
            for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            ++total;
            if (name.find("metal") != std::string::npos || name.find("iron") != std::string::npos ||
                name.find("steel") != std::string::npos || name.find("chrome") != std::string::npos)
                ++metal;
            else if (name.find("glass") != std::string::npos || name.find("window") != std::string::npos)
                ++glass;
        }
        if (total > 0) {
            m_surroundMetal = static_cast<float>(metal) / static_cast<float>(total);
            m_surroundGlass = static_cast<float>(glass) / static_cast<float>(total);
            m_surroundConcrete = 1.0f - m_surroundMetal - m_surroundGlass;
        }
    }

    audio::WeatherAudioInputs in;
    in.rainIntensity = f.rainIntensity;
    in.snowIntensity = f.snowIntensity;
    in.volume = m_weatherAudioVolume * std::clamp(p.audioVolume, 0.0f, 2.0f);
    in.master = 1.0f;
    in.skyOpenness = m_sceneAudio.stats().skyOpenness;
    in.outdoor = m_sceneAudio.stats().outdoor;
    in.worldScale = m_worldScale;
    in.time = f.time;
    in.concrete = m_surroundConcrete;
    in.metal = m_surroundMetal;
    in.glass = m_surroundGlass;
    const weather::HydrologyWorker& hydro = m_weather.hydrology();
    int wetPoints = 0;
    for (int i = 0; i < 9; ++i) {
        const glm::vec3 offset = i == 0 ? glm::vec3(0.0f)
                                        : glm::vec3(std::cos(static_cast<float>(i) * 0.785f), 0.0f, std::sin(static_cast<float>(i) * 0.785f)) *
                                              (2.5f * m_worldScale);
        if (hydro.waterDepthAt(feet + offset) > 0.001f) ++wetPoints;
    }
    in.puddles = static_cast<float>(wetPoints) / 9.0f;
    in.runoff = hydro.flowNear(feet, 6.0f);
    for (const weather::DrainPoint& d : hydro.drains()) {
        audio::WeatherAudioDrain drain;
        drain.position = d.position;
        drain.inflow = d.inflow;
        drain.capacity = d.capacity;
        drain.gutter = d.kind == weather::DrainPoint::Kind::Gutter || d.kind == weather::DrainPoint::Kind::Downspout;
        in.drains.push_back(drain);
    }
    m_weatherAudio.update(dt, listener, in, m_weather.strikes());
}

void Application::uiWeather() {
    gfx::WeatherRenderOptions& options = m_settings.weather;
    const gfx::WeatherRenderer& renderer = m_renderer->weatherRenderer();
    ImGui::Checkbox("Weather (procedural sky, clouds, rain)", &options.enabled);
    weatherHelp("Replaces the HDR environment with a physically based atmosphere and volumetric clouds, and adds cloud shadows, "
                "wet surfaces, puddles, drainage and precipitation. Full effect in the path tracer; the rasterizer gets the sky, "
                "clouds, sun colour, aerial perspective and precipitation, but no cloud shadows or wet materials.");
    if (!renderer.available()) ImGui::TextColored(ImVec4(1.0f, 0.5f, 0.3f, 1.0f), "Weather renderer %s", renderer.status().c_str());
    if (!options.enabled) {
        ImGui::TextDisabled("Off: the HDR environment lights the scene.");
        return;
    }
    const weather::WeatherFrame& f = m_weather.frame();
    weather::WeatherParams p = m_weather.target();
    bool changed = false;

    // --- presets --------------------------------------------------------------------------------
    ImGui::SeparatorText("Preset");
    const char* current = weather::presetName(static_cast<weather::WeatherPreset>(m_uiWeatherPreset));
    if (ImGui::BeginCombo("Weather preset", current)) {
        for (int i = 0; i < static_cast<int>(weather::WeatherPreset::Count); ++i)
            if (ImGui::Selectable(weather::presetName(static_cast<weather::WeatherPreset>(i)), i == m_uiWeatherPreset)) m_uiWeatherPreset = i;
        ImGui::EndCombo();
    }
    if (ImGui::Button("Transition")) m_weather.transitionToPreset(static_cast<weather::WeatherPreset>(m_uiWeatherPreset));
    ImGui::SameLine();
    if (ImGui::Button("Apply instantly")) {
        weather::WeatherParams target = weather::presetParams(static_cast<weather::WeatherPreset>(m_uiWeatherPreset));
        target.audioVolume = p.audioVolume;
        m_weather.setParams(target);
        m_renderer->weatherRenderer().resetHistory();
        p = target;
    }
    ImGui::SameLine();
    if (ImGui::Button("Golden hour showcase")) {
        m_uiWeatherPreset = static_cast<int>(weather::WeatherPreset::GoldenHourCumulonimbus);
        m_weather.setParams(weather::presetParams(weather::WeatherPreset::GoldenHourCumulonimbus));
        m_renderer->weatherRenderer().resetHistory();
        p = m_weather.target();
    }
    if (f.transitioning) ImGui::ProgressBar(f.transitionProgress, ImVec2(-1.0f, 0.0f), "transition");
    changed |= ImGui::SliderFloat("Transition duration (s)", &p.transitionSeconds, 0.0f, 120.0f, "%.0f");

    // --- sun and time ----------------------------------------------------------------------------
    ImGui::SeparatorText("Sun and time");
    bool fromClock = p.sunFromTime > 0.5f;
    if (ImGui::Checkbox("Sun from time of day", &fromClock)) {
        p.sunFromTime = fromClock ? 1.0f : 0.0f;
        changed = true;
    }
    if (fromClock) {
        changed |= ImGui::SliderFloat("Time of day (h)", &p.timeOfDay, 0.0f, 24.0f, "%.2f");
        changed |= ImGui::SliderFloat("Latitude", &p.latitude, -66.0f, 66.0f, "%.1f deg");
    } else {
        changed |= ImGui::SliderFloat("Sun elevation", &p.sunElevation, -8.0f, 90.0f, "%.1f deg");
        changed |= ImGui::SliderFloat("Sun azimuth", &p.sunAzimuth, 0.0f, 360.0f, "%.0f deg");
    }
    changed |= ImGui::SliderFloat("Sun path rotation", &p.sunAzimuthOffset, 0.0f, 360.0f, "%.0f deg");
    ImGui::SliderFloat("Time flow (h/s)", &m_weatherTimeFlow, 0.0f, 0.5f, "%.3f");
    ImGui::Checkbox("Freeze weather animation", &m_weatherFrozen);
    weatherHelp("Stops clouds, wind, rain animation, lightning and the hydrology - for converged reference renders.");
    ImGui::Text("Sun: elevation %.1f deg, irradiance %.1f / %.1f / %.1f", f.sunElevation, f.sunIrradiance.r, f.sunIrradiance.g,
                f.sunIrradiance.b);

    // --- clouds ----------------------------------------------------------------------------------
    ImGui::SeparatorText("Clouds");
    changed |= ImGui::SliderFloat("Cloud type", &p.cloudType, 0.0f, 1.0f, p.cloudType < 0.3f ? "%.2f stratus" : p.cloudType < 0.7f ? "%.2f cumulus" : "%.2f cumulonimbus");
    changed |= ImGui::SliderFloat("Coverage", &p.cloudCoverage, 0.0f, 1.0f);
    changed |= ImGui::SliderFloat("Density", &p.cloudDensity, 0.1f, 3.0f);
    changed |= ImGui::SliderFloat("Cloud base (m)", &p.cloudBase, 200.0f, 5000.0f, "%.0f");
    changed |= ImGui::SliderFloat("Cloud top (m)", &p.cloudTop, 1000.0f, 15000.0f, "%.0f");
    changed |= ImGui::SliderFloat("Convective development", &p.convection, 0.0f, 1.0f);
    changed |= ImGui::SliderFloat("Erosion", &p.erosion, 0.0f, 1.0f);
    changed |= ImGui::SliderFloat("Anvil", &p.anvil, 0.0f, 1.0f);
    changed |= ImGui::SliderFloat("Cell size", &p.cloudScale, 0.3f, 3.0f);
    changed |= ImGui::SliderFloat("Cirrus", &p.cirrus, 0.0f, 1.0f);
    // Cloud layers and their form (atmosphere overhaul 2026-12-02).
    changed |= ImGui::SliderFloat("Band stretch", &p.cloudStretch, 1.0f, 8.0f, "%.1f x");
    weatherHelp("Elongation of the primary layer's clouds along the band axis: rolls, bands and streets of stratocumulus / altocumulus.");
    changed |= ImGui::SliderFloat("Band direction", &p.cloudBandDirection, 0.0f, 360.0f, "%.0f deg");
    changed |= ImGui::SliderFloat("Base undulation", &p.cloudUndulation, 0.0f, 500.0f, "%.0f m");
    weatherHelp("Depth of the rolls of the base: their sun-facing slopes catch a grazing twilight sun (lit undersides).");
    changed |= ImGui::SliderFloat("Deck edge", &p.deckEdge, 0.0f, 120.0f, p.deckEdge > 0.0f ? "%.0f km" : "none");
    weatherHelp("The water-cloud layers end this far towards the sun's azimuth (edge of the sheet): the twilight sky stays open there and a low sun shines under the deck.");
    if (ImGui::TreeNode("Mid-level layer (altocumulus / altostratus)")) {
        changed |= ImGui::SliderFloat("Mid coverage", &p.midCoverage, 0.0f, 1.0f);
        changed |= ImGui::SliderFloat("Mid base", &p.midBase, 2000.0f, 7000.0f, "%.0f m");
        changed |= ImGui::SliderFloat("Mid top", &p.midTop, 2200.0f, 8000.0f, "%.0f m");
        changed |= ImGui::SliderFloat("Mid type", &p.midType, 0.0f, 0.6f, p.midType < 0.2f ? "%.2f altostratus" : "%.2f altocumulus");
        changed |= ImGui::SliderFloat("Mid density", &p.midDensity, 0.1f, 2.0f);
        changed |= ImGui::SliderFloat("Mid stretch", &p.midStretch, 1.0f, 8.0f, "%.1f x");
        changed |= ImGui::SliderFloat("Mid undulation", &p.midUndulation, 0.0f, 400.0f, "%.0f m");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Cirrus layer and winds aloft")) {
        changed |= ImGui::SliderFloat("Cirrus base", &p.cirrusBase, 6000.0f, 12000.0f, "%.0f m");
        changed |= ImGui::SliderFloat("Cirrus thickness", &p.cirrusThickness, 200.0f, 3000.0f, "%.0f m");
        changed |= ImGui::SliderFloat("Cirrus stretch", &p.cirrusStretch, 1.0f, 12.0f, "%.1f x");
        changed |= ImGui::SliderFloat("Wind aloft (5 km)", &p.windAloftSpeed, 0.0f, 50.0f, "%.1f m/s");
        changed |= ImGui::SliderFloat("Wind aloft direction", &p.windAloftDirection, 0.0f, 360.0f, "%.0f deg");
        weatherHelp("Every layer drifts with the wind at its own altitude; the difference across a layer tilts its columns (shear).");
        ImGui::TreePop();
    }
    {
        int q = static_cast<int>(options.skyQuality);
        const char* names[] = {"low", "medium", "high", "ultra", "reference"};
        if (ImGui::Combo("Sky quality preset", &q, names, 5)) gfx::applySkyQuality(options, static_cast<gfx::SkyQuality>(q));
        weatherHelp("Sets the march budgets, the sky view resolution (1/4, 1/2, full) and quarter-rate marching. 'reference' integrates "
                    "everything explicitly at full resolution (no sky-view LUT) for comparisons with a static camera - ~7 fps at 1080p.");
    }
    int steps = static_cast<int>(options.viewSteps), light = static_cast<int>(options.lightSteps), cube = static_cast<int>(options.cubeSteps);
    if (ImGui::SliderInt("Scattering quality (view steps)", &steps, 16, 192)) options.viewSteps = static_cast<uint32_t>(steps);
    if (ImGui::SliderInt("Light steps", &light, 2, 8)) options.lightSteps = static_cast<uint32_t>(light);
    if (ImGui::SliderInt("Lighting cube steps", &cube, 8, 96)) options.cubeSteps = static_cast<uint32_t>(cube);
    ImGui::Checkbox("Quarter-rate sky (temporal fill)", &options.quarterRate);
    weatherHelp("Marches one pixel of each 2 x 2 block of the half-resolution sky per frame and fills the rest from the "
                "reprojected history: about 4x cheaper, slightly softer during fast turns.");
    {
        static const char* labels[] = {"Off",
                                       "Cloud coverage and type (sky)",
                                       "Cloud march steps (sky)",
                                       "Temporal history (sky)",
                                       "Volumetric light / god rays",
                                       "Rain exposure and shelter",
                                       "Surface wetness",
                                       "Water runoff direction",
                                       "Drips below edges",
                                       "Cloud transmittance of the sun",
                                       "Atmospheric extinction (air, rain, snow)",
                                       "Cloud optical depth (sky)",
                                       "Stars only",
                                       "Milky Way only",
                                       "Moon only",
                                       "Artificial skyglow only",
                                       "Direct light only (raster)",
                                       "Indirect / sky light only (raster)"};
        static_assert(std::size(labels) == static_cast<size_t>(gfx::WeatherDebugView::Count));
        int view = static_cast<int>(options.debugView);
        if (ImGui::Combo("Diagnostic view", &view, labels, static_cast<int>(std::size(labels))))
            options.debugView = static_cast<gfx::WeatherDebugView>(view);
        weatherHelp("Replaces the image by a weather quantity. Sky: weather map at the cloud layer (hue: blue stratus, green "
                    "stratocumulus, yellow cumulus, red cumulonimbus), march iterations (heat), history (green: marched this "
                    "frame, brighter = larger temporal correction; blue: filled from history), the haze alone with cloud shadows. "
                    "Surfaces: green rain reaches, blue sheltered ground (cyan: wind-driven rain reaches it), red covered and dry; "
                    "wetness heat map with standing water in blue; flow direction as hue and speed as brightness, wall rivulets "
                    "in cyan; drip rate below edges. Lighting: the clouds' transmittance of the sun's beam (heat, black 0 .. white 1) "
                    "at the surfaces and below the cloud base, 1 - transmittance of the air along the view ray, the clouds' optical "
                    "depth along the view ray (log heat, white ~300). Not saved with the settings.");
    }

    // --- wind ---------------------------------------------------------------------------------------
    ImGui::SeparatorText("Wind");
    changed |= ImGui::SliderFloat("Wind speed (m/s)", &p.windSpeed, 0.0f, 30.0f, "%.1f");
    changed |= ImGui::SliderFloat("Wind direction", &p.windDirection, 0.0f, 360.0f, "%.0f deg");
    changed |= ImGui::SliderFloat("Gustiness", &p.gustiness, 0.0f, 1.0f);

    // --- precipitation and water ----------------------------------------------------------------------
    ImGui::SeparatorText("Rain, surfaces and drainage");
    changed |= ImGui::SliderFloat("Rain intensity (mm/h)", &p.rainIntensity, 0.0f, 60.0f, "%.1f");
    changed |= ImGui::SliderFloat("Snow", &p.snowIntensity, 0.0f, 1.0f);
    bool forceWetness = p.wetnessOverride >= 0.0f;
    if (ImGui::Checkbox("Override surface wetness", &forceWetness)) {
        p.wetnessOverride = forceWetness ? 0.5f : -1.0f;
        changed = true;
    }
    if (forceWetness) changed |= ImGui::SliderFloat("Surface wetness", &p.wetnessOverride, 0.0f, 1.0f);
    changed |= ImGui::SliderFloat("Puddle accumulation", &p.puddleAmount, 0.0f, 3.0f);
    changed |= ImGui::SliderFloat("Drainage intensity", &p.drainageIntensity, 0.0f, 5.0f);
    changed |= ImGui::SliderFloat("Hydrology time scale", &p.hydrologyTimeScale, 1.0f, 240.0f, "%.0fx");
    ImGui::Checkbox("Precipitation streaks / splashes", &options.precipitation);
    ImGui::SameLine();
    ImGui::Checkbox("Wet materials", &options.surfaces);
    ImGui::SliderFloat("Streak visibility", &options.streakVisibility, 0.0f, 12.0f, "%.1f");
    weatherHelp("1 = the photometric opacity of a motion-blurred drop (diameter / streak length). Cameras show more because drops "
                "catch lights; the default 4 is a deliberate visibility boost.");
    ImGui::SliderFloat("Camera exposure (s)", &options.exposureTime, 1.0f / 500.0f, 1.0f / 15.0f, "%.4f");
    if (ImGui::Button("Dry everything")) m_weather.hydrology().requestReset();
    const weather::HydrologyStats hs = m_weather.hydrology().stats();
    if (hs.width > 0) {
        ImGui::Text("Grid %u x %u (%.2f m cells), %u exposed cells", hs.width, hs.height, hs.cellSize, hs.exposedCells);
        ImGui::Text("Wet %.0f %%, puddles %.1f %%, max depth %.1f mm, standing %.2f m3", hs.wetArea * 100.0f, hs.puddleArea * 100.0f,
                    hs.maxDepthMm, hs.totalVolume);
        ImGui::Text("Drains %.2f l/s, drained %.2f m3, evaporated %.2f m3, step %.2f ms", hs.drainInflow * 1000.0f, hs.drainedVolume,
                    hs.evaporatedVolume, hs.lastStepMs);
        ImGui::Text("Sheltered ground: %u cells, %.0f %% wet, %.0f %% of the rain reaches it, standing %.2f m3; drips %.2f l/s",
                    hs.shelteredCells, hs.shelteredWetArea * 100.0f, hs.shelteredRainShare * 100.0f, hs.shelteredVolume,
                    hs.dripRate * 1000.0f);
    } else {
        ImGui::TextDisabled("Hydrology grid not built (needs the collision world).");
    }
    ImGui::TextDisabled("Drains: %s", weatherConfigFile("_drains.txt").filename().string().c_str());
    weatherHelp("Authored drainage points: one per line '<kind> x y z radius_m capacity_l_per_s' in assets/weather_config. Kinds: "
                "street_drain gutter downspout channel sewer_inlet. None are invented for the bundled scenes.");

    // --- atmosphere --------------------------------------------------------------------------------------
    ImGui::SeparatorText("Atmosphere");
    changed |= ImGui::SliderFloat("Turbidity", &p.turbidity, 1.0f, 10.0f);
    changed |= ImGui::SliderFloat("Fog density (1/km)", &p.fogDensity, 0.0f, 10.0f, "%.2f");
    changed |= ImGui::SliderFloat("Fog height (m)", &p.fogHeight, 10.0f, 1000.0f, "%.0f");
    changed |= ImGui::SliderFloat("Sun intensity", &p.sunIntensity, 0.2f, 3.0f);
    bool autoExposure = p.autoExposure > 0.5f;
    if (ImGui::Checkbox("Auto exposure", &autoExposure)) {
        p.autoExposure = autoExposure ? 1.0f : 0.0f;
        changed = true;
    }
    changed |= ImGui::SliderFloat("Exposure compensation (EV)", &p.exposureCompensation, -4.0f, 4.0f, "%+.1f");
    changed |= ImGui::SliderFloat("Exposure adaptation", &p.exposureAdaptation, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("Scene lamps (lm)", &m_settings.lampLumens, 0.0f, 20000.0f, "%.0f lm", ImGuiSliderFlags_Logarithmic);
    weatherHelp("Luminous flux of scene lights without an authored intensity (Sponza's lanterns): 600 lm ~ a 40-60 W bulb. "
                "Photometric, the same day and night (also in the Lighting tab).");
    weatherHelp("Share of a change in scene illuminance (log2) that auto exposure compensates: 0 = fixed exposure (a storm is as "
                "dark as the physics makes it), 1 = a camera meter that cancels it. An artistic control, separate from the lighting.");
    ImGui::Text("Weather exposure %+.2f EV (meter key %.3f), total %+.2f EV", f.exposureEv, f.meteredIlluminance,
                m_settings.exposureEv + f.exposureEv);

    // --- night sky ------------------------------------------------------------------------------------
    ImGui::SeparatorText("Night sky");
    {
        int date[3] = {static_cast<int>(p.year), static_cast<int>(p.month), static_cast<int>(p.day)};
        if (ImGui::InputInt3("Date (Y M D)", date)) {
            p.year = static_cast<float>(std::clamp(date[0], 1900, 2100));
            p.month = static_cast<float>(std::clamp(date[1], 1, 12));
            p.day = static_cast<float>(std::clamp(date[2], 1, 31));
            changed = true;
        }
        changed |= ImGui::SliderFloat("UTC offset of the clock (h)", &p.utcOffset, -12.0f, 14.0f, "%+.1f");
        changed |= ImGui::SliderFloat("Longitude", &p.longitude, -180.0f, 180.0f, "%.2f deg");
        changed |= ImGui::SliderFloat("Latitude##night", &p.latitude, -89.0f, 89.0f, "%.2f deg");
        changed |= ImGui::SliderFloat("Observer elevation (m)", &p.observerElevation, 0.0f, 5000.0f, "%.0f");
        changed |= ImGui::SliderFloat("Bortle class", &p.bortle, 1.0f, 9.0f, "%.1f");
        weatherHelp("Light pollution: the class sets the artificial zenith sky brightness (mag/arcsec^2) in reference air; the "
                    "renderer scatters that light in the actual air (haze, fog and rain brighten it, cloud bases reflect it).");
        changed |= ImGui::SliderFloat("Skyglow intensity", &p.skyglowScale, 0.0f, 5.0f, "%.2fx");
        changed |= ImGui::SliderFloat("Skyglow colour (K)", &p.skyglowTemperature, 1800.0f, 6500.0f, "%.0f K");
        weatherHelp("~2000 K high-pressure sodium, 3000-4000 K LED street lighting.");
        ImGui::Checkbox("Moon disc", &options.moon);
        ImGui::SameLine();
        ImGui::Checkbox("Stars", &options.stars);
        ImGui::SameLine();
        ImGui::Checkbox("Milky Way", &options.milkyWay);
        ImGui::SameLine();
        ImGui::Checkbox("Night vision", &options.nightVision);
        weatherHelp("Visibility toggles remove a component from the image only (moonlight still lights the scene). Night vision: "
                    "the eye's mesopic / scotopic response in the tone mapping (desaturation below ~3 cd/m^2), a perceptual "
                    "model applied after the radiometry.");
        const astro::SkyState& sky = f.sky;
        int y, mo;
        double dd;
        astro::calendarDate(f.julianDayUt, y, mo, dd);
        const double hoursUt = (dd - std::floor(dd)) * 24.0;
        ImGui::Text("UTC %04d-%02d-%02d %02d:%02d, JD %.4f, local sidereal time %.3f h", y, mo, static_cast<int>(dd), static_cast<int>(hoursUt),
                    static_cast<int>((hoursUt - std::floor(hoursUt)) * 60.0), f.julianDayUt, sky.lstDeg / 15.0);
        ImGui::Text("Sun: altitude %.2f deg (apparent %.2f), azimuth %.1f deg", sky.sunAltitudeDeg, sky.sunApparentAltitudeDeg, sky.sunAzimuthDeg);
        ImGui::Text("Moon: altitude %.2f deg, azimuth %.1f deg, distance %.0f km, diameter %.3f deg", sky.moonApparentAltitudeDeg, sky.moonAzimuthDeg,
                    sky.moonTopoDistanceKm, 2.0 * sky.moonAngularRadiusDeg);
        ImGui::Text("Moon phase: %.1f %% lit, %s, phase angle %.1f deg, V %.2f; libration l %+.2f b %+.2f deg", sky.moonIlluminatedFraction * 100.0,
                    sky.moonWaxing ? "waxing" : "waning", sky.moonPhaseAngleDeg, sky.moonMagnitude, sky.moonOrientation.librationLongitudeDeg,
                    sky.moonOrientation.librationLatitudeDeg);
        const auto lumv = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
        ImGui::Text("Moonlight: %.4f lux outside the air, %.4f lux on the ground (horizontal, clear air)",
                    lumv(f.moonIrradiance) * astro::kLuxPerUnit, lumv(f.moonAtGround) * std::max(f.moonDirection.y, 0.0f) * astro::kLuxPerUnit);
        ImGui::Text("Key light: %s (casts the shadows)", f.keyLight == 0 ? "Sun" : "Moon");
        const float skyE = lumv(f.diffuseIrradiance) * static_cast<float>(astro::kLuxPerUnit);
        const float skyL = lumv(f.diffuseIrradiance) / 3.14159265f * static_cast<float>(astro::kLuxPerUnit);
        ImGui::Text("Sky: %.4g lux on the ground, mean %.3g cd/m^2 (%.2f mag/arcsec^2); artificial zenith %.2f mag/arcsec^2", skyE, skyL,
                    skyL > 0.0f ? -2.5f * std::log10(skyL / 10.8e4f) : 99.0f, f.artificialZenithMagnitude);
        ImGui::Text("Exposure %+.2f EV", m_settings.exposureEv + f.exposureEv);
    }

    // --- lighting diagnostics -----------------------------------------------------------------------
    // What the atmosphere and the clouds do to the light right now (measured by the GPU from what it
    // rendered once 'measured' shows; CPU estimates from the parameters before that).
    ImGui::SeparatorText("Lighting diagnostics");
    {
        const auto lum = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
        const float mu0 = std::max(f.sunDirection.y, 0.0f);
        ImGui::Text("Source: %s", f.gpuMeasured ? "measured on the GPU (sky cube SH, cloud statistics)" : "CPU estimate (no GPU readback yet)");
        ImGui::Text("Solar elevation %.2f deg, azimuth %.0f deg", f.sunElevation,
                    glm::degrees(std::atan2(-f.sunDirection.x, f.sunDirection.z)));
        ImGui::Text("Direct sun (normal incidence, after air / mist / rain): %.3f", lum(f.sunIrradiance));
        ImGui::Text("Cloud beam transmittance: here %.4f, region %.4f -> on the ground %.3f", f.directTransmittance, 1.0f - f.overcast,
                    lum(f.sunIrradiance) * mu0 * f.directTransmittance);
        ImGui::Text("Cloud optical depth: mean vertical %.1f (cloud columns %.1f), cover %.2f", f.cloudStats.tauMean, f.cloudStats.tauCloud,
                    f.cloudStats.cover);
        ImGui::Text("Diffuse transmittance of a cloud column %.3f", f.deckTransmittance);
        ImGui::Text("Diffuse sky light on the ground %.3f (clear sky would give %.3f)", lum(f.diffuseIrradiance), lum(f.skyIrradiance));
        ImGui::Text("Total illuminance on open ground %.3f", lum(f.groundIrradiance));
        const float extinctionKm = f.groundExtinction * 1000.0f;
        ImGui::Text("Extinction at the ground %.3f /km (rain %.3f, snow %.3f) -> visibility %.2f km", extinctionKm, f.rainExtinction * 1000.0f,
                    f.snowExtinction * 1000.0f, 3.912f / std::max(extinctionKm, 1e-3f));
        ImGui::Text("Rainfall %.1f mm/h, snow %.2f", f.rainIntensity, f.snowIntensity);
        ImGui::Text("Exposure %+.2f EV (weather %+.2f, manual %+.2f)", m_settings.exposureEv + f.exposureEv, f.exposureEv, m_settings.exposureEv);
    }

    // --- storm ------------------------------------------------------------------------------------------
    ImGui::SeparatorText("Storm");
    changed |= ImGui::SliderFloat("Lightning frequency (/min)", &p.lightningFrequency, 0.0f, 20.0f, "%.1f");
    if (ImGui::Button("Lightning now")) m_weather.triggerLightning();
    ImGui::SameLine();
    if (ImGui::Button("Close strike (800 m)")) m_weather.triggerLightning(800.0f);

    // --- audio ------------------------------------------------------------------------------------------
    ImGui::SeparatorText("Environmental audio");
    ImGui::SliderFloat("Weather audio volume", &m_weatherAudioVolume, 0.0f, 2.0f);
    if (m_weatherAudio.ready()) {
        const audio::WeatherAudioStats& as = m_weatherAudio.stats();
        ImGui::Text("Rain open %.2f, sheltered %.2f, light %.2f%s", as.rainOpenGain, as.rainShelteredGain, as.rainLightGain,
                    as.lightRainStandIn ? " (stand-in)" : "");
        ImGui::Text("Drains %.2f (%u voices), runoff %.2f, thunder %u (last %.0f m, %.1f s delay)", as.drainGain, as.activeDrainVoices,
                    as.runoffGain, as.thunderPlayed, as.lastThunderDistance, as.lastThunderDelay);
        if (ImGui::TreeNode("Recordings")) {
            for (const std::string& s : as.files) ImGui::BulletText("%s", s.c_str());
            if (!as.missing.empty()) {
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "Missing (silent until supplied in assets/audio/weather/<category>):");
                for (const std::string& s : as.missing) ImGui::BulletText("%s", s.c_str());
            }
            ImGui::TreePop();
        }
    } else {
        ImGui::TextDisabled("Weather audio not loaded (no device, or still decoding).");
    }

    // --- presets on disk --------------------------------------------------------------------------------
    ImGui::SeparatorText("Saved presets");
    ImGui::InputText("Name", m_weatherPresetName, sizeof(m_weatherPresetName));
    ImGui::SameLine();
    if (ImGui::Button("Save")) {
        const std::filesystem::path file = weatherPresetDirectory() / (std::string(m_weatherPresetName) + ".txt");
        m_weatherStatus = weather::saveParams(m_weather.target(), file) ? "Saved " + file.filename().string() : "Could not write " + file.string();
    }
    std::error_code ec;
    const std::filesystem::path dir = weatherPresetDirectory();
    if (std::filesystem::is_directory(dir, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (entry.path().extension() != ".txt") continue;
            const std::string name = entry.path().stem().string();
            if (ImGui::SmallButton(("Load##" + name).c_str())) {
                weather::WeatherParams loaded = m_weather.target();
                std::string error;
                if (weather::loadParams(entry.path(), loaded, &error)) {
                    m_weather.transitionTo(loaded);
                    m_weatherStatus = "Loaded " + name;
                } else {
                    m_weatherStatus = error;
                }
            }
            ImGui::SameLine();
            ImGui::TextUnformatted(name.c_str());
        }
    }
    if (!m_weatherStatus.empty()) ImGui::TextDisabled("%s", m_weatherStatus.c_str());
    ImGui::TextDisabled("GPU memory: %.1f MiB", static_cast<double>(renderer.memoryBytes()) / (1024.0 * 1024.0));

    if (changed) {
        m_weather.setParams(p);
        if (p.wetnessOverride >= 0.0f) m_weather.hydrology().requestUniformWetness(p.wetnessOverride);
    }
}

} // namespace core
