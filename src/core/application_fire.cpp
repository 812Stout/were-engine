// Volumetric fire integration: the scene's emitter entities, command-line options, the per-frame
// hand-over to the renderer, VDB export and the developer UI's Fire tab.
#include "core/application.h"
#include "core/log.h"
#include "debug/debug_draw.h"
#include "fire/vdb_frame.h"

#include <imgui.h>

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>

namespace core {

namespace {

void fireHelp(const char* text) {
    ImGui::SameLine();
    ImGui::TextDisabled("(?)");
    if (ImGui::BeginItemTooltip()) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 32.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }
}

bool findFirePreset(const std::string& id, fire::FirePreset& out) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(fire::FirePreset::Count); ++i)
        if (id == fire::firePresetName(static_cast<fire::FirePreset>(i))) {
            out = static_cast<fire::FirePreset>(i);
            return true;
        }
    return false;
}

} // namespace

// Emitters saved from the developer UI; they win over a file shipped beside the scene.
std::filesystem::path Application::fireConfigFile() const {
    return weatherPresetDirectory().parent_path() / "fire_config" / (m_scenePath.stem().string() + ".fire");
}

void Application::initFire() {
    if (m_options.fireQuality.empty()) return;
    bool found = false;
    for (uint32_t i = 0; i < static_cast<uint32_t>(fire::FireQuality::Count); ++i)
        if (m_options.fireQuality == fire::fireQualityName(static_cast<fire::FireQuality>(i))) {
            fire::applyFireQuality(m_settings.fire, static_cast<fire::FireQuality>(i));
            found = true;
        }
    if (!found) LOG_WARN("fire", "Unknown fire quality '{}' (low, medium, high, ultra, cinematic)", m_options.fireQuality);
}

// Where a new fire goes: the ground in the middle of the view.
glm::vec3 Application::fireSpawnPoint() const {
    const float reach = 60.0f * m_worldScale;
    explore::RayHit hit;
    glm::vec3 point = m_camera.position + m_camera.forward() * (5.0f * m_worldScale);
    if (m_collision.valid() && m_collision.raycast(m_camera.position, m_camera.forward(), reach, hit)) point = hit.position + hit.normal * (0.3f * m_worldScale);
    if (m_collision.valid() && m_collision.raycast(point, glm::vec3(0.0f, -1.0f, 0.0f), reach, hit)) point = hit.position;
    return point;
}

void Application::loadSceneFires() {
    m_fireEmitters.clear();
    m_uiFireEmitter = 0;
    if (m_options.fireSpec == "off") {
        m_settings.fire.enabled = false;
        return;
    }
    std::error_code ec;
    std::string error;
    fire::FirePreset preset;
    std::filesystem::path file;
    if (!m_options.fireSpec.empty() && findFirePreset(m_options.fireSpec, preset)) {
        fire::FireEmitter emitter = fire::presetEmitter(preset);
        emitter.id = fire::newEmitterId();
        emitter.position = fireSpawnPoint();
        m_fireEmitters.push_back(std::move(emitter));
        m_fireNeedsPlacing = !m_options.fireAt;
    } else if (!m_options.fireSpec.empty()) {
        file = m_options.fireSpec;
    } else if (std::filesystem::exists(fireConfigFile(), ec)) {
        file = fireConfigFile();
    } else {
        std::filesystem::path beside = m_scenePath;
        beside.replace_extension(".fire");
        if (std::filesystem::exists(beside, ec)) file = beside;
    }
    if (!file.empty()) {
        if (fire::loadEmitters(file, m_fireEmitters, &error)) LOG_INFO("fire", "{} fire emitter(s) from '{}'", m_fireEmitters.size(), file.string());
        else LOG_WARN("fire", "Fire emitters not loaded: {}", error);
    }
    if (!m_options.fireVdb.empty()) {
        fire::FireEmitter emitter;
        emitter.id = fire::newEmitterId();
        emitter.name = m_options.fireVdb.stem().string();
        emitter.source = fire::FireSource::VdbSequence;
        emitter.path = m_options.fireVdb;
        emitter.zUp = !m_options.fireVdbYUp;
        emitter.position = fireSpawnPoint();
        m_fireNeedsPlacing = m_fireNeedsPlacing || !m_options.fireAt;
        m_fireEmitters.push_back(std::move(emitter));
    }
    if (m_options.fireAt && !m_fireEmitters.empty())
        m_fireEmitters.back().position = glm::vec3((*m_options.fireAt)[0], (*m_options.fireAt)[1], (*m_options.fireAt)[2]);
    if (m_fireEmitters.size() > fire::kMaxFireVolumes)
        LOG_WARN("fire", "{} emitters: only the first {} enabled ones are rendered", m_fireEmitters.size(), fire::kMaxFireVolumes);
}

void Application::updateFire(float dt) {
    if (m_fireNeedsPlacing) { // the start camera is known only once the loop runs
        m_fireNeedsPlacing = false;
        for (fire::FireEmitter& emitter : m_fireEmitters)
            if (m_options.fireSpec.empty() || emitter.source == fire::FireSource::VdbSequence || m_fireEmitters.size() == 1)
                emitter.position = fireSpawnPoint();
    }
    for (fire::FireEmitter& emitter : m_fireEmitters) fire::sanitize(emitter);
    m_settings.fire.emitters = &m_fireEmitters;
    // Automated runs step a fixed time per frame: the same frame shows the same flame.
    m_settings.fire.deltaTime = m_options.exitAfterFrames > 0 ? 1.0f / 60.0f : dt;
    m_settings.fire.paused = m_firePaused || m_options.fireFreeze;
    if (m_options.fireFreeze && m_fireFreezeWarmup < m_options.fireWarmupFrames) { // let it burn first
        ++m_fireFreezeWarmup;
        m_settings.fire.paused = false;
    }
    m_settings.fire.resetCounter = m_fireResetCounter;
    if (m_fireShowBoxes)
        for (const fire::FireEmitter& emitter : m_fireEmitters) {
            if (!emitter.enabled || emitter.source != fire::FireSource::Simulation) continue;
            const float s = emitter.scale * m_worldScale;
            core::AABB box;
            box.min = glm::vec3(-0.5f * emitter.size.x, 0.0f, -0.5f * emitter.size.z) * s;
            box.max = glm::vec3(0.5f * emitter.size.x, emitter.size.y, 0.5f * emitter.size.z) * s;
            const glm::mat4 transform =
                glm::rotate(glm::translate(glm::mat4(1.0f), emitter.position), glm::radians(emitter.yaw), glm::vec3(0.0f, 1.0f, 0.0f));
            dbg::debugDraw().orientedBox(transform, box, dbg::colors::Orange);
        }
    if (!m_options.fireBakeDirectory.empty()) bakeFireFrame();
}

// --fire-bake: every simulated frame of the first simulated emitter as an OpenVDB file. The result
// plays back as a sequence, and opens in Blender or Houdini.
void Application::bakeFireFrame() {
    for (const fire::FireEmitter& emitter : m_fireEmitters) {
        if (!emitter.enabled || emitter.source != fire::FireSource::Simulation) continue;
        if (++m_fireBakeSkip % 2 != 0) return; // 60 simulated frames per second -> 30 files
        glm::ivec3 dims;
        float cell = 0.0f;
        std::vector<glm::vec3> data;
        if (!m_renderer->fireRenderer().readSimulation(emitter, dims, cell, data)) return;
        std::error_code ec;
        std::filesystem::create_directories(m_options.fireBakeDirectory, ec);
        std::string error;
        const std::filesystem::path file = m_options.fireBakeDirectory / std::format("fire_{:04}.vdb", ++m_fireBakeFrame);
        const glm::vec3 origin(-0.5f * static_cast<float>(dims.x) * cell, 0.0f, -0.5f * static_cast<float>(dims.z) * cell);
        if (!fire::writeVdbFrame(file, dims, cell, origin, data, emitter.ambientTemperature, error)) {
            LOG_ERROR("fire", "Bake stopped: {}", error);
            m_options.fireBakeDirectory.clear();
        } else if (m_fireBakeFrame == 1 || m_fireBakeFrame % 30 == 0) {
            LOG_INFO("fire", "Baked {}", file.string());
        }
        return;
    }
    LOG_ERROR("fire", "Nothing to bake: no simulated fire in the scene");
    m_options.fireBakeDirectory.clear();
}

void Application::uiFire() {
    fire::FireSettings& s = m_settings.fire;
    gfx::FireRenderer& renderer = m_renderer->fireRenderer();
    ImGui::TextWrapped("Volumetric fire and smoke: %s", renderer.status().c_str());
    if (!renderer.available()) return;

    ImGui::Checkbox("Fire enabled", &s.enabled);
    ImGui::SameLine();
    ImGui::Checkbox("Pause", &m_firePaused);
    ImGui::SameLine();
    if (ImGui::Button("Restart")) ++m_fireResetCounter;
    ImGui::SameLine();
    ImGui::Checkbox("Show boxes", &m_fireShowBoxes);

    ImGui::SeparatorText("Quality");
    int quality = static_cast<int>(s.quality);
    const char* qualities[] = {"low", "medium", "high", "ultra", "cinematic"};
    if (ImGui::Combo("Preset", &quality, qualities, static_cast<int>(std::size(qualities))))
        fire::applyFireQuality(s, static_cast<fire::FireQuality>(quality));
    fireHelp("Ray march resolution and steps, light grid, simulation resolution and pressure iterations. 'cinematic' is the highest: "
             "256 cells along the longest side of every simulated fire, 448 march steps.");
    if (ImGui::TreeNode("Advanced")) {
        const auto slider = [](const char* label, uint32_t& value, int lo, int hi) {
            int v = static_cast<int>(value);
            if (ImGui::SliderInt(label, &v, lo, hi)) value = static_cast<uint32_t>(v);
        };
        slider("March resolution divisor", s.renderDivisor, 1, 2);
        slider("March steps", s.maxSteps, 16, 1024);
        ImGui::SliderFloat("Step (voxels)", &s.stepVoxels, 0.1f, 4.0f, "%.2f");
        slider("Light grid", s.lightGrid, 16, 128);
        slider("Light steps", s.lightSteps, 4, 64);
        slider("Simulation resolution", m_uiFireResolution, 32, 384);
        if (ImGui::IsItemDeactivatedAfterEdit()) s.simResolution = m_uiFireResolution;
        else if (!ImGui::IsItemActive()) m_uiFireResolution = s.simResolution;
        fireHelp("Cells along the longest side of the box. Every simulation restarts when it changes.");
        slider("Pressure iterations", s.pressureIterations, 8, 160);
        slider("Substeps", s.simSubsteps, 1, 4);
        slider("Shadow ray steps", s.shadowRaySteps, 4, 64);
        slider("Streaming budget (MiB)", s.streamBudgetMiB, 64, 4000);
        fireHelp("Video memory for VDB frames; allocated when the first sequence plays.");
        slider("Frames loaded ahead", s.streamAhead, 1, 64);
        ImGui::TreePop();
    }
    ImGui::Checkbox("Light the scene", &s.lightScene);
    ImGui::SameLine();
    ImGui::Checkbox("Smoke shadows", &s.castSmokeShadows);
    ImGui::Checkbox("Heat haze", &s.distortion);
    ImGui::SameLine();
    ImGui::Checkbox("Temporal", &s.temporal);
    ImGui::SameLine();
    ImGui::Checkbox("Denoise", &s.denoise);
    ImGui::SliderFloat("History", &s.historyBlend, 0.0f, 0.98f, "%.2f");

    ImGui::SeparatorText("Emitters");
    ImGui::BeginDisabled(m_fireEmitters.size() >= fire::kMaxFireVolumes);
    for (uint32_t i = 0; i < static_cast<uint32_t>(fire::FirePreset::Count); ++i) {
        const auto preset = static_cast<fire::FirePreset>(i);
        if (i % 3 != 0) ImGui::SameLine();
        if (ImGui::Button(std::format("+ {}", fire::firePresetName(preset)).c_str())) {
            fire::FireEmitter emitter = fire::presetEmitter(preset);
            emitter.id = fire::newEmitterId();
            emitter.position = fireSpawnPoint();
            m_fireEmitters.push_back(std::move(emitter));
            m_uiFireEmitter = static_cast<int>(m_fireEmitters.size()) - 1;
        }
    }
    ImGui::EndDisabled();
    if (ImGui::Button("Save for this scene")) {
        std::error_code ec;
        std::filesystem::create_directories(fireConfigFile().parent_path(), ec);
        std::string error;
        m_fireStatus = fire::saveEmitters(fireConfigFile(), m_fireEmitters, &error) ? "saved to " + fireConfigFile().string() : error;
    }
    ImGui::SameLine();
    if (ImGui::Button("Reload")) loadSceneFires();
    if (!m_fireStatus.empty()) ImGui::TextWrapped("%s", m_fireStatus.c_str());

    const std::vector<gfx::FireRenderer::VolumeInfo> info = renderer.volumeInfo();
    for (size_t i = 0; i < m_fireEmitters.size(); ++i) {
        ImGui::PushID(static_cast<int>(m_fireEmitters[i].id));
        ImGui::Checkbox("##on", &m_fireEmitters[i].enabled);
        ImGui::SameLine();
        if (ImGui::Selectable(m_fireEmitters[i].name.c_str(), m_uiFireEmitter == static_cast<int>(i))) m_uiFireEmitter = static_cast<int>(i);
        for (const auto& volume : info)
            if (volume.emitterId == m_fireEmitters[i].id) ImGui::TextDisabled("      %s, %.0f MiB", volume.text.c_str(), static_cast<double>(volume.bytes) / 1048576.0);
        ImGui::PopID();
    }
    ImGui::TextDisabled("Fire uses %.0f MiB of video memory (sequence pool %.0f of %.0f MiB used%s)",
                        static_cast<double>(renderer.memoryBytes()) / 1048576.0, static_cast<double>(renderer.vdbResidentBytes()) / 1048576.0,
                        static_cast<double>(renderer.vdbPoolBytes()) / 1048576.0, renderer.streamIdle() ? "" : ", loading");

    if (m_uiFireEmitter < 0 || m_uiFireEmitter >= static_cast<int>(m_fireEmitters.size())) return;
    fire::FireEmitter& e = m_fireEmitters[static_cast<size_t>(m_uiFireEmitter)];
    ImGui::PushID(static_cast<int>(e.id));
    ImGui::SeparatorText(e.name.c_str());
    char name[64];
    std::snprintf(name, sizeof(name), "%s", e.name.c_str());
    if (ImGui::InputText("Name", name, sizeof(name))) e.name = name;
    int source = static_cast<int>(e.source);
    const char* sources[] = {"GPU simulation", "VDB sequence"};
    if (ImGui::Combo("Source", &source, sources, 2)) e.source = static_cast<fire::FireSource>(source);
    ImGui::DragFloat3("Position", &e.position.x, 0.02f);
    ImGui::SameLine();
    if (ImGui::Button("Here")) e.position = fireSpawnPoint();
    ImGui::SliderFloat("Yaw", &e.yaw, -180.0f, 180.0f, "%.0f deg");
    ImGui::SliderFloat("Scale", &e.scale, 0.05f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Animation speed", &e.animationSpeed, 0.0f, 4.0f, "%.2f");

    ImGui::SeparatorText("Appearance");
    ImGui::SliderFloat("Emission intensity", &e.intensity, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    fireHelp("1 = physical: the black body radiation of the field's temperature.");
    ImGui::SliderFloat("Temperature scale", &e.temperatureScale, 0.25f, 2.0f, "%.2f");
    ImGui::SliderFloat("Temperature offset (K)", &e.temperatureOffset, -800.0f, 800.0f, "%.0f");
    ImGui::SliderFloat("Flame soot (1/m)", &e.sootAbsorption, 0.0f, 60.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    fireHelp("How much soot glows in the flame. More makes it brighter and more opaque.");
    ImGui::SliderFloat("Smoke density", &e.densityScale, 0.0f, 10.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("Smoke extinction (1/m)", &e.smokeExtinction, 0.0f, 60.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
    ImGui::ColorEdit3("Smoke albedo", &e.smokeAlbedo.x, ImGuiColorEditFlags_Float);
    ImGui::SliderFloat("Forward scattering", &e.anisotropy, -0.5f, 0.9f, "%.2f");
    ImGui::SliderFloat("Multiple scattering", &e.multipleScattering, 0.0f, 1.0f, "%.2f");
    ImGui::SliderFloat("Heat haze strength", &e.distortion, 0.0f, 8.0f, "%.2f");

    if (e.source == fire::FireSource::Simulation) {
        ImGui::SeparatorText("Simulation");
        ImGui::DragFloat3("Box (m)", &m_uiFireSize.x, 0.05f, 0.1f, 50.0f, "%.2f");
        if (ImGui::IsItemDeactivatedAfterEdit()) e.size = m_uiFireSize;
        else if (!ImGui::IsItemActive()) m_uiFireSize = e.size;
        ImGui::SliderFloat("Burner radius (m)", &e.burnerRadius, 0.02f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
        ImGui::SliderFloat("Fuel", &e.fuelRate, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Flame temperature (K)", &e.flameTemperature, 900.0f, 2600.0f, "%.0f");
        ImGui::SliderFloat("Burn rate (1/s)", &e.burnRate, 0.2f, 8.0f, "%.2f");
        fireHelp("How fast the fuel is used up: higher = shorter flames.");
        ImGui::SliderFloat("Cooling", &e.coolingRate, 0.0f, 5.0f, "%.2f");
        ImGui::SliderFloat("Smoke produced", &e.smokeYield, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat("Smoke dissipation (1/s)", &e.smokeDissipation, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Buoyancy", &e.buoyancy, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("Gas expansion", &e.expansion, 0.0f, 3.0f, "%.2f");
        ImGui::SliderFloat("Vorticity", &e.vorticity, 0.0f, 2.0f, "%.2f");
        ImGui::SliderFloat("Turbulence", &e.turbulence, 0.0f, 4.0f, "%.2f");
        ImGui::SliderFloat3("Wind (m/s)", &e.wind.x, -6.0f, 6.0f, "%.1f");
    } else {
        ImGui::SeparatorText("VDB sequence");
        if (m_uiFirePathId != e.id) {
            m_uiFirePathId = e.id;
            std::snprintf(m_uiFirePath, sizeof(m_uiFirePath), "%s", e.path.string().c_str());
        }
        if (ImGui::InputText("File or folder", m_uiFirePath, sizeof(m_uiFirePath), ImGuiInputTextFlags_EnterReturnsTrue)) e.path = m_uiFirePath;
        fireHelp("A .vdb or .nvdb file, or a folder of numbered frames (Blender Mantaflow cache, Houdini Pyro export). Press Enter to load.");
        ImGui::SliderFloat("Frames per second", &e.framesPerSecond, 1.0f, 120.0f, "%.0f");
        ImGui::Checkbox("Loop", &e.loop);
        ImGui::SameLine();
        ImGui::Checkbox("Z up (Blender)", &e.zUp);
        ImGui::SliderFloat("Temperature range (K)", &e.temperatureRange, 0.0f, 4000.0f, "%.0f");
        fireHelp("Kelvin per unit of the file's temperature field, above ambient. Fields already in kelvin are detected and left alone.");
        ImGui::TextDisabled("Grids: density '%s', temperature '%s', flame '%s' (empty = by name)", e.densityGrid.c_str(), e.temperatureGrid.c_str(),
                            e.flameGrid.c_str());
    }
    if (ImGui::Button("Delete emitter")) {
        m_fireEmitters.erase(m_fireEmitters.begin() + m_uiFireEmitter);
        m_uiFireEmitter = std::max(m_uiFireEmitter - 1, 0);
    }
    ImGui::PopID();
}

} // namespace core
