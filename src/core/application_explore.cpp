// First-person exploration, scene audio and runtime scene switching (Application part).
//
//   X            toggles between the free-fly camera and the exploration mode
//   exploration  W/A/S/D walk, mouse look, Shift sprint, Ctrl crouch, Space jump, Esc releases the
//                mouse (left click captures it again); the camera is the eye of an invisible
//                capsule (explore/character_controller.h) walking on the scene's collision world
//   audio        one AudioEngine (device, mixer) and the scene audio (birds, ambience beds,
//                microphone wind buffeting, footsteps) fed by the controller's step events; the
//                listener follows the camera in both modes
//   scenes       Sponza and the Bistro scenes found next to the source tree can be switched at
//                runtime; audio keeps playing while the next scene loads
#include "core/application.h"

#include "core/log.h"
#include "core/hang_watchdog.h"
#include "debug/debug_draw.h"
#include "scene/scene.h"
#include "scene/scene_loader.h"

#include <GLFW/glfw3.h>
#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <chrono>
#include <thread>
#include <cmath>
#include <fstream>
#include <map>

#ifndef SPZ_SOURCE_DIR
#define SPZ_SOURCE_DIR ""
#endif

namespace core {

namespace {

std::filesystem::path sourceDirectory() { return std::filesystem::path(SPZ_SOURCE_DIR); }

std::filesystem::path canonicalPath(const std::filesystem::path& p) {
    std::error_code ec;
    const std::filesystem::path c = std::filesystem::weakly_canonical(p, ec);
    return ec ? p : c;
}

glm::vec3 horizontalDirection(float yaw) { return glm::vec3(std::sin(yaw), 0.0f, -std::cos(yaw)); }
float yawOf(const glm::vec3& direction) { return std::atan2(direction.x, -direction.z); }

// Free horizontal distance from 'origin' along 'direction' (capped at maxDistance).
float freeDistance(const explore::CollisionWorld& world, const glm::vec3& origin, const glm::vec3& direction, float maxDistance) {
    explore::RayHit hit;
    return world.raycast(origin, direction, maxDistance, hit) ? hit.distance : maxDistance;
}

// Free distance of a capsule-wide corridor: nine parallel rays (centre and 0.3 m to either side,
// at 0.4 m - just above step height -, 1.0 m and 1.6 m), the shortest wins.
float corridorDistance(const explore::CollisionWorld& world, const glm::vec3& feet, const glm::vec3& direction, float maxDistance) {
    const glm::vec3 side = glm::normalize(glm::cross(direction, glm::vec3(0.0f, 1.0f, 0.0f)));
    float shortest = maxDistance;
    for (float offset : {-0.3f, 0.0f, 0.3f})
        for (float height : {0.4f, 1.0f, 1.6f})
            shortest = std::min(shortest, freeDistance(world, feet + side * offset + glm::vec3(0.0f, height, 0.0f), direction, maxDistance));
    return shortest;
}

constexpr float kTestDt = 1.0f / 60.0f; // the exploration test simulates at a fixed rate

} // namespace

// ---------------------------------------------------------------------------------------------
// Set-up
// ---------------------------------------------------------------------------------------------

std::filesystem::path Application::findAudioDirectory() const {
    if (!m_options.audioDirectory.empty()) return m_options.audioDirectory;
    for (const std::filesystem::path& candidate :
         {m_options.executableDirectory / "assets" / "audio", sourceDirectory() / "assets" / "audio"}) {
        std::error_code ec;
        if (std::filesystem::is_directory(candidate, ec)) return candidate;
    }
    return sourceDirectory() / "assets" / "audio"; // does not exist: reported by the discovery
}

// Per-scene audio configuration: assets/audio_config/<scene file stem><suffix>, next to the
// audio folder. Hand-editable text files; the developer UI can write them.
std::filesystem::path Application::audioConfigFile(const char* suffix) const {
    return m_audioDirectory.parent_path() / "audio_config" / (m_scenePath.stem().string() + suffix);
}

void Application::discoverScenes() {
    m_sceneChoices.clear();
    const auto add = [&](const char* label, const std::filesystem::path& path) {
        std::error_code ec;
        if (std::filesystem::exists(path, ec)) m_sceneChoices.emplace_back(label, canonicalPath(path));
    };
    add("Fire demo", SPZ_DEFAULT_SCENE);
    add("Intel Sponza", sourceDirectory() / "assets" / "scenes" / "main1_sponza" / "NewSponza_Main_glTF_003.gltf");
    const std::filesystem::path bistro = sourceDirectory() / "assets" / "scenes" / "Bistro_v5_2";
    add("Bistro Exterior", bistro / "BistroExterior.fbx");
    add("Bistro Interior", bistro / "BistroInterior.fbx");
    add("Bistro Interior (wine)", bistro / "BistroInterior_Wine.fbx");
    const std::filesystem::path current = canonicalPath(m_scenePath);
    if (std::none_of(m_sceneChoices.begin(), m_sceneChoices.end(), [&](const auto& c) { return c.second == current; }))
        m_sceneChoices.emplace_back(m_scenePath.filename().string(), current);
}

void Application::initAudio() {
    m_audioDirectory = findAudioDirectory();
    if (!m_options.audioEnabled) {
        m_audioStatus = "off (--no-audio)";
        LOG_INFO("audio", "Audio disabled (--no-audio)");
    } else if (!m_audioEngine.init(m_options.exploreTest || !m_options.audioCapturePath.empty())) {
        m_audioStatus = "no audio device: running silently";
    } else {
        m_audioStatus = std::format("{} at {} Hz", m_audioEngine.deviceName(), m_audioEngine.sampleRate());
    }
    // Discovery runs either way (the UI lists what exists); decoding only with a device.
    m_sceneAudio.init(&m_audioEngine, m_audioDirectory);
    m_weatherAudio.init(&m_audioEngine, m_audioDirectory);
}

// Real-world scale of the scene: imported maps do not all honour their unit metadata (the Bistro
// says metres, but its chairs are 1.65-1.7 m tall and its doors 4 m). Reference objects found by
// name - chairs, about 0.9 m tall - give the factor from metres in the file
// to real metres; assets/scene_config/<scene>.txt ("world_scale = x") overrides it. The player
// (capsule, eye height, steps, speeds, gravity) is scaled by it, so the eyes are 1.65 real metres
// above the floor whatever the file's units.
float Application::estimateWorldScale() const {
    const std::filesystem::path config = m_audioDirectory.parent_path() / "scene_config" / (m_scenePath.stem().string() + ".txt");
    if (std::ifstream in(config); in) {
        std::string line;
        while (std::getline(in, line)) {
            const size_t eq = line.find('=');
            if (line.rfind("world_scale", 0) == 0 && eq != std::string::npos) {
                const float k = std::strtof(line.c_str() + eq + 1, nullptr);
                if (k > 0.01f && k < 100.0f) {
                    LOG_INFO("explore", "World scale {:.3f} from '{}'", k, config.string());
                    return k;
                }
            }
        }
    }
    std::vector<float> ratios;
    for (const scene::MeshInstance& mi : m_scene->meshInstances) {
        const scene::Mesh& mesh = m_scene->meshes[mi.mesh];
        std::string name = mesh.name;
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        float reference = 0.0f;
        // Chairs only: they are always built for people (doors, tables and stools vary too much -
        // Sponza's ornamental doors really are 4 m tall).
        if (name.find("chair") != std::string::npos && name.find("arm") == std::string::npos) reference = 0.9f;
        if (reference == 0.0f) continue;
        AABB box;
        for (uint32_t p = mesh.firstPrimitive; p < mesh.firstPrimitive + mesh.primitiveCount; ++p) {
            const AABB& b = m_scene->primitives[p].bounds;
            for (int c = 0; c < 8; ++c)
                box.expand(glm::vec3(mi.world * glm::vec4((c & 1) ? b.max.x : b.min.x, (c & 2) ? b.max.y : b.min.y, (c & 4) ? b.max.z : b.min.z, 1.0f)));
        }
        const float height = box.extent().y;
        if (height > 0.1f) ratios.push_back(height / reference);
    }
    if (ratios.size() < 3) return 1.0f;
    std::nth_element(ratios.begin(), ratios.begin() + static_cast<std::ptrdiff_t>(ratios.size() / 2), ratios.end());
    const float k = ratios[ratios.size() / 2];
    // Within 15 % of the file's units: trust the file.
    const float scale = (k > 1.15f || k < 0.87f) && k < 10.0f && k > 0.1f ? k : 1.0f;
    LOG_INFO("explore", "World scale {:.3f} (median of {} chairs measured against a 0.9 m chair: {:.2f})", scale, ratios.size(), k);
    return scale;
}

explore::ControllerSettings Application::effectiveController() const {
    explore::ControllerSettings s = m_controller;
    const float k = m_worldScale;
    s.worldScale = k;
    for (float* v : {&s.walkSpeed, &s.acceleration, &s.deceleration, &s.jumpSpeed, &s.gravity, &s.radius, &s.standingHeight,
                     &s.crouchHeight, &s.eyeHeight, &s.stepHeight})
        *v *= k;
    return s;
}

void Application::prepareSceneSystems() {
    m_worldScale = estimateWorldScale();
    // The hydrology worker may still be ray casting against the previous collision world.
    m_weather.hydrology().clear();
    m_collision.build(*m_scene);
    prepareWeatherForScene();
    loadSceneFires();
    m_sceneAudio.setWorldScale(m_worldScale);
    m_sceneAudio.setScene(*m_scene, &m_collision, audioConfigFile("_emitters.txt"), audioConfigFile("_surfaces.txt"),
                          audioConfigFile("_zones.txt"));
    m_uiSurfaceMaterial = -1;
}

void Application::releaseCpuSceneData() {
    // Texture data and geometry now live on the GPU (and in the collision world); keep only the
    // scene description.
    for (scene::Image& image : m_scene->images) {
        image.data.clear();
        image.data.shrink_to_fit();
    }
    m_scene->vertices.clear();
    m_scene->vertices.shrink_to_fit();
    m_scene->indices.clear();
    m_scene->indices.shrink_to_fit();
}

// The default view: near the centre of the scene at eye height, looking down its long axis. If
// that point is not above walkable ground (the Bistro's bounds reach below the street), the view
// moves to a spawn point found on the collision world.
void Application::resetDefaultView() {
    const AABB& bounds = m_scene->bounds;
    const glm::vec3 extent = bounds.extent();
    const glm::vec3 center = bounds.center();
    m_camera.farZ = std::max(500.0f, glm::length(extent) * 4.0f);
    glm::vec3 eye(center.x, bounds.min.y + std::min(1.7f * m_worldScale, extent.y * 0.5f), center.z);
    const glm::vec3 axis = extent.x >= extent.z ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    eye -= axis * (std::max(extent.x, extent.z) * 0.3f);
    m_camera.lookAt(eye, eye + axis + glm::vec3(0.0f, 0.1f, 0.0f));
    if (!m_collision.valid()) return;
    explore::RayHit hit;
    const bool standing = m_collision.raycast(eye, glm::vec3(0.0f, -1.0f, 0.0f), 4.0f, hit) && hit.normal.y > 0.5f;
    if (standing) return;
    glm::vec3 feet;
    float yaw = 0.0f;
    if (findSpawnPoint(feet, yaw)) {
        m_camera.position = feet + glm::vec3(0.0f, effectiveController().eyeHeight, 0.0f);
        m_camera.yaw = yaw;
        m_camera.pitch = 0.0f;
        LOG_INFO("explore", "Default view is not above walkable ground; moved to the spawn point ({:.2f}, {:.2f}, {:.2f})",
                 feet.x, feet.y, feet.z);
    }
}

// Camera a few metres from the n-th instance of a material (name substring), from the side with
// a clear view of it, at eye height above the ground there.
bool Application::lookAtMaterial(const std::string& name, int which) {
    std::string wanted = name;
    std::transform(wanted.begin(), wanted.end(), wanted.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    int seen = 0;
    for (const scene::Instance& inst : m_scene->instances) {
        const scene::Primitive& prim = m_scene->primitives[inst.primitive];
        if (prim.material < 0) continue;
        std::string n = m_scene->materials[static_cast<size_t>(prim.material)].name;
        std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (n.find(wanted) == std::string::npos || seen++ < which) continue;
        const glm::vec3 c = inst.worldBounds.center();
        const float k = m_worldScale;
        for (float distance : {3.0f, 5.0f, 8.0f})
            for (int a = 0; a < 16; ++a) {
                const float angle = static_cast<float>(a) * glm::two_pi<float>() / 16.0f;
                glm::vec3 eye = c + glm::vec3(std::sin(angle), 0.0f, -std::cos(angle)) * (distance * k);
                explore::RayHit ground;
                if (!m_collision.raycast(eye + glm::vec3(0, 2.0f * k, 0), glm::vec3(0, -1, 0), 8.0f * k, ground)) continue;
                eye.y = ground.position.y + 1.65f * k;
                explore::RayHit view;
                if (!m_collision.raycast(eye, glm::normalize(c - eye), glm::distance(c, eye) * 1.1f, view, true) ||
                    view.material != prim.material)
                    continue;
                m_camera.lookAt(eye, c);
                LOG_INFO("app", "Looking at '{}' instance {} from ({:.2f}, {:.2f}, {:.2f})", m_scene->materials[static_cast<size_t>(prim.material)].name,
                         which, eye.x, eye.y, eye.z);
                return true;
            }
    }
    LOG_WARN("app", "--look-at-material: no visible instance {} of a material matching '{}'", which, name);
    return false;
}

// Spawn point: downward rays on a grid find the main walkable level (the street or main floor);
// among the points at that level with room for the capsule, the one nearest the centre of the
// scene wins. The view looks along the longest free direction.
bool Application::findSpawnPoint(glm::vec3& feet, float& yaw) const {
    if (!m_collision.valid()) return false;
    std::vector<glm::vec3> hits = explore::sampleTopSurfaces(m_collision, 48, 0.8f);
    if (hits.empty()) return false;
    const float ground = explore::estimateGroundLevel(hits);
    const glm::vec3 centre = m_collision.bounds().center();
    std::sort(hits.begin(), hits.end(), [&](const glm::vec3& p, const glm::vec3& q) {
        return glm::length(glm::vec2(p.x - centre.x, p.z - centre.z)) < glm::length(glm::vec2(q.x - centre.x, q.z - centre.z));
    });
    std::vector<explore::Contact> contacts;
    for (const glm::vec3& h : hits) {
        if (std::abs(h.y - ground) > 0.4f) continue;
        m_collision.capsuleContacts(h + glm::vec3(0.0f, 0.45f, 0.0f), h + glm::vec3(0.0f, 1.6f, 0.0f), 0.4f, contacts);
        if (!contacts.empty()) continue;
        feet = h;
        float longest = -1.0f;
        for (int k = 0; k < 16; ++k) {
            const float a = static_cast<float>(k) * glm::two_pi<float>() / 16.0f;
            const float d = freeDistance(m_collision, h + glm::vec3(0.0f, 1.0f, 0.0f), horizontalDirection(a), 80.0f);
            if (d > longest) {
                longest = d;
                yaw = a;
            }
        }
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// Exploration mode
// ---------------------------------------------------------------------------------------------

bool Application::spawnPlayerAtCamera() {
    // Feet below the camera (eye height above the ground it stands on); if nothing is below,
    // the scene's spawn point.
    // Walk down from the camera to the first walkable surface at least half an eye height below
    // it (tables and counters right under the camera are skipped).
    const explore::ControllerSettings s = effectiveController();
    bool found = false;
    glm::vec3 origin = m_camera.position;
    for (int i = 0; i < 6 && !found; ++i) {
        explore::RayHit hit;
        if (!m_collision.raycast(origin, glm::vec3(0.0f, -1.0f, 0.0f), 200.0f, hit)) break;
        if (hit.normal.y > 0.5f && m_camera.position.y - hit.position.y >= 0.5f * s.eyeHeight)
            found = m_player.spawn(m_collision, hit.position + glm::vec3(0.0f, 0.05f * m_worldScale, 0.0f), m_camera.yaw);
        origin = hit.position - glm::vec3(0.0f, 0.01f, 0.0f);
    }
    if (!found) {
        glm::vec3 feet;
        float yaw = m_camera.yaw;
        if (!findSpawnPoint(feet, yaw) || !m_player.spawn(m_collision, feet, yaw)) return false;
        m_camera.yaw = yaw;
    }
    m_lastSafeFeet = m_player.feet();
    m_camera.position = m_player.eyePosition(s);
    m_renderer->resetPathTracer("player spawned");
    return true;
}

void Application::setExploration(bool enabled) {
    if (enabled == m_exploring) return;
    if (enabled) {
        if (!m_collision.valid()) {
            LOG_WARN("explore", "Exploration mode needs the collision world, which this scene does not have");
            return;
        }
        if (!spawnPlayerAtCamera()) {
            LOG_WARN("explore", "Exploration mode: no walkable ground found below the camera or in the scene");
            return;
        }
        m_exploring = true;
        if (m_options.exitAfterFrames <= 0) m_mouseLookToggle = true; // capture the mouse for looking around
        LOG_INFO("explore", "Exploration mode at ({:.2f}, {:.2f}, {:.2f}), ground '{}': W/A/S/D walk, mouse look, Shift sprint, "
                 "Ctrl crouch, Space jump, Esc releases the mouse, X back to free-fly",
                 m_player.feet().x, m_player.feet().y, m_player.feet().z, m_sceneAudio.materialName(m_player.groundMaterial()));
    } else {
        m_exploring = false;
        LOG_INFO("explore", "Free-fly camera");
    }
}

void Application::updateExploration(float dt, bool keyboard) {
    explore::ControllerInput input;
    if (m_scriptedInput) {
        input = *m_scriptedInput;
        m_scriptedInput->jump = false; // an edge, not a held key
    } else if (keyboard) {
        if (m_window.keyDown(GLFW_KEY_W)) input.move.y += 1.0f;
        if (m_window.keyDown(GLFW_KEY_S)) input.move.y -= 1.0f;
        if (m_window.keyDown(GLFW_KEY_D)) input.move.x += 1.0f;
        if (m_window.keyDown(GLFW_KEY_A)) input.move.x -= 1.0f;
        input.sprint = m_window.keyDown(GLFW_KEY_LEFT_SHIFT) || m_window.keyDown(GLFW_KEY_RIGHT_SHIFT);
        input.crouch = m_window.keyDown(GLFW_KEY_LEFT_CONTROL) || m_window.keyDown(GLFW_KEY_RIGHT_CONTROL);
        input.jump = m_window.keyPressed(GLFW_KEY_SPACE);
    }
    input.yaw = m_camera.yaw;
    m_controller.standingHeight = std::max(m_controller.standingHeight, m_controller.eyeHeight + 0.1f);
    const explore::ControllerSettings s = effectiveController();
    m_player.update(m_collision, input, s, dt, m_stepEvents);

    // Remember where the player last stood; fell out of the world -> back there.
    m_safeTimer += dt;
    if (m_player.grounded() && m_safeTimer > 0.5f) {
        m_safeTimer = 0.0f;
        m_lastSafeFeet = m_player.feet();
    }
    if (m_player.feet().y < m_collision.bounds().min.y - 10.0f) {
        LOG_WARN("explore", "Fell out of the world at ({:.1f}, {:.1f}, {:.1f}); back to the last place stood on",
                 m_player.feet().x, m_player.feet().y, m_player.feet().z);
        if (!m_player.spawn(m_collision, m_lastSafeFeet + glm::vec3(0.0f, 0.3f, 0.0f), m_camera.yaw)) {
            glm::vec3 feet;
            float yaw = m_camera.yaw;
            if (findSpawnPoint(feet, yaw)) m_player.spawn(m_collision, feet, yaw);
        }
        m_renderer->resetPathTracer("player respawned");
    }
    m_camera.position = m_player.eyePosition(s);
}

void Application::updateAudio(float dt) {
    audio::ListenerState listener;
    listener.position = m_camera.position;
    listener.forward = m_camera.forward();
    listener.up = glm::normalize(glm::cross(m_camera.right(), listener.forward));
    // Real metres: footsteps are placed relative to the listener.
    listener.groundDepth = (m_exploring ? std::max(m_camera.position.y - m_player.feet().y, 0.3f) : effectiveController().eyeHeight) / m_worldScale;
    for (const explore::FootstepEvent& e : m_stepEvents) {
        ExploreTestState& t = m_exploreTest;
        switch (e.type) {
        case explore::FootstepEvent::Type::Step:
            ++t.stepEvents;
            t.stepTimes.push_back(t.time);
            t.sprintStepEvents += e.sprinting ? 1 : 0;
            break;
        case explore::FootstepEvent::Type::Jump: ++t.jumpEvents; break;
        case explore::FootstepEvent::Type::Land:
            ++t.landEvents;
            t.lastLandSpeed = e.speed;
            break;
        }
    }
    m_sceneAudio.update(dt, listener, m_audioSettings, m_stepEvents);
    m_stepEvents.clear();
    if (!m_audioEngine.available()) return;

    // Offline (tests, captures): mix exactly the simulated time.
    if (m_audioEngine.offline()) {
        m_audioFrameDebt += static_cast<double>(dt) * m_audioEngine.sampleRate();
        const uint32_t frames = static_cast<uint32_t>(m_audioFrameDebt);
        m_audioFrameDebt -= frames;
        m_audioEngine.render(frames, m_options.audioCapturePath.empty() ? nullptr : &m_audioCapture);
    }
    // What each bus actually delivered to the mixer since the last frame (the device callback's
    // output in live runs).
    const std::array<audio::BusLevel, 5> levels = m_audioEngine.readLevels();
    if (m_options.exploreTest && m_exploreTest.frame >= 0) {
        // Indexed by test frame; a frame that updates twice accumulates both.
        const size_t f = static_cast<size_t>(m_exploreTest.frame);
        if (m_levelHistory.size() <= f) m_levelHistory.resize(f + 1);
        for (size_t b = 0; b < levels.size(); ++b) {
            audio::BusLevel& h = m_levelHistory[f][b];
            const double seconds = h.seconds + levels[b].seconds;
            if (seconds <= 0.0) continue;
            h.rmsLeft = static_cast<float>(std::sqrt((h.rmsLeft * h.rmsLeft * h.seconds + levels[b].rmsLeft * levels[b].rmsLeft * levels[b].seconds) / seconds));
            h.rmsRight = static_cast<float>(std::sqrt((h.rmsRight * h.rmsRight * h.seconds + levels[b].rmsRight * levels[b].rmsRight * levels[b].seconds) / seconds));
            h.peak = std::max(h.peak, levels[b].peak);
            h.seconds = seconds;
        }
    }
    for (size_t b = 0; b < levels.size(); ++b) {
        const float db = levels[b].dbfs();
        m_uiLevelDb[b] = std::max(db, m_uiLevelDb[b] - 25.0f * dt); // fast attack, 25 dB/s fall
        const double r = levels[b].rms();
        m_logLevelSum[b] += r * r * levels[b].seconds;
        m_logPeak[b] = std::max(m_logPeak[b], levels[b].peak);
    }
    m_logLevelSeconds += levels[0].seconds;
    m_levelLogTimer += dt;
    if (m_levelLogTimer >= 10.0f) logAudioLevels();
}

// Output levels since the last report (also written once at exit).
void Application::logAudioLevels() {
    if (m_logLevelSeconds > 0.25) {
        const auto db = [&](size_t b) {
            const double ms = m_logLevelSum[b] / m_logLevelSeconds;
            return ms > 1e-12 ? 10.0 * std::log10(ms) : -120.0;
        };
        const audio::EnvironmentAudioStats& st = m_sceneAudio.stats();
        LOG_INFO("audio", "Output levels over {:.1f} s of audio (dBFS RMS / peak): ambience {:.1f} / {:.2f}, birds {:.1f} / {:.2f}, "
                 "footsteps {:.1f} / {:.2f}, wind {:.1f} / {:.2f}, buffeting {:.1f} / {:.2f}; outdoor {:.2f}, wind exposure {:.2f}, "
                 "gust {:.2f}; {} bird calls started ({} behind geometry), {} footsteps",
                 m_logLevelSeconds, db(0), m_logPeak[0], db(1), m_logPeak[1], db(2), m_logPeak[2], db(3), m_logPeak[3], db(4),
                 m_logPeak[4], st.outdoor, st.windExposure, st.gust, st.birdCallsStarted, st.birdCallsOccluded, st.footstepsPlayed);
        m_logLevelSum = {};
        m_logPeak = {};
        m_logLevelSeconds = 0.0;
        m_levelLogTimer = 0.0f;
    }
}

float Application::ExploreTestState::maxGainStep(const std::vector<float>& gains, int from, int to, int window) const {
    float worst = 0.0f;
    for (int f = std::max(from, 0); f + window < std::min(to, static_cast<int>(gains.size())); ++f) {
        // Linear: a fade from silence is a smooth ramp, not an infinite step in dB.
        worst = std::max(worst, std::abs(gains[static_cast<size_t>(f + window)] - gains[static_cast<size_t>(f)]));
    }
    return worst;
}

void Application::writeAudioCapture() {
    if (m_options.audioCapturePath.empty() || m_audioCapture.empty()) return;
    std::ofstream out(m_options.audioCapturePath, std::ios::binary);
    if (!out) {
        LOG_ERROR("audio", "Cannot write the audio capture '{}'", m_options.audioCapturePath.string());
        return;
    }
    const uint32_t rate = m_audioEngine.sampleRate(), channels = 2, bits = 16;
    const uint32_t dataBytes = static_cast<uint32_t>(m_audioCapture.size() * 2);
    const auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
    const auto u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
    out.write("RIFF", 4);
    u32(36 + dataBytes);
    out.write("WAVEfmt ", 8);
    u32(16);
    u16(1);
    u16(static_cast<uint16_t>(channels));
    u32(rate);
    u32(rate * channels * bits / 8);
    u16(static_cast<uint16_t>(channels * bits / 8));
    u16(static_cast<uint16_t>(bits));
    out.write("data", 4);
    u32(dataBytes);
    uint32_t clipped = 0;
    for (float s : m_audioCapture) {
        if (std::abs(s) > 1.0f) ++clipped;
        u16(static_cast<uint16_t>(static_cast<int16_t>(std::lround(std::clamp(s, -1.0f, 1.0f) * 32767.0f))));
    }
    LOG_INFO("audio", "Audio capture: {:.1f} s written to '{}' ({} clipped samples)",
             static_cast<double>(m_audioCapture.size()) / channels / rate, m_options.audioCapturePath.string(), clipped);
}

float Application::busDb(audio::Bus bus, int from, int to, int channel) const {
    double sum = 0.0, seconds = 0.0;
    const size_t b = static_cast<size_t>(bus);
    for (int f = std::max(from, 0); f < std::min(to, static_cast<int>(m_levelHistory.size())); ++f) {
        const audio::BusLevel& l = m_levelHistory[static_cast<size_t>(f)][b];
        const double r = channel == 0 ? l.rmsLeft : channel == 1 ? l.rmsRight : l.rms();
        sum += r * r * l.seconds;
        seconds += l.seconds;
    }
    return seconds > 0.0 && sum > 1e-14 ? static_cast<float>(10.0 * std::log10(sum / seconds)) : -120.0f;
}

float Application::busMaxStepDb(audio::Bus bus, int from, int to, int window, int* atFrame) const {
    float previous = 0.0f, worst = 0.0f;
    bool have = false;
    for (int f = from; f + window <= to; f += window) {
        const float db = busDb(bus, f, f + window);
        if (have && std::abs(db - previous) > worst) {
            worst = std::abs(db - previous);
            if (atFrame) *atFrame = f;
        }
        previous = db;
        have = true;
    }
    return worst;
}

float Application::busRangeDb(audio::Bus bus, int from, int to, int window) const {
    float lo = 1e9f, hi = -1e9f;
    for (int f = from; f + window <= to; f += window) {
        const float db = busDb(bus, f, f + window);
        lo = std::min(lo, db);
        hi = std::max(hi, db);
    }
    return hi > lo ? hi - lo : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Scene switching
// ---------------------------------------------------------------------------------------------

bool Application::switchScene(const std::filesystem::path& path) {
    core::WatchdogPause watchdogPause; // a scene load blocks the main loop for seconds
    LOG_INFO("app", "Switching scene to '{}' (audio keeps playing while it loads)", path.string());
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<scene::Scene> next;
    try {
        scene::SceneLoadOptions loadOptions;
        loadOptions.inferTransmission = m_options.inferTransmission;
        loadOptions.textures = textureOptions();
        next = scene::loadScene(path, loadOptions);
    } catch (const std::exception& e) {
        m_sceneStatus = std::format("could not load '{}': {}", path.filename().string(), e.what());
        LOG_ERROR("app", "Scene switch failed, keeping the current scene: {}", e.what());
        return false;
    }
    core::setCurrentThreadName("main");
    const bool wasExploring = m_exploring;
    m_exploring = false;
    m_cullingFrozen = false;
    m_scene = std::move(next);
    m_scenePath = path;

    // Height map assignments and the parallax test material refer to the previous scene's
    // material names; assignments that do not match are reported in the Parallax tab.
    m_materialBase = scene::captureMaterialBaseState(*m_scene);
    const int floorMaterial = findMaterial("floor_01");
    m_pomTestMaterial = std::max(floorMaterial, 0);
    if (floorMaterial < 0) m_pomTestEnabled = false;
    m_uiMaterial = m_pomTestMaterial;
    applyMaterialOverrides();

    m_renderer->setScene(*m_scene);
    if (!m_options.environmentDisabled) {
        const std::filesystem::path environment = findEnvironment();
        if (!environment.empty()) {
            if (!m_renderer->loadEnvironment(environment))
                LOG_WARN("app", "Environment '{}' could not be loaded", environment.string());
            // The reload destroyed the BRDF LUT image view the developer UI's ImGui descriptor
            // points at: drawing it again would sample a destroyed view on the GPU. Drop it here
            // (loadEnvironment left the device idle, so no frame in flight uses the set); the
            // Environment tab registers the new view the next time it is shown.
            m_devUi.removeTexture(m_brdfLutTexture);
            m_brdfLutTexture = VK_NULL_HANDLE;
        }
    }
    prepareSceneSystems();
    releaseCpuSceneData();
    resetDefaultView();
    if (wasExploring) setExploration(true);
    m_renderer->resetPathTracer("scene changed");
    m_memoryStatsCountdown = 0;
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    m_sceneStatus = std::format("'{}' loaded in {:.1f} s", path.filename().string(), seconds);
    LOG_INFO("app", "Scene switched in {:.2f} s", seconds);
    return true;
}

// ---------------------------------------------------------------------------------------------
// Exploration test (--explore-test): scripted input through the real controller, collision
// world and audio system. Every check logs "EXPLORE CHECK <name>: PASS|FAIL <details>".
// ---------------------------------------------------------------------------------------------

void Application::exploreCheck(const char* name, bool passed, const std::string& detail) {
    ++m_exploreTest.checks;
    if (!passed) ++m_exploreTest.failures;
    if (passed)
        LOG_INFO("explore", "EXPLORE CHECK {}: PASS {}", name, detail);
    else
        LOG_ERROR("explore", "EXPLORE CHECK {}: FAIL {}", name, detail);
}

void Application::exploreTestStep(int frame) {
    ExploreTestState& t = m_exploreTest;
    t.time += kTestDt;
    t.frame = frame;
    if (frame == 0 && m_audioEngine.available()) {
        // The audio checks measure the mix: wait for the decoding worker before simulating.
        const auto start = std::chrono::steady_clock::now();
        while (!m_sceneAudio.ready() && std::chrono::steady_clock::now() - start < std::chrono::seconds(60))
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    const explore::ControllerSettings s = effectiveController();
    const auto horizontal = [](const glm::vec3& a, const glm::vec3& b) { return glm::length(glm::vec2(a.x - b.x, a.z - b.z)); };
    const auto move = [&](float forward, bool sprint, bool crouch = false) {
        explore::ControllerInput input;
        input.move = glm::vec2(0.0f, forward);
        input.sprint = sprint;
        input.crouch = crouch;
        m_scriptedInput = input;
    };
    const auto stop = [&] { m_scriptedInput = explore::ControllerInput{}; };
    const audio::EnvironmentAudioStats& audioStats = m_sceneAudio.stats();
    const bool audioReady = m_audioEngine.available() && audioStats.loaded;
    // Gains commanded last frame (the level updates run after this step).
    if (frame > 0) {
        t.ambienceGain.resize(static_cast<size_t>(frame), audioStats.ambienceGain);
        t.windGain.resize(static_cast<size_t>(frame), audioStats.windGain);
        t.ambienceGain[static_cast<size_t>(frame - 1)] = audioStats.ambienceGain;
        t.outdoor.resize(static_cast<size_t>(frame), audioStats.outdoor);
        t.outdoor[static_cast<size_t>(frame - 1)] = audioStats.outdoor;
        t.windGain[static_cast<size_t>(frame - 1)] = audioStats.windGain;
    }

    if (frame == 5) {
        setExploration(true);
        stop();
        exploreCheck("spawn", m_exploring && m_player.spawned(),
                     std::format("feet ({:.2f}, {:.2f}, {:.2f}), collision {} triangles", m_player.feet().x, m_player.feet().y,
                                 m_player.feet().z, m_collision.triangleCount()));
    }
    if (!m_exploring) return;
    if (frame == 35) {
        explore::RayHit hit;
        const bool ground = m_collision.raycast(m_player.feet() + glm::vec3(0.0f, 0.3f, 0.0f), glm::vec3(0.0f, -1.0f, 0.0f), 1.0f, hit);
        const float eye = m_camera.position.y - m_player.feet().y;
        exploreCheck("grounded at rest",
                     m_player.grounded() && ground && std::abs(hit.position.y - m_player.feet().y) < 0.02f && std::abs(eye - s.eyeHeight) < 0.01f,
                     std::format("ground '{}', feet-to-ground {:.3f} m, eye height {:.3f} m", m_sceneAudio.materialName(m_player.groundMaterial()),
                                 ground ? m_player.feet().y - hit.position.y : -1.0f, eye));
    }
    // --- walk and sprint along the longest free direction ------------------------------------------
    if (frame == 39) {
        // The longest unobstructed straight path (walk 2.5 s + sprint 2.5 s need ~14 m).
        float longest = -1.0f;
        for (int k = 0; k < 64; ++k) {
            const float a = static_cast<float>(k) * glm::two_pi<float>() / 64.0f;
            const float free = corridorDistance(m_collision, m_player.feet(), horizontalDirection(a), 30.0f);
            if (free > longest) {
                longest = free;
                m_camera.yaw = a;
            }
        }
        m_camera.pitch = 0.0f;
        t.value[0] = longest;
        t.openSpot = m_player.feet();
        LOG_INFO("explore", "test: walking towards yaw {:.0f} deg, {:.1f} m free", glm::degrees(m_camera.yaw), longest);
    }
    if (frame == 40) move(1.0f, false);
    if (frame == 70) {
        t.mark = m_player.feet();
        t.markSteps = t.stepEvents;
    }
    if (frame == 190) {
        const float seconds = 120.0f * kTestDt;
        const float speed = horizontal(m_player.feet(), t.mark) / seconds;
        const int steps = t.stepEvents - t.markSteps;
        t.value[1] = t.cadence(t.time - seconds, t.time);
        const float stride = t.value[1] > 0.0f ? speed / t.value[1] : 0.0f;
        exploreCheck("walk speed", std::abs(speed - s.walkSpeed) < 0.12f, std::format("{:.2f} m/s (setting {:.2f})", speed, s.walkSpeed));
        exploreCheck("walk cadence", steps >= 3 && stride / s.worldScale > 0.5f && stride / s.worldScale < 0.9f,
                     std::format("{} steps in {:.1f} s = {:.2f} steps/s, stride {:.2f} m", steps, seconds, t.value[1], stride));
        if (audioReady) {
            const float db = busDb(audio::Bus::Footsteps, 70, 190);
            const float balance = busDb(audio::Bus::Footsteps, 70, 190, 0) - busDb(audio::Bus::Footsteps, 70, 190, 1);
            exploreCheck("footsteps audible while walking, centred under the camera", db > -45.0f && std::abs(balance) < 3.0f,
                         std::format("footstep bus {:.1f} dBFS RMS, left-right {:+.1f} dB, surface {}, samples from {}", db, balance,
                                     audioStats.lastSurface,
                                     audioStats.footstepSource[static_cast<size_t>(m_sceneAudio.surfaceForMaterial(m_player.groundMaterial(), m_audioSettings.fallbackSurface))]));
        }
        // Sprint from the start again along the same free path (sprinting needs more room).
        m_player.spawn(m_collision, t.openSpot + glm::vec3(0.0f, 0.1f * s.worldScale, 0.0f), m_camera.yaw);
        move(1.0f, true);
    }
    if (frame == 220) {
        t.mark = m_player.feet();
        t.markSteps = t.stepEvents;
        t.value[2] = static_cast<float>(t.sprintStepEvents);
        t.value[3] = static_cast<float>(audioStats.footstepsPlayed);
    }
    if (frame == 280) {
        const float seconds = 60.0f * kTestDt;
        const float speed = horizontal(m_player.feet(), t.mark) / seconds;
        const int steps = t.stepEvents - t.markSteps;
        const float cadence = t.cadence(t.time - seconds, t.time);
        const float expected = s.walkSpeed * s.sprintMultiplier;
        exploreCheck("sprint speed", std::abs(speed - expected) < 0.25f * s.worldScale, std::format("{:.2f} m/s (expected {:.2f})", speed, expected));
        exploreCheck("sprint cadence faster than walking", cadence > t.value[1] * 1.3f && t.sprintStepEvents - t.value[2] >= steps - 1,
                     std::format("{:.2f} steps/s sprinting vs {:.2f} walking, {} of {} steps flagged as sprint steps", cadence,
                                 t.value[1], t.sprintStepEvents - static_cast<int>(t.value[2]), steps));
        if (audioReady)
            exploreCheck("sprint plays the walking samples", audioStats.footstepsPlayed - static_cast<uint32_t>(t.value[3]) >= static_cast<uint32_t>(steps),
                         std::format("{} footsteps played from the same surface pools, last surface {}",
                                     audioStats.footstepsPlayed - static_cast<uint32_t>(t.value[3]), audioStats.lastSurface));
        stop();
    }
    if (frame == 370) t.markSteps = t.stepEvents;
    if (frame == 400) {
        exploreCheck("stops without footsteps", m_player.horizontalSpeed() < 0.05f && t.stepEvents == t.markSteps,
                     std::format("speed {:.3f} m/s, {} steps while standing", m_player.horizontalSpeed(), t.stepEvents - t.markSteps));
        if (audioReady)
            exploreCheck("silent footsteps while standing", busDb(audio::Bus::Footsteps, 375, 400) < -75.0f,
                         std::format("footstep bus {:.1f} dBFS over the last 0.4 s standing", busDb(audio::Bus::Footsteps, 375, 400)));
        // --- jump from standing, back on the open floor where the walk started ------------------------
        m_player.spawn(m_collision, t.openSpot + glm::vec3(0.0f, 0.1f, 0.0f), m_camera.yaw);
        t.mark = m_player.feet();
        t.maxHeight = 0.0f;
        t.value[4] = static_cast<float>(t.jumpEvents);
        t.value[5] = static_cast<float>(t.landEvents);
        t.markSteps = t.stepEvents;
        t.airborneStepEvents = 0;
        explore::ControllerInput input;
        input.jump = true;
        m_scriptedInput = input;
    }
    if (frame > 400 && frame < 470) {
        t.maxHeight = std::max(t.maxHeight, m_player.feet().y - t.mark.y);
        if (!m_player.grounded()) t.airborneStepEvents = t.stepEvents - t.markSteps;
    }
    if (frame == 401) {
        // A second jump request while airborne must be ignored.
        explore::ControllerInput input;
        input.jump = true;
        m_scriptedInput = input;
    }
    if (frame == 470) {
        const float expected = s.jumpSpeed * s.jumpSpeed / (2.0f * s.gravity);
        exploreCheck("jump height", std::abs(t.maxHeight - expected) < 0.05f * s.worldScale,
                     std::format("{:.3f} m (expected {:.3f} m from {:.1f} m/s and g = {:.2f})", t.maxHeight, expected, s.jumpSpeed, s.gravity));
        exploreCheck("one jump, one landing, no steps in the air",
                     t.jumpEvents - t.value[4] == 1 && t.landEvents - t.value[5] == 1 && t.airborneStepEvents == 0 && m_player.grounded(),
                     std::format("{} jump, {} landing (impact {:.2f} m/s), {} steps while airborne",
                                 t.jumpEvents - static_cast<int>(t.value[4]), t.landEvents - static_cast<int>(t.value[5]), t.lastLandSpeed,
                                 t.airborneStepEvents));
        if (audioReady)
            exploreCheck("no footsteps in the air, landing audible",
                         busDb(audio::Bus::Footsteps, 418, 432) < -70.0f && busDb(audio::Bus::Footsteps, 436, 456) > -50.0f,
                         std::format("footstep bus {:.1f} dBFS mid-flight (push-off ended), {:.1f} dBFS at the landing",
                                     busDb(audio::Bus::Footsteps, 418, 432), busDb(audio::Bus::Footsteps, 436, 456)));
        // --- crouch ---------------------------------------------------------------------------------
        t.value[6] = m_camera.position.y - m_player.feet().y;
        move(0.0f, false, true);
    }
    if (frame == 540) {
        const float eye = m_camera.position.y - m_player.feet().y;
        const float expected = s.eyeHeight * s.crouchHeight / s.standingHeight;
        exploreCheck("crouch", m_player.crouchAmount() > 0.99f && std::abs(eye - expected) < 0.02f,
                     std::format("eye {:.2f} m -> {:.2f} m (expected {:.2f})", t.value[6], eye, expected));
        stop();
    }
    if (frame == 600) {
        const float eye = m_camera.position.y - m_player.feet().y;
        exploreCheck("stand up", m_player.crouchAmount() < 0.01f && std::abs(eye - s.eyeHeight) < 0.02f, std::format("eye {:.2f} m", eye));
        // --- walk straight into the nearest flat wall ---------------------------------------------------
        // A wall the player cannot slide along: five parallel rays (centre, 0.4 m to either side,
        // 0.6 m and 1.6 m high) all hit it at about the same distance, facing back at the player.
        float nearest = 1e9f;
        const glm::vec3 feet = m_player.feet();
        for (int k = 0; k < 128; ++k) {
            const float a = static_cast<float>(k) * glm::two_pi<float>() / 128.0f;
            const glm::vec3 d = horizontalDirection(a);
            const glm::vec3 side = glm::normalize(glm::cross(d, glm::vec3(0, 1, 0)));
            explore::RayHit hit;
            if (!m_collision.raycast(feet + glm::vec3(0, 1.0f, 0), d, 15.0f, hit) || hit.distance < 1.0f ||
                hit.distance >= nearest || glm::dot(hit.normal, -d) < 0.95f)
                continue;
            bool flat = true;
            for (const glm::vec3& offset : {side * 0.4f + glm::vec3(0, 1.0f, 0), side * -0.4f + glm::vec3(0, 1.0f, 0),
                                            glm::vec3(0, 0.6f, 0), glm::vec3(0, 1.6f, 0)}) {
                explore::RayHit h;
                flat = flat && m_collision.raycast(feet + offset, d, 15.0f, h) && std::abs(h.distance - hit.distance) < 0.1f &&
                       glm::dot(h.normal, -d) > 0.95f;
            }
            if (!flat) continue;
            nearest = hit.distance;
            m_camera.yaw = a;
        }
        t.value[7] = nearest;
        t.mark = m_player.feet();
        if (nearest < 1e8f) move(1.0f, true);
        LOG_INFO("explore", "test: sprinting into a wall {:.2f} m away (yaw {:.0f} deg)", nearest, glm::degrees(m_camera.yaw));
    }
    if (frame == 840) {
        const glm::vec3 body0 = t.mark + glm::vec3(0, 1.0f, 0);
        const glm::vec3 body1 = m_player.feet() + glm::vec3(0, 1.0f, 0);
        const float travelled = glm::dot(glm::vec3(body1 - body0), horizontalDirection(m_camera.yaw));
        const bool crossed = m_collision.occluded(body0, body1);
        if (t.value[7] < 1e8f)
            exploreCheck("wall stops the player", !crossed && travelled <= t.value[7] - s.radius + 0.05f && travelled > t.value[7] - s.radius - 0.1f,
                         std::format("wall {:.2f} m ahead, moved {:.2f} m towards it, capsule radius {:.2f}, line of travel {}",
                                     t.value[7], travelled, s.radius, crossed ? "CROSSES geometry" : "clear"));
        else
            exploreCheck("wall stops the player", false, "no flat wall within 15 m to test against");
        stop();
    }
    // --- fall from above the ground ------------------------------------------------------------------
    if (frame == 850) {
        const glm::vec3 feet = m_player.feet();
        const float room = freeDistance(m_collision, feet + glm::vec3(0, 1.0f, 0), glm::vec3(0, 1, 0), 4.0f) - 0.8f;
        const float drop = std::clamp(room - s.standingHeight + 1.0f, 0.5f, 2.5f);
        t.mark = feet;
        t.value[0] = drop;
        t.value[4] = static_cast<float>(t.landEvents);
        t.value[5] = static_cast<float>(audioStats.landingsPlayed);
        m_player.place(feet + glm::vec3(0.0f, drop, 0.0f));
        stop();
        LOG_INFO("explore", "test: dropping the player from {:.2f} m", drop);
    }
    if (frame == 940) {
        const float expected = std::sqrt(2.0f * s.gravity * t.value[0]) / s.worldScale; // landing events report real m/s
        exploreCheck("fall and landing", m_player.grounded() && std::abs(m_player.feet().y - t.mark.y) < 0.03f &&
                                             t.landEvents - t.value[4] == 1 && std::abs(t.lastLandSpeed - expected) < expected * 0.08f,
                     std::format("landed at {:+.3f} m from the ground below, impact {:.2f} m/s (expected {:.2f})", m_player.feet().y - t.mark.y,
                                 t.lastLandSpeed, expected));
        if (audioReady)
            exploreCheck("landing reuses a footstep recording", audioStats.landingsPlayed > static_cast<uint32_t>(t.value[5]),
                         std::format("{} landing sounds played (surface {})", audioStats.landingsPlayed - static_cast<uint32_t>(t.value[5]),
                                     audioStats.lastSurface));
    }
    // --- birds: audible, from the right direction -------------------------------------------------------
    // Other calls are stopped first so the bird bus carries this one call only; its left/right
    // balance must flip when the listener turns around.
    if (frame == 945 && audioReady) {
        t.savedMaxCalls = m_audioSettings.maxBirdCalls;
        m_audioSettings.maxBirdCalls = 0;
        m_sceneAudio.stopBirdCalls();
    }
    if (frame == 950 && audioReady && !m_sceneAudio.emitters().empty()) {
        // The emitter most to the side among those within 40 m (else the nearest).
        const glm::vec3 right = m_camera.right();
        size_t best = 0;
        float score = -1e9f;
        for (size_t i = 0; i < m_sceneAudio.emitters().size(); ++i) {
            const glm::vec3 offset = m_sceneAudio.emitters()[i].position - m_camera.position;
            const float distance = glm::length(offset);
            const float candidate = distance <= 40.0f ? std::abs(glm::dot(offset / distance, right)) : -distance;
            if (candidate > score) {
                score = candidate;
                best = i;
            }
        }
        t.birdEmitter = m_sceneAudio.triggerBirdCall(best) ? static_cast<int>(best) : -1;
    }
    if (frame == 985 && t.birdEmitter >= 0) m_camera.yaw += glm::pi<float>();
    if (frame == 1020 && t.birdEmitter >= 0) {
        const audio::AudioEmitter& e = m_sceneAudio.emitters()[static_cast<size_t>(t.birdEmitter)];
        const float before = busDb(audio::Bus::Birds, 955, 985, 0) - busDb(audio::Bus::Birds, 955, 985, 1);
        const float after = busDb(audio::Bus::Birds, 990, 1020, 0) - busDb(audio::Bus::Birds, 990, 1020, 1);
        const float level = busDb(audio::Bus::Birds, 955, 1020);
        const float birdOutdoor = t.meanOutdoor(955, 1020);
        if (birdOutdoor < 0.05f)
            exploreCheck("no birds indoors", level < -70.0f,
                         std::format("indoors (outdoor {:.2f}): a triggered call reaches the bird bus at {:.1f} dBFS", birdOutdoor, level));
        else if (birdOutdoor > 0.5f)
        exploreCheck("bird call audible", level > -55.0f,
                     std::format("emitter {} ({}) {:.0f} m away{}: bird bus {:.1f} dBFS RMS", t.birdEmitter, audio::emitterKindName(e.kind),
                                 glm::distance(e.position, m_camera.position), e.occlusion < 1.0f ? ", behind geometry" : "", level));
        if (birdOutdoor > 0.5f)
        exploreCheck("bird call direction flips when turning around", std::abs(before) > 1.5f && before * after < 0.0f,
                     std::format("left-right balance {:+.1f} dB before, {:+.1f} dB after a 180 degree turn", before, after));
        m_audioSettings.maxBirdCalls = t.savedMaxCalls;
    }
    // --- wind and buffeting: gusts, facing ------------------------------------------------------------
    // A natural gust swell for the wind variation check.
    if (frame == 1022) m_sceneAudio.triggerGust(0.9f);
    // Back on the open street (or floor) where the walk started: the wall test ended in a corner.
    if (frame == 1040) m_player.spawn(m_collision, t.openSpot + glm::vec3(0.0f, 0.1f, 0.0f), m_camera.yaw);
    // Facing: the same (held) gust strength facing into the wind and away from it.
    if (frame == 1130) {
        glm::vec3 w = m_audioSettings.wind.direction;
        w.y = 0.0f;
        m_camera.yaw = yawOf(-glm::normalize(w)); // face where the wind comes from
        m_sceneAudio.holdWind(1.1f);
    }
    if (frame > 1160 && frame <= 1200) t.facingInto += audioStats.facing / 40.0f;
    if (frame == 1200) {
        glm::vec3 w = m_audioSettings.wind.direction;
        w.y = 0.0f;
        m_camera.yaw = yawOf(glm::normalize(w)); // back to the wind
    }
    if (frame > 1230 && frame <= 1270) t.facingAway += audioStats.facing / 40.0f;
    if (frame == 1280 && audioReady) {
        const float into = busDb(audio::Bus::Buffeting, 1160, 1200), away = busDb(audio::Bus::Buffeting, 1230, 1270);
        const float wind = busDb(audio::Bus::Wind, 1022, 1130);
        t.ambienceBefore = busDb(audio::Bus::Ambience, 1220, 1280);
        LOG_INFO("explore", "test: outdoor {:.2f}, wind exposure {:.2f}, gust {:.2f}; buses (dBFS): ambience {:.1f}, wind {:.1f}, "
                 "buffeting {:.1f} into / {:.1f} away", audioStats.outdoor, audioStats.windExposure, audioStats.gust,
                 t.ambienceBefore, wind, into, away);
        const float runOutdoor = t.meanOutdoor(60, 1280);
        LOG_INFO("explore", "test: mean outdoor amount over the run {:.2f}", runOutdoor);
        if (runOutdoor < 0.05f)
            exploreCheck("quiet indoors over the run",
                         busDb(audio::Bus::Ambience, 120, 1280) < -70.0f && busDb(audio::Bus::Wind, 120, 1280) < -70.0f &&
                             busDb(audio::Bus::Birds, 120, 1280) < -70.0f && busDb(audio::Bus::Buffeting, 120, 1280) < -70.0f,
                         std::format("ambience {:.1f}, wind {:.1f}, birds {:.1f}, buffeting {:.1f} dBFS", busDb(audio::Bus::Ambience, 120, 1280),
                                     busDb(audio::Bus::Wind, 120, 1280), busDb(audio::Bus::Birds, 120, 1280), busDb(audio::Bus::Buffeting, 120, 1280)));
        if (audioStats.atmosphereBed && runOutdoor > 0.5f)
            exploreCheck("continuous ambience", busDb(audio::Bus::Ambience, 60, 1280) > -55.0f &&
                                                    busRangeDb(audio::Bus::Ambience, 60, 1280, 30) < 25.0f,
                         std::format("ambience bus {:.1f} dBFS over the run, 0.5 s levels within {:.1f} dB, outdoor amount {:.2f}",
                                     busDb(audio::Bus::Ambience, 60, 1280), busRangeDb(audio::Bus::Ambience, 60, 1280, 30), audioStats.outdoor));
        if (audioStats.windBed && t.meanOutdoor(1022, 1130) > 0.5f)
            exploreCheck("environmental wind audible and varying", wind > -65.0f && busRangeDb(audio::Bus::Wind, 1022, 1130, 15) > 2.0f,
                         std::format("wind bus {:.1f} dBFS, 0.25 s levels vary over {:.1f} dB during a gust (outdoor {:.2f}, exposure {:.2f})",
                                     wind, busRangeDb(audio::Bus::Wind, 1022, 1130, 15), audioStats.outdoor, audioStats.windExposure));
        if (audioStats.buffetingAvailable) {
            const bool exposed = audioStats.outdoor * (0.45f + 0.55f * audioStats.windExposure) > 0.4f;
            exploreCheck("buffeting stronger facing into the wind", t.facingInto > t.facingAway * 2.0f && (into > away + 6.0f || (!exposed && into < -60.0f)),
                         std::format("buffeting bus {:.1f} dBFS facing into a held gust vs {:.1f} dBFS facing away (facing factor {:.2f} vs {:.2f}){}",
                                     into, away, t.facingInto, t.facingAway, exposed ? "" : "; sheltered here, so both stay low"));
            if (exposed)
                exploreCheck("buffeting is irregular", busRangeDb(audio::Bus::Buffeting, 1160, 1200, 3) > 4.0f,
                             std::format("50 ms buffeting levels vary over {:.1f} dB at a constant wind strength",
                                         busRangeDb(audio::Bus::Buffeting, 1160, 1200, 3)));
        }
        float peak = 0.0f;
        for (const auto& frameLevels : m_levelHistory)
            for (const audio::BusLevel& l : frameLevels) peak = std::max(peak, l.peak);
        exploreCheck("no clipping", peak < 1.0f, std::format("highest bus peak {:.2f} (full scale 1.0)", peak));
        // Gains: what the system changes; output: also includes the recordings' own swells.
        const float ambienceGainStep = t.maxGainStep(t.ambienceGain, 60, 1280, 15), windGainStep = t.maxGainStep(t.windGain, 60, 1280, 15);
        exploreCheck("smooth ambience and wind levels",
                     ambienceGainStep < 0.4f && windGainStep < 0.4f,
                     std::format("largest change per 0.25 s of the commanded gains (full = 1): ambience {:.2f}, wind {:.2f} (gust onsets "
                                 "included); output between 0.5 s windows: ambience {:.1f} dB, wind {:.1f} dB",
                                 ambienceGainStep, windGainStep, busMaxStepDb(audio::Bus::Ambience, 60, 1280, 30),
                                 busMaxStepDb(audio::Bus::Wind, 60, 1280, 30)));
        if (runOutdoor > 0.5f)
        exploreCheck("bird calls over the run", audioStats.birdCallsStarted > 0 && busDb(audio::Bus::Birds, 60, 1280) > -70.0f,
                     std::format("{} calls started ({} behind geometry, played at half level), bird bus {:.1f} dBFS over the run",
                                 audioStats.birdCallsStarted, audioStats.birdCallsOccluded, busDb(audio::Bus::Birds, 60, 1280)));
    }
    if (frame == 1281) m_sceneAudio.holdWind(0.6f); // same wind strength for the indoor / outdoor comparison
    if (frame == 1358 && audioReady) {
        t.outdoorBefore = audioStats.outdoor;
        t.windBefore = busDb(audio::Bus::Wind, 1320, 1358);
        t.ambienceBefore = busDb(audio::Bus::Ambience, 1320, 1358);
    }
    if (frame == 1280) {
        // --- free-fly and back ---------------------------------------------------------------------------
        const glm::vec3 eye = m_camera.position;
        setExploration(false);
        exploreCheck("switch to free-fly", !m_exploring && glm::distance(eye, m_camera.position) < 1e-4f, "camera stays where it was");
        m_camera.position += m_camera.forward() * 2.0f;
        setExploration(true);
        exploreCheck("back to exploration", m_exploring && m_player.spawned(),
                     std::format("respawned at ({:.2f}, {:.2f}, {:.2f})", m_player.feet().x, m_player.feet().y, m_player.feet().z));
    }
    // --- scene switch: audio continues ------------------------------------------------------------------
    if (frame == 1360 && !m_options.switchScenePath.empty()) {
        const uint32_t ambienceBefore = m_audioEngine.activeVoices(audio::Bus::Ambience);
        const bool ok = switchScene(m_options.switchScenePath);
        m_audioEngine.update();
        const uint32_t ambienceAfter = m_audioEngine.activeVoices(audio::Bus::Ambience);
        exploreCheck("scene switch", ok && m_collision.valid() && m_exploring, m_sceneStatus);
        if (audioReady && audioStats.atmosphereBed)
            exploreCheck("ambience keeps playing through the scene switch", ambienceBefore > 0 && ambienceAfter > 0,
                         std::format("ambience voices {} before, {} after", ambienceBefore, ambienceAfter));
        stop();
    }
    if (frame == 1420 && !m_options.switchScenePath.empty()) move(1.0f, false); // walk on the new floor
    if (frame == 1500 && !m_options.switchScenePath.empty()) {
        stop();
        const audio::Surface surface = m_sceneAudio.surfaceForMaterial(m_player.groundMaterial(), m_audioSettings.fallbackSurface);
        LOG_INFO("explore", "test: walking on '{}' -> {} ({} footsteps so far, last surface {})", m_sceneAudio.materialName(m_player.groundMaterial()),
                 audio::surfaceName(surface), audioStats.footstepsPlayed, audioStats.lastSurface);
    }
    if (frame == 1580 && !m_options.switchScenePath.empty() && audioReady && audioStats.outdoor < 0.05f) {
        float worst = -120.0f;
        for (audio::Bus b : {audio::Bus::Ambience, audio::Bus::Birds, audio::Bus::Wind, audio::Bus::Buffeting}) worst = std::max(worst, busDb(b, 1540, 1580));
        exploreCheck("quiet interior", worst < -70.0f,
                     std::format("indoors after the transition: ambience {:.1f}, birds {:.1f}, wind {:.1f}, buffeting {:.1f} dBFS; footsteps {:.1f} dBFS while walking (surface {})",
                                 busDb(audio::Bus::Ambience, 1540, 1580), busDb(audio::Bus::Birds, 1540, 1580), busDb(audio::Bus::Wind, 1540, 1580),
                                 busDb(audio::Bus::Buffeting, 1540, 1580), busDb(audio::Bus::Footsteps, 1430, 1500), audioStats.lastSurface));
    }
    if (frame == 1400 && !m_options.switchScenePath.empty()) {
        exploreCheck("grounded in the new scene", m_player.grounded(),
                     std::format("feet ({:.2f}, {:.2f}, {:.2f}) on '{}', {} emitters", m_player.feet().x, m_player.feet().y,
                                 m_player.feet().z, m_sceneAudio.materialName(m_player.groundMaterial()), m_sceneAudio.emitters().size()));
    }
    if (frame == 1560 && !m_options.switchScenePath.empty() && audioReady) {
        // After the switch the smoothed indoor/outdoor amount has settled (~1.5 s).
        const float windAfter = busDb(audio::Bus::Wind, 1500, 1560), ambienceAfter = busDb(audio::Bus::Ambience, 1500, 1560);
        const float outdoorAfter = audioStats.outdoor;
        const bool differ = std::abs(outdoorAfter - t.outdoorBefore) > 0.3f;
        const float indoorWind = outdoorAfter < t.outdoorBefore ? windAfter : t.windBefore;
        const float outdoorWind = outdoorAfter < t.outdoorBefore ? t.windBefore : windAfter;
        LOG_INFO("explore", "test: after the switch outdoor {:.2f} (before {:.2f}); wind {:.1f} dBFS (before {:.1f}), ambience {:.1f} dBFS "
                 "(before {:.1f})", outdoorAfter, t.outdoorBefore, windAfter, t.windBefore, ambienceAfter, t.ambienceBefore);
        if (differ && audioStats.windBed)
            exploreCheck("wind quieter indoors", indoorWind < outdoorWind - 6.0f,
                         std::format("wind bus {:.1f} dBFS in the more enclosed place vs {:.1f} dBFS in the open one", indoorWind, outdoorWind));
        int ambienceAt = 0, windAt = 0;
        const float ambienceStep = busMaxStepDb(audio::Bus::Ambience, 1320, 1560, 30, &ambienceAt);
        const float windStep = busMaxStepDb(audio::Bus::Wind, 1320, 1560, 30, &windAt);
        const float ambienceGainStep = t.maxGainStep(t.ambienceGain, 1320, 1560, 15), windGainStep = t.maxGainStep(t.windGain, 1320, 1560, 15);
        exploreCheck("smooth transition through the scene switch",
                     ambienceGainStep < 0.4f && windGainStep < 0.4f,
                     std::format("commanded gains change at most {:.2f} (ambience) / {:.2f} (wind) per 0.25 s (full = 1); output between "
                                 "0.5 s windows: ambience {:.1f} dB (frame {}), wind {:.1f} dB (frame {}); switch at frame 1360",
                                 ambienceGainStep, windGainStep, ambienceStep, ambienceAt, windStep, windAt));
        std::string trace;
        for (int f = 1320; f + 15 <= 1560; f += 15) trace += std::format(" {}:{:.1f}", f, busDb(audio::Bus::Wind, f, f + 15));
        LOG_INFO("explore", "test: wind bus per 0.25 s around the switch:{}", trace);
    }
    // --- covered outdoor place (archway, arcade, awning): the outdoors must stay audible ---------------
    // Searched automatically in the current scene: walkable ground with a roof 2-10 m above the
    // eyes but open views along the ground (at least 3 of 16 horizontal rays leave the scene).
    if (frame == 1600 && audioReady) {
        const float k = s.worldScale;
        const AABB& b = m_collision.bounds();
        float bestScore = -1.0f;
        constexpr int kGrid = 90;
        for (int i = 0; i < kGrid; ++i)
            for (int j = 0; j < kGrid; ++j) {
                const glm::vec3 top(glm::mix(b.min.x, b.max.x, (i + 0.5f) / kGrid), b.max.y, glm::mix(b.min.z, b.max.z, (j + 0.5f) / kGrid));
                // Ground: the lowest walkable surface under the column near the scene's walkable level.
                explore::RayHit ground;
                glm::vec3 from = top;
                bool found = false;
                for (int n = 0; n < 6 && m_collision.raycast(from, glm::vec3(0, -1, 0), from.y - b.min.y + 1.0f, ground); ++n) {
                    if (ground.normal.y > 0.8f && std::abs(ground.position.y - t.openSpot.y) < 0.6f * k) {
                        found = true;
                        break;
                    }
                    from = ground.position - glm::vec3(0, 0.01f, 0);
                }
                if (!found) continue;
                const glm::vec3 eye = ground.position + glm::vec3(0, s.eyeHeight, 0);
                if (m_sceneAudio.inIndoorZone(eye)) continue; // configured interiors are not covered outdoor places
                explore::RayHit roof;
                if (!m_collision.raycast(eye, glm::vec3(0, 1, 0), 10.0f * k, roof, true) || roof.distance < 0.6f * k) continue;
                std::vector<explore::Contact> contacts;
                m_collision.capsuleContacts(ground.position + glm::vec3(0, s.stepHeight + s.radius, 0),
                                            ground.position + glm::vec3(0, s.standingHeight - s.radius, 0), s.radius * 1.2f, contacts);
                if (!contacts.empty()) continue;
                int open = 0;
                for (int a = 0; a < 16; ++a) {
                    explore::RayHit h;
                    if (!m_collision.raycast(eye, horizontalDirection(a * glm::two_pi<float>() / 16.0f), 45.0f * k, h, true)) ++open;
                }
                if (open < 3) continue;
                // Prefer low roofs (a real archway / arcade) with few open directions (hardest case).
                const float score = 1.0f / roof.distance - 0.01f * static_cast<float>(open);
                if (score > bestScore) {
                    bestScore = score;
                    t.coveredSpot = ground.position;
                    t.coveredRoof = roof.distance / k;
                    t.coveredOpen = open;
                }
            }
        t.coveredFound = bestScore > 0.0f;
        if (t.coveredFound) {
            m_player.spawn(m_collision, t.coveredSpot + glm::vec3(0, 0.05f * k, 0), m_camera.yaw);
            m_sceneAudio.holdWind(0.6f);
            stop();
            LOG_INFO("explore", "test: covered spot ({:.1f}, {:.1f}, {:.1f}): roof {:.1f} m above the eyes, {} of 16 horizontal "
                     "directions open", t.coveredSpot.x, t.coveredSpot.y, t.coveredSpot.z, t.coveredRoof, t.coveredOpen);
        } else {
            LOG_INFO("explore", "test: no covered outdoor spot in this scene: archway checks skipped");
        }
    }
    if (frame == 1700 && t.coveredFound) {
        // Behind obstacles: every emitter's path from here.
        int blocked = 0, blockedOk = 0, direct = 0;
        std::string detail;
        for (size_t i = 0; i < m_sceneAudio.emitters().size(); ++i) {
            const audio::AudioEmitter e = m_sceneAudio.probeEmitter(i, m_camera.position);
            if (e.pathKind == 0) ++direct;
            else {
                ++blocked;
                if (e.pathGainTarget < 0.9f && (e.pathGainTarget < 0.05f || e.cutoffTarget < 17000.0f)) ++blockedOk;
            }
            detail += std::format(" [{} {} gain {:.2f} lp {:.0f} Hz]", i, e.pathKind == 0 ? "direct" : e.pathKind == 1 ? "through" : "diffracted",
                                  e.pathGainTarget, e.cutoffTarget);
        }
        exploreCheck("emitters behind obstacles are attenuated and filtered", blocked > 0 && blockedOk == blocked,
                     std::format("{} direct, {} blocked ({} quieter and duller):{}", direct, blocked, blockedOk, detail));
        // A call from the emitter with the strongest path to here (direct or around corners).
        size_t nearest = 0;
        float strongest = -1.0f;
        for (size_t i = 0; i < m_sceneAudio.emitters().size(); ++i) {
            const float gain = m_sceneAudio.probeEmitter(i, m_camera.position).pathGainTarget;
            if (gain > strongest) {
                strongest = gain;
                nearest = i;
            }
        }
        m_sceneAudio.stopBirdCalls();
        m_audioSettings.maxBirdCalls = 0;
        t.birdEmitter = m_sceneAudio.triggerBirdCall(nearest) ? static_cast<int>(nearest) : -1;
    }
    if (frame == 1760 && t.coveredFound) {
        t.coveredAmbience = busDb(audio::Bus::Ambience, 1700, 1760);
        t.coveredWind = busDb(audio::Bus::Wind, 1700, 1760);
        const float birds = busDb(audio::Bus::Birds, 1705, 1760);
        exploreCheck("outdoor ambience audible under cover", audioStats.outdoor > 0.8f && t.coveredAmbience > -50.0f && t.coveredWind > -70.0f,
                     std::format("under a roof {:.1f} m up (sky straight above {:.2f}): connection {:.2f}, outdoor {:.2f}; ambience {:.1f}, "
                                 "wind {:.1f} dBFS, {} openings", t.coveredRoof, audioStats.skyOpenness, audioStats.connection,
                                 audioStats.outdoor, t.coveredAmbience, t.coveredWind, t.coveredOpen));
        if (t.birdEmitter >= 0)
            exploreCheck("bird audible under cover", birds > -65.0f,
                         std::format("call from emitter {} ({:.0f} m): bird bus {:.1f} dBFS", t.birdEmitter,
                                     glm::distance(m_sceneAudio.emitters()[static_cast<size_t>(t.birdEmitter)].position, m_camera.position) / s.worldScale,
                                     birds));
        // Out into the open.
        m_player.spawn(m_collision, t.openSpot + glm::vec3(0, 0.05f * s.worldScale, 0), m_camera.yaw);
    }
    if (frame == 1880 && t.coveredFound) {
        const float openAmbience = busDb(audio::Bus::Ambience, 1820, 1880);
        exploreCheck("no drop-out between covered and open", t.coveredAmbience > openAmbience - 9.0f,
                     std::format("ambience {:.1f} dBFS under cover vs {:.1f} dBFS in the open (connection now {:.2f}); propagation "
                                 "{:.2f} ms of CPU and {} rays per second",
                                 t.coveredAmbience, openAmbience, audioStats.connection, audioStats.propagationMsPerSecond,
                                 audioStats.propagationRaysPerSecond));
        exploreCheck("propagation CPU cost", audioStats.propagationMsPerSecond < 10.0f,
                     std::format("{:.2f} ms per second ({} rays per second)", audioStats.propagationMsPerSecond, audioStats.propagationRaysPerSecond));
    }
    if (frame == 1890) {
        stop();
        m_sceneAudio.holdWind(-1.0f);
        LOG_INFO("explore", "EXPLORE SUMMARY: {} checks, {} failed; {} steps ({} sprint), {} jumps, {} landings; audio: {}, "
                 "{} footsteps / {} landings / {} jumps played, {} bird calls started",
                 t.checks, t.failures, t.stepEvents, t.sprintStepEvents, t.jumpEvents, t.landEvents,
                 audioReady ? "ready" : (m_audioEngine.available() ? "still decoding" : "no device"), audioStats.footstepsPlayed,
                 audioStats.landingsPlayed, audioStats.jumpsPlayed, audioStats.birdCallsStarted);
    }
}

} // namespace core
