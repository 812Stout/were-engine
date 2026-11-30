// Scene audio: ambience, environmental wind, microphone wind buffeting, birds and footsteps.
//
//   ambience     a continuous stereo bed. Atmosphere recordings if any exist; otherwise the
//                longest bird recording (a city park: birds, distant traffic, light wind) stands
//                in. Two layers of it crossfade with the listener's surroundings: the open-air
//                layer outdoors, a muffled (low-passed) layer indoors, smoothed over ~1.5 s.
//   wind         environmental wind: dedicated wind recordings if any exist; otherwise derived
//                from the microphone wind recordings - band-limited to the airy 250-2500 Hz
//                "whoosh" (the microphone rumble and crackle removed), decorrelated left/right.
//                Its level follows a shared gust model (slowly wandering base, random gusts with
//                attack / hold / release), leans towards the side the wind comes from, and is
//                reduced and muffled behind buildings (upwind rays) and indoors (sky rays).
//   buffeting    wind hitting the virtual camera's microphone: a listener effect, never a 3D
//                emitter. A sub-150 Hz rumble and a wider flutter layer from the microphone
//                recordings, gated: only when the wind at the microphone (gust level x relative
//                airflow x facing into it x exposure) passes a threshold, and then in irregular
//                bursts. Facing away from the wind, sheltered or indoors it fades out.
//   birds        positional emitters above rooftops and in tree canopies (scene geometry, or
//                audio_config/<scene>_emitters.txt) calling at random intervals: high-passed
//                excerpts of the bird recordings, chosen where they are active, distance
//                attenuated (inverse, 8 m reference) and panned; geometry in between makes a
//                call quieter (never silent); a few calls overlap at most.
//   footsteps    one footfall per step event of the character controller, from the slices cut
//                out of the walking recordings for the surface underfoot. Per surface one
//                recording is used (one pair of shoes, one acoustic), samples in random order
//                without immediate repeats, per-step pitch / level variation. Played attached
//                to the listener at the ground under the camera, slightly left or right.
//                Sprinting reuses the same samples (the controller's gait makes them faster),
//                a little louder and higher; landings reuse a footfall, low-passed, pitched down
//                and scaled by the impact speed; a jump plays a quiet push-off.
#pragma once

#include "audio/audio_engine.h"
#include "audio/audio_library.h"
#include "core/math.h"
#include "explore/character_controller.h"

#include <glm/glm.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace scene {
struct Scene;
}
namespace dbg {
class DebugDraw;
}

namespace audio {

// Wind as the audio sees it. Static for now; a weather system can overwrite it every frame.
struct WindParameters {
    glm::vec3 direction{0.6f, 0.0f, 0.8f}; // direction the wind blows towards (normalised in use)
    float speed = 6.0f;                    // m/s: the wind's intensity
    float gustiness = 0.6f;                // 0 = steady, 1 = strongly gusting
    float gustFrequency = 0.12f;           // gusts per second on average
};

struct EnvironmentAudioSettings {
    float master = 0.8f;
    float ambience = 0.6f;
    float birds = 0.9f;
    float footsteps = 0.8f;
    float windAmbience = 0.6f;  // environmental wind
    float buffeting = 0.6f;     // microphone buffeting volume
    float buffetingIntensity = 0.7f;
    bool buffetingEnabled = true;
    bool spatial = true;
    bool debugEmitters = false;
    int maxBirdCalls = 3;
    float birdIntervalMin = 4.0f;  // seconds between an emitter's calls
    float birdIntervalMax = 14.0f;
    Surface fallbackSurface = Surface::Concrete;
    WindParameters wind;
};

struct ListenerState {
    glm::vec3 position{0.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
    float groundDepth = 1.65f;  // distance from the ears down to the ground contact point
};

struct AudioEmitter {
    enum class Kind { BirdRoof, BirdTree, Bird } kind = Kind::Bird;
    glm::vec3 position{0.0f};
    float loudness = 1.0f;
    double nextCall = 0.0;
    VoiceHandle voice;
    float callVolume = 0.0f;      // level of the current call before propagation
    float occlusion = 1.0f;       // current path gain (1 = direct, clear line of sight)
    uint32_t calls = 0;
    // Propagation (see EnvironmentAudio::propagate): targets and smoothed current values.
    int pathKind = 0;             // 0 direct, 1 transmission, 2 diffraction
    float pathGainTarget = 1.0f, pathGain = 1.0f;
    float cutoffTarget = 20000.0f, cutoff = 20000.0f;
    glm::vec3 virtualTarget{0.0f}, virtualPosition{0.0f}; // where the sound appears to come from
};
const char* emitterKindName(AudioEmitter::Kind kind);

// One line per discovered file: what became of it.
struct AudioFileReport {
    std::string file;
    std::string role;   // what it is used for
    bool loaded = false;
    std::string detail; // duration / slices, or why it failed
};

struct EnvironmentAudioStats {
    bool deviceAvailable = false;
    bool loaded = false;
    uint32_t filesDecoded = 0;
    uint32_t filesFailed = 0;
    double secondsDecoded = 0.0;
    uint64_t bytes = 0;
    double loadSeconds = 0.0;
    std::array<uint32_t, static_cast<size_t>(Surface::Count)> footstepSamples{};
    std::array<std::string, static_cast<size_t>(Surface::Count)> footstepSource{};
    uint32_t birdSources = 0;
    bool atmosphereBed = false;
    bool atmosphereFromBirds = false;
    bool windBed = false;
    bool windFromMicrophone = false;
    bool buffetingAvailable = false;
    uint32_t emitters = 0;
    bool emittersFromFile = false;
    uint32_t activeBirdCalls = 0;
    uint32_t birdCallsStarted = 0;
    uint32_t birdCallsOccluded = 0;
    uint32_t footstepsPlayed = 0;
    uint32_t landingsPlayed = 0;
    uint32_t jumpsPlayed = 0;
    std::string lastSurface;
    std::string lastGroundMaterial;
    float skyOpenness = 1.0f;     // smoothed share of open sky straight above the listener
    float windExposure = 1.0f;    // smoothed share of open space upwind
    float outdoor = 1.0f;         // smoothed connection gate: 0 sealed room .. 1 outdoors (also covered outdoors)
    float connection = 1.0f;      // smoothed acoustic connection to the outdoors (probe, 0..1)
    float propagationMsPerSecond = 0.0f;   // CPU time of the acoustic rays
    uint32_t propagationRaysPerSecond = 0;
    float gust = 0.0f;            // shared gust model: wind strength factor (~0.2 calm .. ~1.3 gust)
    float windLevel = 0.0f;       // environmental wind gain sent to the open-air layer
    float ambienceGain = 0.0f;    // combined (power) gain of the ambience layers as commanded
    float windGain = 0.0f;        // combined (power) gain of the wind layers as commanded
    float buffetingDrive = 0.0f;  // 0..1: how much the microphone is being hit
    float buffetingLevel = 0.0f;  // current rumble gain (with the bursts)
    float facing = 1.0f;          // 0.25 facing away .. 1 facing into the airflow
    std::vector<AudioFileReport> files;
    std::vector<std::string> missing; // sounds that still need recordings
};

class EnvironmentAudio {
public:
    ~EnvironmentAudio();

    // Discovers the assets and starts decoding them on a worker thread.
    void init(AudioEngine* engine, const std::filesystem::path& audioRoot);
    void shutdown();
    const AudioDiscovery& discovery() const { return m_discovery; }

    // Scene change: material -> surface table (with overrides from 'surfaceFile'), emitter
    // placement (from 'emitterFile' if it exists, otherwise automatic). The collision world must
    // outlive the next setScene / shutdown.
    // 'zonesFile' (optional): lines "indoor|outdoor minX minY minZ maxX maxY maxZ"; inside a
    // zone the indoor / outdoor decision is taken from it instead of the sky rays.
    // Scene units per real metre (acoustic distances are real metres).
    void setWorldScale(float k) {
        waitForAcousticJob();
        m_worldScale = k > 0.0f ? k : 1.0f;
    }
    void setScene(const scene::Scene& scene, const explore::CollisionWorld* world, const std::filesystem::path& emitterFile,
                  const std::filesystem::path& surfaceFile, const std::filesystem::path& zonesFile = {});

    void update(float dt, const ListenerState& listener, const EnvironmentAudioSettings& settings,
                const std::vector<explore::FootstepEvent>& events);

    void drawDebug(dbg::DebugDraw& draw, const glm::vec3& listener) const;
    const std::vector<AudioEmitter>& emitters() const { return m_emitters; }
    void placeEmittersAutomatically();
    bool saveEmitters(const std::filesystem::path& file) const;
    bool saveSurfaceOverrides(const std::filesystem::path& file) const;

    Surface surfaceForMaterial(int material, Surface fallback) const;
    void setSurfaceOverride(int material, Surface surface);
    const std::string& materialName(int material) const;
    const EnvironmentAudioStats& stats() const { return m_stats; }
    // Test hooks: start a call on emitter i now; force a gust now.
    bool triggerBirdCall(size_t emitter);
    void triggerGust(float strength);
    void stopBirdCalls();
    bool inIndoorZone(const glm::vec3& p) const {
        for (const Zone& z : m_zones)
            if (z.indoor && glm::all(glm::greaterThanEqual(p, z.box.min)) && glm::all(glm::lessThanEqual(p, z.box.max))) return true;
        return false;
    }
    // Test hook: hold the gust model at a fixed strength (negative = release).
    void holdWind(float strength) { m_windHold = strength; }
    // Test hook: propagation path of emitter i from 'listener' (kind 0 direct, 1 through
    // surfaces, 2 diffracted), without changing the playing call.
    AudioEmitter probeEmitter(size_t i, const glm::vec3& listener) {
        AudioEmitter e = m_emitters[i];
        propagate(e, listener);
        return e;
    }
    bool ready() const { return m_loaded.load(std::memory_order_acquire); }
    VoiceHandle emitterVoice(size_t emitter) const { return emitter < m_emitters.size() ? m_emitters[emitter].voice : VoiceHandle{}; }

private:
    struct BirdSource {
        PcmBuffer pcm;                 // mono, high-passed
        std::vector<float> activity;   // RMS per 100 ms
        float threshold = 0.0f;
    };
    struct LoopLayer {
        PcmBuffer pcm;
        VoiceHandle voice;
    };
    void loadAssets();
    void report(const AudioFile& file, const char* role, bool loaded, const std::string& detail);
    void playFootstep(const explore::FootstepEvent& event, const ListenerState& listener, const EnvironmentAudioSettings& settings);
    bool startBirdCall(AudioEmitter& emitter);
    struct MaterialAcoustics {
        float transmission = 0.01f;  // fraction of sound passing through
        float cutoffHz = 400.0f;     // low-pass of what passes
        float absorption = 0.03f;    // fraction of a reflection absorbed
    };
    struct RaisedOpening {
        glm::vec3 base, top;
    };
    struct Probe {
        float connection = 1.0f, sky = 1.0f, exposure = 1.0f;
        std::vector<glm::vec3> openings;
        std::vector<RaisedOpening> raised;
        uint32_t rays = 0;
    };
    struct Path {
        int kind = 0;
        float gain = 1.0f, cutoff = 20000.0f;
        glm::vec3 virtualPosition{0.0f};
        uint32_t rays = 0;
    };
    struct JobResult {
        Probe probe;
        std::vector<std::pair<size_t, Path>> paths;
        double seconds = 0.0;
        uint32_t rays = 0;
        uint64_t emitterGeneration = 0;
    };
    Probe computeProbe(const glm::vec3& origin, const glm::vec3& windDirection, float rotation) const;
    Path computePath(const glm::vec3& emitter, const glm::vec3& listener, const Probe& probe) const;
    static void applyPath(AudioEmitter& emitter, const Path& path);
    void propagate(AudioEmitter& emitter, const glm::vec3& listener);
    void pollAcousticJob(const ListenerState& listener, const EnvironmentAudioSettings& settings);
    void waitForAcousticJob();
    void classifyAcoustics(const scene::Scene& scene);
    const MaterialAcoustics& acoustics(int material) const;
    void accountPropagation(std::chrono::steady_clock::time_point start, uint32_t rays);
    void updateGusts(float dt, const WindParameters& wind);
    void updateBeds(const ListenerState& listener, const EnvironmentAudioSettings& settings);
    void updateBuffeting(float dt, const ListenerState& listener, const EnvironmentAudioSettings& settings);
    void keepLooping(LoopLayer& layer, Bus bus);
    Surface availableSurface(Surface wanted) const;
    float random(float lo, float hi);

    AudioEngine* m_engine = nullptr;
    AudioDiscovery m_discovery;
    std::thread m_loader;
    std::atomic<bool> m_loaded{false};
    std::mutex m_reportMutex;

    // Decoded assets (written by the loader thread before m_loaded, read-only afterwards).
    std::array<std::vector<PcmBuffer>, static_cast<size_t>(Surface::Count)> m_steps;
    std::array<std::vector<PcmBuffer>, static_cast<size_t>(Surface::Count)> m_heavySteps;
    std::vector<BirdSource> m_birds;
    LoopLayer m_ambienceOpen, m_ambienceMuffled;
    LoopLayer m_windOpen, m_windMuffled;
    LoopLayer m_rumble, m_flutter;

    // Scene.
    const explore::CollisionWorld* m_world = nullptr;
    std::vector<std::string> m_materialNames;
    std::vector<Surface> m_materialSurfaces;
    std::map<std::string, Surface> m_surfaceOverrides;
    std::vector<AudioEmitter> m_emitters;
    std::vector<glm::vec3> m_roofCandidates;
    std::vector<glm::vec3> m_treeCandidates;
    core::AABB m_sceneBounds;
    float m_groundLevel = 0.0f;
    struct Zone {
        core::AABB box;
        bool indoor = true;
    };
    std::vector<Zone> m_zones;

    // Playback state.
    double m_time = 0.0;
    std::mt19937 m_rng{20261113u};
    std::deque<VoiceHandle> m_footstepVoices;
    std::array<int, static_cast<size_t>(Surface::Count)> m_lastStep{};
    std::array<int, static_cast<size_t>(Surface::Count)> m_secondLastStep{};
    glm::vec3 m_lastListener{0.0f};
    glm::vec3 m_listenerVelocity{0.0f};
    bool m_haveListener = false;
    double m_nextQuery = 0.0;
    float m_skyTarget = 1.0f, m_exposureTarget = 1.0f, m_connectionTarget = 1.0f;
    float m_worldScale = 1.0f;
    float m_probeRotation = 0.0f;
    Probe m_probe;
    bool m_probeKnown = false;
    std::future<JobResult> m_job;
    uint64_t m_emitterGeneration = 0;
    std::vector<MaterialAcoustics> m_materialAcoustics;
    double m_propagationSeconds = 0.0, m_propagationWindow = 0.0;
    uint32_t m_propagationRays = 0;
    bool m_environmentKnown = false; // first measurement taken (adopted directly, not faded in)
    // Gust model.
    float m_windBase = 0.35f, m_windBaseTarget = 0.35f;
    double m_nextBaseChange = 0.0, m_nextGust = 2.0;
    struct Gust {
        double start = 0.0;
        float peak = 0.0f, attack = 1.0f, hold = 1.0f, release = 2.0f;
    };
    std::vector<Gust> m_gusts;
    float m_windHold = -1.0f;
    // Buffeting bursts.
    float m_burst = 0.0f, m_burstTarget = 0.0f;
    double m_nextBurst = 0.0;
    EnvironmentAudioStats m_stats;
};

} // namespace audio
