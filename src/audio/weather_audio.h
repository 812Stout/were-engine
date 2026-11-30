// Weather sound: rain beds, sheltered rain, surface layers, drains, runoff and thunder.
//
// Recordings are found in two places (nothing is downloaded or synthesised as a stand-in):
//   assets/audio/ambience/rain/      classified by file name: "thunder" -> thunder (a "strike" /
//                                    "crack" in the name -> near, else distant rumble), "rain" with
//                                    "ambience/ambiance" -> rain bed, "sewer" with "pipe/flow" ->
//                                    gutter / downspout flow, other "sewer" -> underground drainage
//   assets/audio/weather/<category>/ one folder per WeatherSound (rain_light, rain_heavy,
//                                    rain_concrete, rain_metal, rain_glass, rain_roof, rain_puddle,
//                                    wind_gust, thunder_near, thunder_distant, gutter, storm_drain,
//                                    sewer) for recordings supplied later
// Categories without a recording stay silent and are listed in stats().missing.
//
// Mixing:
//   rain beds    looped over the longest stretch without loud transients (the supplied beds contain
//                thunder claps, which must not repeat with the loop or contradict the lightning);
//                two voices at distant offsets and slightly different pitch decorrelate the loop.
//                Level ~ log(rain rate). Light rain uses a dedicated recording or, without one, a
//                high-passed copy of the bed (thinner, less roar) - stated as a stand-in in stats.
//   shelter      open-air bed scaled by the sky openness above the listener; under a roof a low-
//                passed layer (rain drumming on the roof / heard through it) takes over.
//   surfaces     concrete / metal / glass / puddle layers weighted by what is around the listener
//                (only with recordings).
//   drains       positional loops at the authored drains near the listener, level ~ inflow; the
//                underground layer is low-passed (heard through the grate).
//   thunder      one voice per lightning strike, delayed by distance / 343 m/s, attenuated and
//                low-passed with distance (air absorbs high frequencies: distant thunder rumbles,
//                near thunder cracks), panned to the strike's direction, random sample / pitch.
//   wind         the existing EnvironmentAudio wind model is driven by the weather's wind (the
//                application passes speed / direction / gustiness through its settings).
#pragma once

#include "audio/audio_engine.h"
#include "audio/audio_library.h"
#include "audio/environment_audio.h"

#include <glm/glm.hpp>

#include <array>
#include <atomic>
#include <filesystem>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace weather {
struct LightningStrike;
}

namespace audio {

enum class WeatherSound : uint32_t {
    RainLight,
    RainHeavy,
    RainConcrete,
    RainMetal,
    RainGlass,
    RainRoof,
    RainPuddle,
    WindGust,
    ThunderNear,
    ThunderDistant,
    Gutter,
    StormDrain,
    Sewer,
    Count
};
const char* weatherSoundName(WeatherSound sound);    // folder name
const char* weatherSoundLabel(WeatherSound sound);   // UI label

struct WeatherAudioDrain {
    glm::vec3 position{0.0f};  // scene units
    float inflow = 0.0f;       // m^3/s
    float capacity = 0.004f;   // m^3/s
    bool gutter = false;       // gutter / downspout (falling water) rather than a street inlet
};

struct WeatherAudioInputs {
    float rainIntensity = 0.0f;  // mm/h
    float snowIntensity = 0.0f;
    float volume = 1.0f;         // weather audio volume (developer UI)
    float master = 1.0f;         // scene audio master
    float skyOpenness = 1.0f;    // share of open sky above the listener (EnvironmentAudio probe)
    float outdoor = 1.0f;        // 0 sealed room .. 1 outdoors
    float puddles = 0.0f;        // 0..1 standing water around the listener
    float runoff = 0.0f;         // discharge measure of moving water near the listener
    float concrete = 1.0f, metal = 0.0f, glass = 0.0f; // surroundings (shares)
    float worldScale = 1.0f;     // scene units per metre
    double time = 0.0;           // weather clock (seconds)
    std::vector<WeatherAudioDrain> drains;
};

struct WeatherAudioStats {
    bool loaded = false;
    std::array<uint32_t, static_cast<size_t>(WeatherSound::Count)> recordings{};
    std::vector<std::string> files;     // "<category>: <file> (<seconds> s, loop <a>-<b> s)"
    std::vector<std::string> missing;   // categories without a recording
    bool lightRainStandIn = false;      // light rain = high-passed heavy bed
    float rainOpenGain = 0.0f, rainShelteredGain = 0.0f, rainLightGain = 0.0f;
    float drainGain = 0.0f, runoffGain = 0.0f;
    uint32_t thunderPlayed = 0;
    float lastThunderDistance = 0.0f;
    float lastThunderDelay = 0.0f;
    uint32_t activeDrainVoices = 0;
};

class WeatherAudio {
public:
    ~WeatherAudio();
    void init(AudioEngine* engine, const std::filesystem::path& audioRoot);
    void shutdown();
    bool ready() const { return m_loaded.load(std::memory_order_acquire); }

    // Plays thunder for strikes not yet heard (marks them), updates beds and emitters.
    void update(float dt, const ListenerState& listener, const WeatherAudioInputs& inputs,
                std::vector<weather::LightningStrike>& strikes);
    // Silences everything (weather disabled); loops restart when sound is needed again.
    void silence();
    const WeatherAudioStats& stats() const { return m_stats; }

private:
    struct Sample {
        PcmBuffer pcm;
        std::string file;
    };
    struct Loop {
        VoiceHandle voice;
        float gain = 0.0f;
    };
    struct DrainVoice {
        int drain = -1;
        VoiceHandle flow, underground;
    };
    void load(std::filesystem::path root);
    void ensureLoop(Loop& loop, const Sample* sample, float pitch, uint64_t offset, float lowpass);
    void setLoopGain(Loop& loop, float gain, float fadeMs = 400.0f);
    const Sample* pick(WeatherSound sound, int& lastIndex);
    void playThunder(const weather::LightningStrike& strike, const ListenerState& listener, const WeatherAudioInputs& inputs);

    AudioEngine* m_engine = nullptr;
    std::thread m_loader;
    std::atomic<bool> m_loaded{false};
    std::array<std::vector<Sample>, static_cast<size_t>(WeatherSound::Count)> m_samples;
    Sample m_lightStandIn;            // high-passed bed when no light-rain recording exists
    Loop m_rainA, m_rainB, m_rainSheltered, m_rainLight;
    Loop m_concrete, m_metal, m_glass, m_puddle, m_runoff;
    std::vector<DrainVoice> m_drainVoices;
    std::array<int, static_cast<size_t>(WeatherSound::Count)> m_lastPick{};
    std::mt19937 m_rng{20261114u};
    float m_drift = 0.0f, m_driftTarget = 0.0f;
    double m_nextDrift = 0.0;
    WeatherAudioStats m_stats;
};

} // namespace audio
