#include "audio/weather_audio.h"

#include "core/log.h"
#include "weather/weather_system.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace audio {

namespace {

constexpr size_t kCount = static_cast<size_t>(WeatherSound::Count);
constexpr double kBedMaxSeconds = 75.0;     // decoded per rain bed (memory: ~29 MB stereo float)
constexpr double kLoopMaxSeconds = 60.0;

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// Longest stretch of the recording without loud transients (thunder claps in a rain bed), with a
// margin around each event for its tail. Returns [start, start + count) in frames.
bool quietRegion(const PcmBuffer& pcm, double minSeconds, double maxSeconds, uint64_t& start, uint64_t& count) {
    const double window = 0.1;
    std::vector<float> envelope = activityEnvelope(pcm, window);
    if (envelope.size() < 20) return false;
    std::vector<float> sorted = envelope;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2), sorted.end());
    const float median = std::max(sorted[sorted.size() / 2], 1e-6f);
    std::vector<uint8_t> loud(envelope.size(), 0);
    const int margin = 25; // windows (2.5 s) of tail after, 0.5 s before an event
    for (size_t i = 0; i < envelope.size(); ++i) {
        if (envelope[i] <= median * 2.0f) continue;
        const size_t a = i >= 5 ? i - 5 : 0;
        const size_t b = std::min(envelope.size(), i + static_cast<size_t>(margin));
        for (size_t k = a; k < b; ++k) loud[k] = 1;
    }
    size_t bestStart = 0, bestLength = 0, runStart = 0;
    for (size_t i = 0; i <= loud.size(); ++i) {
        if (i == loud.size() || loud[i]) {
            if (i - runStart > bestLength) {
                bestLength = i - runStart;
                bestStart = runStart;
            }
            runStart = i + 1;
        }
    }
    if (static_cast<double>(bestLength) * window < minSeconds) return false;
    const double seconds = std::min(static_cast<double>(bestLength) * window, maxSeconds);
    start = static_cast<uint64_t>(static_cast<double>(bestStart) * window * pcm.sampleRate);
    count = static_cast<uint64_t>(seconds * pcm.sampleRate);
    count = std::min<uint64_t>(count, pcm.frames() - std::min<uint64_t>(start, pcm.frames()));
    return count > 0;
}

PcmBuffer slice(const PcmBuffer& pcm, uint64_t start, uint64_t count) {
    PcmBuffer out;
    out.channels = pcm.channels;
    out.sampleRate = pcm.sampleRate;
    out.name = pcm.name;
    const auto first = pcm.samples.begin() + static_cast<std::ptrdiff_t>(start * pcm.channels);
    out.samples.assign(first, first + static_cast<std::ptrdiff_t>(count * pcm.channels));
    return out;
}

} // namespace

const char* weatherSoundName(WeatherSound sound) {
    switch (sound) {
    case WeatherSound::RainLight: return "rain_light";
    case WeatherSound::RainHeavy: return "rain_heavy";
    case WeatherSound::RainConcrete: return "rain_concrete";
    case WeatherSound::RainMetal: return "rain_metal";
    case WeatherSound::RainGlass: return "rain_glass";
    case WeatherSound::RainRoof: return "rain_roof";
    case WeatherSound::RainPuddle: return "rain_puddle";
    case WeatherSound::WindGust: return "wind_gust";
    case WeatherSound::ThunderNear: return "thunder_near";
    case WeatherSound::ThunderDistant: return "thunder_distant";
    case WeatherSound::Gutter: return "gutter";
    case WeatherSound::StormDrain: return "storm_drain";
    case WeatherSound::Sewer: return "sewer";
    default: return "unknown";
    }
}

const char* weatherSoundLabel(WeatherSound sound) {
    switch (sound) {
    case WeatherSound::RainLight: return "Light rain";
    case WeatherSound::RainHeavy: return "Heavy rain";
    case WeatherSound::RainConcrete: return "Rain on concrete";
    case WeatherSound::RainMetal: return "Rain on metal";
    case WeatherSound::RainGlass: return "Rain on glass";
    case WeatherSound::RainRoof: return "Rain on rooftops";
    case WeatherSound::RainPuddle: return "Rain into puddles";
    case WeatherSound::WindGust: return "Wind gusts";
    case WeatherSound::ThunderNear: return "Nearby thunder";
    case WeatherSound::ThunderDistant: return "Distant thunder";
    case WeatherSound::Gutter: return "Gutter / downspout flow";
    case WeatherSound::StormDrain: return "Water entering storm drains";
    case WeatherSound::Sewer: return "Underground drainage";
    default: return "?";
    }
}

WeatherAudio::~WeatherAudio() { shutdown(); }

void WeatherAudio::init(AudioEngine* engine, const std::filesystem::path& audioRoot) {
    shutdown();
    m_engine = engine;
    m_lastPick.fill(-1);
    if (!engine || !engine->available()) return;
    m_loader = std::thread([this, audioRoot] { load(audioRoot); });
}

void WeatherAudio::shutdown() {
    if (m_loader.joinable()) m_loader.join();
    // Voices read the buffers freed below: stop all of them at once (not faded).
    if (m_engine && m_engine->available() && ready()) {
        m_engine->stopAll();
        for (Loop* l : {&m_rainA, &m_rainB, &m_rainSheltered, &m_rainLight, &m_concrete, &m_metal, &m_glass, &m_puddle, &m_runoff})
            *l = Loop{};
        m_drainVoices.clear();
    }
    m_loaded.store(false);
    for (auto& v : m_samples) v.clear();
    m_lightStandIn = Sample{};
    m_stats = WeatherAudioStats{};
}

void WeatherAudio::load(std::filesystem::path root) {
    const uint32_t rate = m_engine->sampleRate();
    std::array<std::vector<Sample>, kCount> samples;
    std::vector<std::string> files;
    const auto add = [&](WeatherSound sound, const std::filesystem::path& path) {
        const bool bed = sound == WeatherSound::RainHeavy || sound == WeatherSound::RainLight || sound == WeatherSound::RainRoof;
        std::string error;
        double fileSeconds = 0.0;
        PcmBuffer pcm = decodeAudioFile(path, rate, false, bed ? kBedMaxSeconds : 60.0, &error, &fileSeconds);
        if (pcm.empty()) {
            files.push_back(std::format("{}: {} (failed: {})", weatherSoundName(sound), path.filename().string(), error));
            return;
        }
        std::string loopInfo;
        const bool thunder = sound == WeatherSound::ThunderNear || sound == WeatherSound::ThunderDistant;
        if (!thunder && sound != WeatherSound::WindGust) {
            uint64_t start = 0, count = 0;
            if (quietRegion(pcm, 10.0, kLoopMaxSeconds, start, count)) {
                pcm = slice(pcm, start, count);
                loopInfo = std::format(", loop {:.1f}-{:.1f} s without transients", static_cast<double>(start) / rate,
                                       static_cast<double>(start + count) / rate);
            } else {
                compressDynamics(pcm, 0.5, 0.8f); // no quiet stretch: flatten bursts instead
                loopInfo = ", dynamics flattened (no transient-free stretch)";
            }
            makeLoopable(pcm, 2.0);
            normalizeRms(pcm, 0.09f);
        } else {
            normalizeRms(pcm, 0.16f, 0.95f);
        }
        files.push_back(std::format("{}: {} ({:.1f} s{})", weatherSoundName(sound), path.filename().string(),
                                    fileSeconds > 0.0 ? fileSeconds : pcm.seconds(), loopInfo));
        samples[static_cast<size_t>(sound)].push_back(Sample{std::move(pcm), path.filename().string()});
    };

    std::error_code ec;
    // 1. The supplied rain folder, classified by name.
    const std::filesystem::path rainDir = root / "ambience" / "rain";
    if (std::filesystem::is_directory(rainDir, ec)) {
        std::vector<std::filesystem::path> paths;
        for (const auto& entry : std::filesystem::directory_iterator(rainDir, ec))
            if (entry.is_regular_file()) paths.push_back(entry.path());
        std::sort(paths.begin(), paths.end());
        for (const auto& path : paths) {
            const std::string name = lower(path.filename().string());
            const std::string ext = lower(path.extension().string());
            if (ext != ".wav" && ext != ".mp3" && ext != ".ogg" && ext != ".flac") continue;
            const bool rain = contains(name, "rain");
            if (contains(name, "thunder") && !rain)
                add(contains(name, "strike") || contains(name, "crack") ? WeatherSound::ThunderNear : WeatherSound::ThunderDistant, path);
            else if (rain && (contains(name, "ambience") || contains(name, "ambiance")))
                add(WeatherSound::RainHeavy, path);
            else if (contains(name, "sewer") && (contains(name, "pipe") || contains(name, "flow")))
                add(WeatherSound::Gutter, path);
            else if (contains(name, "sewer") || contains(name, "drain"))
                add(WeatherSound::Sewer, path);
            else if (rain)
                add(WeatherSound::RainHeavy, path);
        }
    }
    // 2. Dedicated category folders (recordings supplied later).
    for (size_t c = 0; c < kCount; ++c) {
        const std::filesystem::path dir = root / "weather" / weatherSoundName(static_cast<WeatherSound>(c));
        if (!std::filesystem::is_directory(dir, ec)) continue;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string ext = lower(entry.path().extension().string());
            if (ext == ".wav" || ext == ".mp3" || ext == ".ogg" || ext == ".flac") add(static_cast<WeatherSound>(c), entry.path());
        }
    }

    // Light rain stand-in: the bed without its low roar.
    WeatherAudioStats stats;
    if (samples[static_cast<size_t>(WeatherSound::RainLight)].empty() && !samples[static_cast<size_t>(WeatherSound::RainHeavy)].empty()) {
        m_lightStandIn = samples[static_cast<size_t>(WeatherSound::RainHeavy)].front();
        highPass(m_lightStandIn.pcm, 700.0, 2);
        normalizeRms(m_lightStandIn.pcm, 0.07f);
        m_lightStandIn.file += " (high-passed stand-in)";
        stats.lightRainStandIn = true;
    }
    for (size_t c = 0; c < kCount; ++c) {
        stats.recordings[c] = static_cast<uint32_t>(samples[c].size());
        if (samples[c].empty()) stats.missing.push_back(weatherSoundLabel(static_cast<WeatherSound>(c)));
    }
    stats.files = std::move(files);
    stats.loaded = true;
    m_samples = std::move(samples);
    m_stats = std::move(stats);
    LOG_INFO("audio", "Weather audio: {} recordings, missing: {}", m_stats.files.size(),
             m_stats.missing.empty() ? std::string("none") : std::to_string(m_stats.missing.size()) + " categories");
    for (const std::string& f : m_stats.files) LOG_INFO("audio", "  weather {}", f);
    m_loaded.store(true, std::memory_order_release);
}

const WeatherAudio::Sample* WeatherAudio::pick(WeatherSound sound, int& lastIndex) {
    const auto& list = m_samples[static_cast<size_t>(sound)];
    if (list.empty()) return nullptr;
    int index = static_cast<int>(std::uniform_int_distribution<size_t>(0, list.size() - 1)(m_rng));
    if (list.size() > 1 && index == lastIndex) index = (index + 1) % static_cast<int>(list.size());
    lastIndex = index;
    return &list[static_cast<size_t>(index)];
}

void WeatherAudio::ensureLoop(Loop& loop, const Sample* sample, float pitch, uint64_t offset, float lowpass) {
    if (!sample || m_engine->playing(loop.voice)) return;
    PlayParams p;
    p.buffer = &sample->pcm;
    p.startFrame = 0;
    p.loop = true;
    p.bus = Bus::Ambience;
    p.volume = 0.0f;
    p.pitch = pitch;
    p.lowpassHz = lowpass;
    (void)offset;
    loop.voice = m_engine->play(p);
    loop.gain = 0.0f;
}

void WeatherAudio::setLoopGain(Loop& loop, float gain, float fadeMs) {
    if (!loop.voice.valid()) return;
    if (std::abs(gain - loop.gain) < 0.003f) return;
    m_engine->setVolume(loop.voice, gain, fadeMs);
    loop.gain = gain;
}

void WeatherAudio::silence() {
    for (Loop* l : {&m_rainA, &m_rainB, &m_rainSheltered, &m_rainLight, &m_concrete, &m_metal, &m_glass, &m_puddle, &m_runoff}) {
        if (l->voice.valid()) m_engine->stop(l->voice, 600.0f);
        *l = Loop{};
    }
    for (DrainVoice& d : m_drainVoices) {
        if (d.flow.valid()) m_engine->stop(d.flow, 600.0f);
        if (d.underground.valid()) m_engine->stop(d.underground, 600.0f);
    }
    m_drainVoices.clear();
}

void WeatherAudio::playThunder(const weather::LightningStrike& strike, const ListenerState& listener, const WeatherAudioInputs& inputs) {
    const bool close = strike.distance < 2000.0f;
    WeatherSound category = close ? WeatherSound::ThunderNear : WeatherSound::ThunderDistant;
    if (m_samples[static_cast<size_t>(category)].empty())
        category = close ? WeatherSound::ThunderDistant : WeatherSound::ThunderNear;
    const Sample* sample = pick(category, m_lastPick[static_cast<size_t>(category)]);
    if (!sample) return;
    const double delay = strike.distance / 343.0;                 // speed of sound
    const double age = inputs.time - strike.time;
    const double wait = std::max(0.0, delay - age);
    // Air absorbs high frequencies with distance; level falls with distance (line source ~ 1/sqrt
    // near the channel, spherical far away - approximated).
    const float d = strike.distance;
    const float gain = std::clamp(strike.intensity * 1600.0f / (d + 400.0f), 0.05f, 1.2f);
    const float cutoff = std::clamp(16000.0f * std::exp(-d / 1400.0f), 180.0f, 16000.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    PlayParams p;
    p.buffer = &sample->pcm;
    p.bus = Bus::Ambience;
    p.volume = gain * inputs.volume;
    p.pitch = 0.85f + 0.25f * u(m_rng);
    p.delayMs = static_cast<float>(wait * 1000.0);
    p.lowpassHz = cutoff;
    p.fadeOutMs = 400.0f;
    // Direction of the strike, placed at a fixed distance (the level is set above, not by the spatialiser).
    const glm::vec3 horizontal = glm::length(glm::vec2(strike.position.x, strike.position.z)) > 1.0f
                                     ? glm::normalize(glm::vec3(strike.position.x, 0.0f, strike.position.z))
                                     : glm::vec3(0.0f, 0.0f, 1.0f);
    p.positional = true;
    p.position = listener.position + horizontal * (30.0f * inputs.worldScale) + glm::vec3(0.0f, 10.0f * inputs.worldScale, 0.0f);
    p.minDistance = 1e6f; // no distance attenuation by the spatialiser
    p.maxDistance = 2e6f;
    m_engine->play(p);
    ++m_stats.thunderPlayed;
    m_stats.lastThunderDistance = d;
    m_stats.lastThunderDelay = static_cast<float>(delay);
}

void WeatherAudio::update(float dt, const ListenerState& listener, const WeatherAudioInputs& inputs,
                          std::vector<weather::LightningStrike>& strikes) {
    if (!m_engine || !m_engine->available() || !ready()) return;
    const float volume = std::clamp(inputs.volume, 0.0f, 2.0f);

    // --- thunder ----------------------------------------------------------------------------
    for (weather::LightningStrike& s : strikes) {
        if (s.thunderPlayed) continue;
        s.thunderPlayed = true;
        const double late = inputs.time - s.time - s.distance / 343.0;
        if (late > 1.0) continue; // audio was not ready in time: skip rather than play late
        playThunder(s, listener, inputs);
    }

    // --- rain beds ----------------------------------------------------------------------------
    const float rain = std::max(inputs.rainIntensity, 0.0f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    // Slow natural variation of the downpour (+-1.5 dB every few seconds).
    if (inputs.time >= m_nextDrift) {
        m_driftTarget = (u(m_rng) - 0.5f) * 0.35f;
        m_nextDrift = inputs.time + 3.0 + 6.0 * u(m_rng);
    }
    m_drift += (m_driftTarget - m_drift) * std::min(1.0f, dt * 0.5f);
    const float level = rain > 0.05f ? std::clamp(0.3f + 0.3f * std::log10(1.0f + rain), 0.0f, 1.0f) * (1.0f + m_drift) : 0.0f;
    const float heavy = std::clamp((rain - 2.0f) / 10.0f, 0.0f, 1.0f);
    const float open = std::clamp(inputs.skyOpenness, 0.0f, 1.0f);
    const float sheltered = std::clamp((1.0f - open) * inputs.outdoor + (1.0f - inputs.outdoor) * 0.6f, 0.0f, 1.0f);
    const auto& beds = m_samples[static_cast<size_t>(WeatherSound::RainHeavy)];
    const auto& lights = m_samples[static_cast<size_t>(WeatherSound::RainLight)];
    const auto& roofs = m_samples[static_cast<size_t>(WeatherSound::RainRoof)];
    const Sample* bedA = beds.empty() ? nullptr : &beds[0];
    const Sample* bedB = beds.size() > 1 ? &beds[1] : nullptr;
    const Sample* light = !lights.empty() ? &lights[0] : (m_lightStandIn.pcm.empty() ? nullptr : &m_lightStandIn);
    const Sample* roof = !roofs.empty() ? &roofs[0] : (bedB ? bedB : bedA);
    if (level > 0.0f) {
        ensureLoop(m_rainA, bedA, 1.0f, 0, 20000.0f);
        ensureLoop(m_rainB, bedB, 0.97f, 0, 20000.0f);
        ensureLoop(m_rainSheltered, roof, roofs.empty() ? 0.92f : 1.0f, 0, roofs.empty() ? 1100.0f : 20000.0f);
        ensureLoop(m_rainLight, light, 1.0f, 0, 20000.0f);
    }
    const float heavyGain = level * (0.35f + 0.65f * heavy) * volume * inputs.master;
    const float lightGain = level * (1.0f - heavy) * volume * inputs.master;
    const float split = bedB ? 0.7f : 1.0f; // two decorrelated beds share the level
    setLoopGain(m_rainA, heavyGain * open * split);
    setLoopGain(m_rainB, heavyGain * open * split);
    setLoopGain(m_rainSheltered, (heavyGain + lightGain * 0.5f) * sheltered * 0.8f);
    setLoopGain(m_rainLight, lightGain * open);
    m_stats.rainOpenGain = heavyGain * open;
    m_stats.rainShelteredGain = (heavyGain + lightGain * 0.5f) * sheltered * 0.8f;
    m_stats.rainLightGain = lightGain * open;

    // --- surface layers (only with recordings) -------------------------------------------------
    const auto surfaceLayer = [&](Loop& loop, WeatherSound sound, float weight) {
        const auto& list = m_samples[static_cast<size_t>(sound)];
        if (list.empty()) return;
        if (level > 0.0f && weight > 0.01f) ensureLoop(loop, &list[0], 1.0f, 0, 20000.0f);
        setLoopGain(loop, level * weight * open * volume * inputs.master);
    };
    surfaceLayer(m_concrete, WeatherSound::RainConcrete, inputs.concrete * (1.0f - inputs.puddles));
    surfaceLayer(m_metal, WeatherSound::RainMetal, inputs.metal);
    surfaceLayer(m_glass, WeatherSound::RainGlass, inputs.glass);
    surfaceLayer(m_puddle, WeatherSound::RainPuddle, inputs.puddles);

    // --- runoff near the listener ---------------------------------------------------------------
    const auto& gutters = m_samples[static_cast<size_t>(WeatherSound::Gutter)];
    const float runoffGain = std::clamp(inputs.runoff * 25.0f, 0.0f, 0.45f) * volume * inputs.master;
    if (!gutters.empty()) {
        if (runoffGain > 0.01f) ensureLoop(m_runoff, &gutters[0], 1.08f, 0, 2600.0f);
        setLoopGain(m_runoff, runoffGain, 800.0f);
    }
    m_stats.runoffGain = runoffGain;

    // --- drains: the nearest four with water going in --------------------------------------------
    const float ws = std::max(inputs.worldScale, 1e-4f);
    std::vector<std::pair<float, int>> candidates;
    for (size_t i = 0; i < inputs.drains.size(); ++i) {
        const float d = glm::length(inputs.drains[i].position - listener.position) / ws;
        if (d < 35.0f && inputs.drains[i].inflow > 1e-5f) candidates.emplace_back(d, static_cast<int>(i));
    }
    std::sort(candidates.begin(), candidates.end());
    if (candidates.size() > 4) candidates.resize(4);
    // Stop voices of drains no longer selected.
    std::erase_if(m_drainVoices, [&](DrainVoice& v) {
        const bool keep = std::any_of(candidates.begin(), candidates.end(), [&](const auto& c) { return c.second == v.drain; });
        if (!keep) {
            if (v.flow.valid()) m_engine->stop(v.flow, 800.0f);
            if (v.underground.valid()) m_engine->stop(v.underground, 800.0f);
        }
        return !keep;
    });
    const auto& inlets = m_samples[static_cast<size_t>(WeatherSound::StormDrain)];
    const auto& sewers = m_samples[static_cast<size_t>(WeatherSound::Sewer)];
    float drainGainSum = 0.0f;
    for (const auto& [distance, index] : candidates) {
        const WeatherAudioDrain& drain = inputs.drains[static_cast<size_t>(index)];
        auto it = std::find_if(m_drainVoices.begin(), m_drainVoices.end(), [&](const DrainVoice& v) { return v.drain == index; });
        if (it == m_drainVoices.end()) {
            DrainVoice v;
            v.drain = index;
            const Sample* flow = drain.gutter || inlets.empty() ? (gutters.empty() ? nullptr : &gutters[0]) : &inlets[0];
            if (flow) {
                PlayParams p;
                p.buffer = &flow->pcm;
                p.loop = true;
                p.bus = Bus::Ambience;
                p.volume = 0.0f;
                p.pitch = 0.94f + 0.12f * u(m_rng);
                p.positional = true;
                p.position = drain.position;
                p.minDistance = 1.0f * ws;
                p.maxDistance = 30.0f * ws;
                p.fadeInMs = 600.0f;
                v.flow = m_engine->play(p);
            }
            if (!sewers.empty()) {
                PlayParams p;
                p.buffer = &sewers[0].pcm;
                p.loop = true;
                p.bus = Bus::Ambience;
                p.volume = 0.0f;
                p.positional = true;
                p.position = drain.position - glm::vec3(0.0f, 1.0f * ws, 0.0f);
                p.minDistance = 1.0f * ws;
                p.maxDistance = 15.0f * ws;
                p.lowpassHz = 700.0f; // heard through the grate
                p.fadeInMs = 600.0f;
                v.underground = m_engine->play(p);
            }
            m_drainVoices.push_back(v);
            it = m_drainVoices.end() - 1;
        }
        const float g = std::clamp(std::sqrt(drain.inflow / std::max(drain.capacity, 1e-4f)), 0.0f, 1.0f) * volume * inputs.master;
        if (it->flow.valid()) m_engine->setVolume(it->flow, g * 0.9f, 300.0f);
        if (it->underground.valid()) m_engine->setVolume(it->underground, g * 0.45f, 300.0f);
        drainGainSum += g;
    }
    m_stats.drainGain = drainGainSum;
    m_stats.activeDrainVoices = static_cast<uint32_t>(m_drainVoices.size());
}

} // namespace audio
