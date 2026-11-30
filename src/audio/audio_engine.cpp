#include "audio/audio_engine.h"

#include "core/log.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
// OGG support through stb_vorbis (header part before miniaudio, implementation after).
#define STB_VORBIS_HEADER_ONLY
#include <stb_vorbis.c>
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>
#undef STB_VORBIS_HEADER_ONLY
#include <stb_vorbis.c>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <cmath>

namespace audio {

namespace {
constexpr uint32_t kVoiceCount = 64;
}

const char* busName(Bus bus) {
    switch (bus) {
    case Bus::Ambience: return "ambience";
    case Bus::Birds: return "birds";
    case Bus::Footsteps: return "footsteps";
    case Bus::Wind: return "wind";
    case Bus::Buffeting: return "microphone buffeting";
    default: return "?";
    }
}

// Pass-through node after each bus that accumulates what flows through it (audio thread) for
// the main thread to read.
struct MeterNode {
    ma_node_base base; // must be first: miniaudio sees a MeterNode as an ma_node
    uint32_t channels = 2;
    std::atomic<double> sumLeft{0.0};
    std::atomic<double> sumRight{0.0};
    std::atomic<float> peak{0.0f};
    std::atomic<uint64_t> frames{0};
};

namespace {

void meterProcess(ma_node* node, const float** framesIn, ma_uint32* frameCountIn, float** framesOut, ma_uint32* frameCountOut) {
    auto* meter = reinterpret_cast<MeterNode*>(node);
    const ma_uint32 count = std::min(*frameCountIn, *frameCountOut);
    const uint32_t channels = meter->channels;
    const float* in = framesIn[0];
    float* out = framesOut[0];
    double left = 0.0, right = 0.0;
    float peak = 0.0f;
    for (ma_uint32 f = 0; f < count; ++f) {
        for (uint32_t c = 0; c < channels; ++c) out[f * channels + c] = in[f * channels + c];
        const float l = in[f * channels];
        const float r = channels > 1 ? in[f * channels + 1] : l;
        left += static_cast<double>(l) * l;
        right += static_cast<double>(r) * r;
        peak = std::max(peak, std::max(std::abs(l), std::abs(r)));
    }
    *frameCountIn = count;
    *frameCountOut = count;
    meter->sumLeft.fetch_add(left, std::memory_order_relaxed);
    meter->sumRight.fetch_add(right, std::memory_order_relaxed);
    float previous = meter->peak.load(std::memory_order_relaxed);
    while (peak > previous && !meter->peak.compare_exchange_weak(previous, peak, std::memory_order_relaxed)) {}
    meter->frames.fetch_add(count, std::memory_order_relaxed);
}

ma_node_vtable kMeterVtable = {meterProcess, nullptr, 1, 1, 0};

// Per-voice low-pass: two cascaded one-pole stages per channel. The main thread sets a target
// cutoff; the coefficient glides towards it once per block, so changes never click.
struct FilterNode {
    ma_node_base base; // first: miniaudio sees a FilterNode as an ma_node
    uint32_t channels = 2;
    uint32_t sampleRate = 48000;
    std::atomic<float> targetHz{20000.0f};
    std::atomic<bool> reset{true};
    float coefficient = 1.0f;
    float state[2][8] = {};
};

float onePoleCoefficient(float cutoffHz, uint32_t sampleRate) {
    if (cutoffHz >= 19000.0f) return 1.0f; // transparent
    return 1.0f - std::exp(-6.2831853f * std::max(cutoffHz, 20.0f) / static_cast<float>(sampleRate));
}

void filterProcess(ma_node* node, const float** framesIn, ma_uint32* frameCountIn, float** framesOut, ma_uint32* frameCountOut) {
    auto* filter = reinterpret_cast<FilterNode*>(node);
    const ma_uint32 count = std::min(*frameCountIn, *frameCountOut);
    const uint32_t channels = std::min<uint32_t>(filter->channels, 8u);
    const float* in = framesIn[0];
    float* out = framesOut[0];
    const float target = onePoleCoefficient(filter->targetHz.load(std::memory_order_relaxed), filter->sampleRate);
    if (filter->reset.exchange(false, std::memory_order_relaxed)) {
        filter->coefficient = target;
        for (uint32_t c = 0; c < channels; ++c) filter->state[0][c] = filter->state[1][c] = in[c];
    }
    // Glide: about 50 ms to the new coefficient whatever the block size.
    const float glide = 1.0f - std::exp(-static_cast<float>(count) / (0.05f * static_cast<float>(filter->sampleRate)));
    const float a0 = filter->coefficient;
    const float a1 = a0 + (target - a0) * glide;
    filter->coefficient = a1;
    if (a0 >= 1.0f && a1 >= 1.0f) {
        for (ma_uint32 i = 0; i < count * channels; ++i) out[i] = in[i];
        for (uint32_t c = 0; c < channels; ++c) filter->state[0][c] = filter->state[1][c] = count ? in[(count - 1) * channels + c] : 0.0f;
    } else {
        for (ma_uint32 f = 0; f < count; ++f) {
            const float a = a0 + (a1 - a0) * (static_cast<float>(f) / static_cast<float>(count));
            for (uint32_t c = 0; c < channels; ++c) {
                float& s0 = filter->state[0][c];
                float& s1 = filter->state[1][c];
                s0 += a * (in[f * channels + c] - s0);
                s1 += a * (s0 - s1);
                out[f * channels + c] = s1;
            }
        }
    }
    *frameCountIn = count;
    *frameCountOut = count;
}

ma_node_vtable kFilterVtable = {filterProcess, nullptr, 1, 1, 0};

} // namespace

float BusLevel::rms() const { return std::sqrt(0.5f * (rmsLeft * rmsLeft + rmsRight * rmsRight)); }
float BusLevel::dbfs() const {
    const float r = rms();
    return r > 1e-6f ? 20.0f * std::log10(r) : -120.0f;
}

struct AudioEngine::Groups {
    std::array<ma_sound_group, static_cast<size_t>(Bus::Count)> groups{};
    std::array<bool, static_cast<size_t>(Bus::Count)> initialized{};
    std::array<std::unique_ptr<MeterNode>, static_cast<size_t>(Bus::Count)> meters;
    std::array<std::unique_ptr<FilterNode>, kVoiceCount> filters; // one per voice
};

struct AudioEngine::Voice {
    ma_audio_buffer_ref source{};
    ma_sound sound{};
    bool active = false;
    bool positional = false;
    bool looping = false;
    bool stopping = false;
    ma_uint64 endFadeAtMs = 0;  // engine time at which the end-of-range fade starts (0 = none)
    float endFadeMs = 0.0f;
    Bus bus = Bus::Ambience;
    uint32_t generation = 0;
};

AudioEngine::AudioEngine() : m_groups(std::make_unique<Groups>()), m_voices(std::make_unique<Voice[]>(kVoiceCount)) {}

AudioEngine::~AudioEngine() { shutdown(); }

bool AudioEngine::init(bool offline) {
    if (m_engine) return true;
    auto* engine = new ma_engine;
    ma_engine_config config = ma_engine_config_init();
    config.listenerCount = 1;
    if (offline) {
        config.noDevice = MA_TRUE;
        config.channels = 2;
        config.sampleRate = 48000;
    }
    m_offline = offline;
    const ma_result result = ma_engine_init(&config, engine);
    if (result != MA_SUCCESS) {
        delete engine;
        LOG_WARN("audio", "No audio device could be opened ({}): running without sound", ma_result_description(result));
        return false;
    }
    m_engine = engine;
    m_sampleRate = ma_engine_get_sample_rate(m_engine);
    if (ma_device* device = ma_engine_get_device(m_engine)) {
        char name[256] = {};
        ma_device_get_name(device, ma_device_type_playback, name, sizeof(name), nullptr);
        m_deviceName = name;
    } else {
        m_deviceName = "offline mix (no device)";
    }
    const ma_uint32 channels = ma_engine_get_channels(m_engine);
    for (uint32_t b = 0; b < static_cast<uint32_t>(Bus::Count); ++b) {
        if (ma_sound_group_init(m_engine, 0, nullptr, &m_groups->groups[b]) != MA_SUCCESS) continue;
        m_groups->initialized[b] = true;
        m_busTarget[b] = 1.0f;
        // bus -> meter -> endpoint
        auto meter = std::make_unique<MeterNode>();
        meter->channels = channels;
        ma_node_config nodeConfig = ma_node_config_init();
        nodeConfig.vtable = &kMeterVtable;
        nodeConfig.pInputChannels = &channels;
        nodeConfig.pOutputChannels = &channels;
        if (ma_node_init(ma_engine_get_node_graph(m_engine), &nodeConfig, nullptr, &meter->base) == MA_SUCCESS) {
            ma_node_attach_output_bus(&meter->base, 0, ma_engine_get_endpoint(m_engine), 0);
            ma_node_attach_output_bus(&m_groups->groups[b], 0, &meter->base, 0);
            m_groups->meters[b] = std::move(meter);
        }
    }
    for (uint32_t i = 0; i < kVoiceCount; ++i) {
        auto filter = std::make_unique<FilterNode>();
        filter->channels = channels;
        filter->sampleRate = m_sampleRate;
        ma_node_config nodeConfig = ma_node_config_init();
        nodeConfig.vtable = &kFilterVtable;
        nodeConfig.pInputChannels = &channels;
        nodeConfig.pOutputChannels = &channels;
        if (ma_node_init(ma_engine_get_node_graph(m_engine), &nodeConfig, nullptr, &filter->base) == MA_SUCCESS)
            m_groups->filters[i] = std::move(filter);
    }
    ma_engine_listener_set_world_up(m_engine, 0, 0.0f, 1.0f, 0.0f);
    LOG_INFO("audio", "Audio device '{}': {} Hz, {} channels, {} voices", m_deviceName, m_sampleRate,
             ma_engine_get_channels(m_engine), kVoiceCount);
    return true;
}

void AudioEngine::shutdown() {
    if (!m_engine) return;
    for (uint32_t i = 0; i < kVoiceCount; ++i)
        if (m_voices[i].active) release(m_voices[i]);
    for (auto& filter : m_groups->filters)
        if (filter) {
            ma_node_uninit(&filter->base, nullptr);
            filter.reset();
        }
    for (uint32_t b = 0; b < static_cast<uint32_t>(Bus::Count); ++b)
        if (m_groups->initialized[b]) ma_sound_group_uninit(&m_groups->groups[b]);
    for (auto& meter : m_groups->meters)
        if (meter) {
            ma_node_uninit(&meter->base, nullptr);
            meter.reset();
        }
    m_groups->initialized = {};
    ma_engine_uninit(m_engine);
    delete m_engine;
    m_engine = nullptr;
}

void AudioEngine::setMasterVolume(float volume) {
    if (m_engine) ma_engine_set_volume(m_engine, std::clamp(volume, 0.0f, 2.0f));
}

void AudioEngine::setBusVolume(Bus bus, float volume, float fadeMs) {
    // The bus level lives in the group's fader only (its volume stays 1): a level change fades
    // from wherever the fader is now.
    const size_t b = static_cast<size_t>(bus);
    if (!m_engine || !m_groups->initialized[b]) return;
    const float target = std::clamp(volume, 0.0f, 2.0f);
    if (std::abs(m_busTarget[b] - target) < 1e-4f) return;
    m_busTarget[b] = target;
    ma_sound_group_set_fade_in_milliseconds(&m_groups->groups[b], -1.0f, target, static_cast<ma_uint64>(std::max(fadeMs, 1.0f)));
}

void AudioEngine::render(uint32_t frames, std::vector<float>* out) {
    if (!m_engine || !m_offline || frames == 0) return;
    const ma_uint32 channels = ma_engine_get_channels(m_engine);
    std::vector<float> scratch;
    std::vector<float>& target = out ? *out : scratch;
    const size_t offset = target.size();
    target.resize(offset + static_cast<size_t>(frames) * channels);
    ma_uint64 read = 0;
    ma_engine_read_pcm_frames(m_engine, target.data() + offset, frames, &read);
    target.resize(offset + static_cast<size_t>(read) * channels);
}

std::array<BusLevel, 5> AudioEngine::readLevels() {
    std::array<BusLevel, 5> levels{};
    if (!m_engine) return levels;
    for (size_t b = 0; b < levels.size(); ++b) {
        MeterNode* meter = m_groups->meters[b].get();
        if (!meter) continue;
        const uint64_t frames = meter->frames.exchange(0, std::memory_order_relaxed);
        const double left = meter->sumLeft.exchange(0.0, std::memory_order_relaxed);
        const double right = meter->sumRight.exchange(0.0, std::memory_order_relaxed);
        levels[b].peak = meter->peak.exchange(0.0f, std::memory_order_relaxed);
        if (frames == 0) continue;
        levels[b].rmsLeft = static_cast<float>(std::sqrt(left / static_cast<double>(frames)));
        levels[b].rmsRight = static_cast<float>(std::sqrt(right / static_cast<double>(frames)));
        levels[b].seconds = static_cast<double>(frames) / m_sampleRate;
    }
    return levels;
}

void AudioEngine::setListener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up) {
    if (!m_engine) return;
    ma_engine_listener_set_position(m_engine, 0, position.x, position.y, position.z);
    ma_engine_listener_set_direction(m_engine, 0, forward.x, forward.y, forward.z);
    ma_engine_listener_set_world_up(m_engine, 0, up.x, up.y, up.z);
}

void AudioEngine::setSpatialization(bool enabled) {
    if (enabled == m_spatial) return;
    m_spatial = enabled;
    for (uint32_t i = 0; i < kVoiceCount; ++i)
        if (m_voices[i].active && m_voices[i].positional)
            ma_sound_set_spatialization_enabled(&m_voices[i].sound, enabled ? MA_TRUE : MA_FALSE);
}

AudioEngine::Voice* AudioEngine::get(VoiceHandle handle) const {
    if (!m_engine || handle.index >= kVoiceCount) return nullptr;
    Voice& v = m_voices[handle.index];
    return v.active && v.generation == handle.generation ? &v : nullptr;
}

void AudioEngine::release(Voice& voice) {
    ma_sound_uninit(&voice.sound);
    ma_audio_buffer_ref_uninit(&voice.source);
    voice.active = false;
    ++voice.generation;
}

VoiceHandle AudioEngine::play(const PlayParams& p) {
    if (!m_engine || !p.buffer || p.buffer->empty()) return {};
    const uint64_t frames = p.buffer->frames();
    if (p.startFrame >= frames) return {};
    const uint64_t count = p.frameCount ? std::min(p.frameCount, frames - p.startFrame) : frames - p.startFrame;
    uint32_t index = kVoiceCount;
    for (uint32_t i = 0; i < kVoiceCount; ++i)
        if (!m_voices[i].active) {
            index = i;
            break;
        }
    if (index == kVoiceCount) return {}; // pool exhausted: drop the sound
    Voice& v = m_voices[index];
    const float* data = p.buffer->samples.data() + p.startFrame * p.buffer->channels;
    if (ma_audio_buffer_ref_init(ma_format_f32, p.buffer->channels, data, count, &v.source) != MA_SUCCESS) return {};
    v.source.sampleRate = p.buffer->sampleRate;
    const ma_uint32 flags = (p.positional ? 0u : MA_SOUND_FLAG_NO_SPATIALIZATION);
    if (ma_sound_init_from_data_source(m_engine, &v.source, flags, &m_groups->groups[static_cast<size_t>(p.bus)], &v.sound) != MA_SUCCESS) {
        ma_audio_buffer_ref_uninit(&v.source);
        return {};
    }
    // sound -> this voice's low-pass -> bus
    if (FilterNode* filter = m_groups->filters[index].get()) {
        filter->targetHz.store(std::clamp(p.lowpassHz, 20.0f, 20000.0f), std::memory_order_relaxed);
        filter->reset.store(true, std::memory_order_relaxed);
        ma_node_attach_output_bus(&filter->base, 0, &m_groups->groups[static_cast<size_t>(p.bus)], 0);
        ma_node_attach_output_bus(&v.sound, 0, &filter->base, 0);
    }
    v.active = true;
    v.stopping = false;
    v.positional = p.positional;
    v.looping = p.loop;
    v.bus = p.bus;
    ma_sound_set_looping(&v.sound, p.loop ? MA_TRUE : MA_FALSE);
    ma_sound_set_pitch(&v.sound, std::clamp(p.pitch, 0.25f, 4.0f));
    ma_sound_set_doppler_factor(&v.sound, 0.0f);
    if (p.positional) {
        if (p.listenerRelative) ma_sound_set_positioning(&v.sound, ma_positioning_relative);
        ma_sound_set_position(&v.sound, p.position.x, p.position.y, p.position.z);
        ma_sound_set_attenuation_model(&v.sound, ma_attenuation_model_inverse);
        ma_sound_set_min_distance(&v.sound, p.minDistance);
        ma_sound_set_max_distance(&v.sound, p.maxDistance);
        ma_sound_set_rolloff(&v.sound, p.rolloff);
        ma_sound_set_spatialization_enabled(&v.sound, m_spatial ? MA_TRUE : MA_FALSE);
    } else {
        ma_sound_set_pan(&v.sound, std::clamp(p.pan, -1.0f, 1.0f));
    }
    // The level lives in the fader; the sound's own volume stays 1 (see the header).
    const float volume = std::max(p.volume, 0.0f);
    const ma_uint64 now = ma_engine_get_time_in_milliseconds(m_engine);
    const ma_uint64 startMs = now + static_cast<ma_uint64>(std::max(p.delayMs, 0.0f));
    ma_sound_set_volume(&v.sound, 1.0f);
    // The fader is set directly (the sound is not started, the audio thread does not touch it):
    // going through miniaudio's deferred fade slot, a level change in the same frame would replace
    // it before it is applied and the sound would start from the fader's default of 1 - a burst
    // at full volume.
    const ma_uint64 fadeFrames = p.fadeInMs > 0.0f ? static_cast<ma_uint64>(p.fadeInMs * 0.001f * static_cast<float>(m_sampleRate)) : 0;
    ma_fader_set_fade(&v.sound.engineNode.fader, p.fadeInMs > 0.0f ? 0.0f : volume, volume, fadeFrames);
    // miniaudio keeps a single pending fade per sound, and a fade scheduled for later leaves the
    // fader at 1 until it starts: the end-of-range fade is therefore started by update() when
    // its time comes, never scheduled here.
    v.endFadeAtMs = 0;
    if (!p.loop && p.fadeOutMs > 0.0f) {
        const double durationMs = static_cast<double>(count) * 1000.0 / p.buffer->sampleRate / std::clamp(p.pitch, 0.25f, 4.0f);
        const double fade = std::min<double>(p.fadeOutMs, durationMs * 0.5);
        v.endFadeAtMs = startMs + static_cast<ma_uint64>(std::max(durationMs - fade, 1.0));
        v.endFadeMs = static_cast<float>(fade);
    }
    if (p.delayMs > 0.0f) ma_sound_set_start_time_in_milliseconds(&v.sound, startMs);
    ma_sound_start(&v.sound);
    return {index, v.generation};
}

bool AudioEngine::playing(VoiceHandle handle) const {
    const Voice* v = get(handle);
    return v && (v->looping || !ma_sound_at_end(&v->sound));
}

void AudioEngine::setVolume(VoiceHandle handle, float volume, float fadeMs) {
    Voice* v = get(handle);
    if (!v || v->stopping) return; // a stop fade owns the fader now
    const float target = std::max(volume, 0.0f);
    if (fadeMs > 0.0f)
        ma_sound_set_fade_in_milliseconds(&v->sound, -1.0f, target, static_cast<ma_uint64>(fadeMs));
    else
        ma_sound_set_fade_in_pcm_frames(&v->sound, target, target, 0);
}

void AudioEngine::setPitch(VoiceHandle handle, float pitch) {
    if (Voice* v = get(handle)) ma_sound_set_pitch(&v->sound, std::clamp(pitch, 0.25f, 4.0f));
}

void AudioEngine::setPan(VoiceHandle handle, float pan) {
    if (Voice* v = get(handle)) ma_sound_set_pan(&v->sound, std::clamp(pan, -1.0f, 1.0f));
}

void AudioEngine::setLowpass(VoiceHandle handle, float cutoffHz) {
    if (!get(handle)) return;
    if (FilterNode* filter = m_groups->filters[handle.index].get())
        filter->targetHz.store(std::clamp(cutoffHz, 20.0f, 20000.0f), std::memory_order_relaxed);
}

void AudioEngine::setPosition(VoiceHandle handle, const glm::vec3& position) {
    if (Voice* v = get(handle)) ma_sound_set_position(&v->sound, position.x, position.y, position.z);
}

void AudioEngine::stop(VoiceHandle handle, float fadeMs) {
    Voice* v = get(handle);
    if (!v) return;
    if (fadeMs > 0.0f) {
        ma_sound_stop_with_fade_in_milliseconds(&v->sound, static_cast<ma_uint64>(fadeMs));
        v->stopping = true;
        v->looping = false; // reclaimed once the fade has finished
        ma_sound_set_looping(&v->sound, MA_FALSE);
    } else {
        release(*v);
    }
}

void AudioEngine::stopAll() {
    if (!m_engine) return;
    for (uint32_t i = 0; i < kVoiceCount; ++i)
        if (m_voices[i].active) release(m_voices[i]);
}

glm::vec3 AudioEngine::directionToListener(VoiceHandle handle) const {
    const Voice* v = get(handle);
    if (!v || !v->positional) return glm::vec3(0.0f);
    // Listener-space direction of the sound: transform the world-space offset by the listener frame.
    const ma_vec3f lp = ma_engine_listener_get_position(m_engine, 0);
    const ma_vec3f ld = ma_engine_listener_get_direction(m_engine, 0);
    const ma_vec3f sp = ma_sound_get_position(&v->sound);
    const glm::vec3 forward = glm::normalize(glm::vec3(ld.x, ld.y, ld.z));
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0.0f, 1.0f, 0.0f)));
    const glm::vec3 up = glm::cross(right, forward);
    const glm::vec3 offset(sp.x - lp.x, sp.y - lp.y, sp.z - lp.z);
    const float length = glm::length(offset);
    if (length < 1e-6f) return glm::vec3(0.0f);
    return glm::vec3(glm::dot(offset, right), glm::dot(offset, up), -glm::dot(offset, forward)) / length;
}

void AudioEngine::update() {
    if (!m_engine) return;
    const ma_uint64 now = ma_engine_get_time_in_milliseconds(m_engine);
    for (uint32_t i = 0; i < kVoiceCount; ++i) {
        Voice& v = m_voices[i];
        if (!v.active) continue;
        if (!v.stopping && v.endFadeAtMs && now >= v.endFadeAtMs) {
            ma_sound_stop_with_fade_in_milliseconds(&v.sound, static_cast<ma_uint64>(std::max(v.endFadeMs, 1.0f)));
            v.stopping = true;
        }
        const bool ended = ma_sound_at_end(&v.sound) || (!v.looping && !ma_sound_is_playing(&v.sound) &&
                                                         ma_sound_get_time_in_pcm_frames(&v.sound) > 0);
        if (ended) release(v);
    }
}

uint32_t AudioEngine::activeVoices() const {
    uint32_t n = 0;
    for (uint32_t i = 0; i < kVoiceCount; ++i) n += m_voices[i].active ? 1 : 0;
    return n;
}

uint32_t AudioEngine::activeVoices(Bus bus) const {
    uint32_t n = 0;
    for (uint32_t i = 0; i < kVoiceCount; ++i) n += m_voices[i].active && m_voices[i].bus == bus ? 1 : 0;
    return n;
}

double AudioEngine::timeSeconds() const {
    return m_engine ? static_cast<double>(ma_engine_get_time_in_milliseconds(m_engine)) / 1000.0 : 0.0;
}

} // namespace audio
