// Thin layer over the miniaudio engine (device, mixer, 3D spatializer).
//
//   buses       one sound group per category (ambience, birds, footsteps, wind ambience,
//               microphone buffeting) under the master volume; volume changes are faded
//   voices      a fixed pool of 64 voices. A voice plays a range of an in-memory PCM buffer
//               (no decoding while it plays), once or looped, positional (distance attenuation,
//               panning by direction relative to the listener) or not, with fades, pitch and pan
//   listener    follows the camera: position, forward, up
//   levels      a level meter after every bus (RMS and peak per channel of what the bus actually
//               delivers to the mixer), readable from the main thread: verifies that sound is
//               really produced, in the live device callback as well as offline
//   filter      every voice runs through its own low-pass (two cascaded one-pole stages, 12 dB
//               per octave, cutoff smoothed on the audio thread): obstruction, transmission and
//               diffraction make sounds duller without clicks; 20 kHz = transparent
//   gain        a voice's level lives in its fader only (the sound's own volume stays 1), so
//               fades, level changes and stop fades never multiply with each other
//
// All calls come from the main thread; miniaudio mixes on its own device thread. If no audio
// device can be opened the engine stays unavailable and every call is a no-op. Offline mode
// (tests) opens no device: the application pulls the mix with render(), in lockstep with its
// simulated time.
#pragma once

#include "audio/audio_library.h"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct ma_engine;

namespace audio {

enum class Bus : uint32_t { Ambience, Birds, Footsteps, Wind, Buffeting, Count };
const char* busName(Bus bus);

struct VoiceHandle {
    uint32_t index = ~0u;
    uint32_t generation = 0;
    bool valid() const { return index != ~0u; }
};

struct PlayParams {
    const PcmBuffer* buffer = nullptr;
    uint64_t startFrame = 0;
    uint64_t frameCount = 0;   // 0 = to the end
    Bus bus = Bus::Ambience;
    float volume = 1.0f;
    float pitch = 1.0f;
    float pan = 0.0f;          // non-positional voices
    bool loop = false;
    bool positional = false;
    glm::vec3 position{0.0f};
    float minDistance = 1.5f;  // full volume inside
    float maxDistance = 80.0f; // no further attenuation beyond
    float rolloff = 1.0f;      // inverse-distance rolloff
    float fadeInMs = 0.0f;
    float fadeOutMs = 0.0f;    // non-looping voices fade out over the end of their range
    float delayMs = 0.0f;      // start later
    // Positional voices only: 'position' is relative to the listener (listener space: +x right,
    // +y up, -z ahead) and follows it, e.g. footsteps under the camera.
    bool listenerRelative = false;
    float lowpassHz = 20000.0f;  // initial low-pass cutoff (see setLowpass)
};

// What a bus delivered since the last read: RMS per channel (linear) and peak.
struct BusLevel {
    float rmsLeft = 0.0f;
    float rmsRight = 0.0f;
    float peak = 0.0f;
    double seconds = 0.0;
    float rms() const;
    float dbfs() const; // RMS of both channels in dB full scale (-120 for silence)
};

class AudioEngine {
public:
    AudioEngine();
    ~AudioEngine();
    AudioEngine(const AudioEngine&) = delete;
    AudioEngine& operator=(const AudioEngine&) = delete;

    // offline = no device; the mix is pulled with render() (tests, captures).
    bool init(bool offline = false);
    void shutdown();
    bool offline() const { return m_offline; }
    // Offline mode: mixes 'frames' frames (interleaved stereo appended to 'out' if given).
    void render(uint32_t frames, std::vector<float>* out);
    // Level each bus delivered since the previous call (resets the meters).
    std::array<BusLevel, 5> readLevels();
    bool available() const { return m_engine != nullptr; }
    uint32_t sampleRate() const { return m_sampleRate; }
    const std::string& deviceName() const { return m_deviceName; }

    void setMasterVolume(float volume);
    void setBusVolume(Bus bus, float volume, float fadeMs = 120.0f);
    void setListener(const glm::vec3& position, const glm::vec3& forward, const glm::vec3& up);
    // Positional voices become centred, non-positional ones while spatialisation is off.
    void setSpatialization(bool enabled);
    bool spatialization() const { return m_spatial; }

    VoiceHandle play(const PlayParams& params);
    bool playing(VoiceHandle voice) const;
    void setVolume(VoiceHandle voice, float volume, float fadeMs = 0.0f);
    void setPitch(VoiceHandle voice, float pitch);
    void setPan(VoiceHandle voice, float pan);
    void setPosition(VoiceHandle voice, const glm::vec3& position);
    // Low-pass cutoff of the voice's filter; the audio thread glides to it (about 50 ms).
    void setLowpass(VoiceHandle voice, float cutoffHz);
    void stop(VoiceHandle voice, float fadeMs = 0.0f);
    // Stops every voice at once, including ones nobody holds a handle to any more (fading out,
    // finished but not yet reclaimed). Required before the buffers they read are freed.
    void stopAll();
    // Direction from the listener to a positional voice, in listener space (+x right, -z ahead).
    glm::vec3 directionToListener(VoiceHandle voice) const;

    // Returns finished voices to the pool. Call once per frame.
    void update();
    uint32_t activeVoices() const;
    uint32_t activeVoices(Bus bus) const;
    double timeSeconds() const;

private:
    struct Voice;
    Voice* get(VoiceHandle handle) const;
    void release(Voice& voice);

    ma_engine* m_engine = nullptr;
    bool m_offline = false;
    struct Groups;
    std::unique_ptr<Groups> m_groups;
    std::array<float, 5> m_busTarget{};
    std::unique_ptr<Voice[]> m_voices;
    uint32_t m_sampleRate = 48000;
    std::string m_deviceName;
    bool m_spatial = true;
};

} // namespace audio
