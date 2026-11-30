// Audio asset discovery, decoding and offline processing.
//
// Discovery walks assets/audio recursively and classifies every .wav / .mp3 / .ogg / .flac file
// by its folder (the documented layout, plus the aliases the shipped assets use):
//   ambience/birds                         bird recordings (positional calls)
//   ambience/{nature,city,traffic}         outdoor atmosphere beds
//   ambience/wind      file name with "mic" -> microphone wind (camera buffeting effect)
//                      otherwise           -> wind ambience
//   ambience/night                         reserved (night ambience is not implemented yet)
//   footsteps/<surface>, character/footsteps/<surface>   walking recordings per surface
//   environment/{doors,leaves,machinery,objects}, ambience/door   environment sounds
//   player/{movement,clothing}, character/clothing          player sounds
// Nothing is assumed to exist: missing folders simply leave their category empty.
//
// Decoding happens once, on a worker thread, before anything plays (miniaudio decoders: WAV,
// MP3, FLAC built in, OGG through stb_vorbis). Long ambience recordings are decoded only up to
// a length cap. Processing done at load time, never during rendering: mono mix-down for
// positional sounds, biquad filters, loudness normalisation, seamless loops (crossfaded ends),
// and splitting continuous walking recordings into individual footsteps.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace audio {

struct PcmBuffer {
    std::vector<float> samples; // interleaved
    uint32_t channels = 1;
    uint32_t sampleRate = 48000;
    std::string name;
    uint64_t frames() const { return channels ? samples.size() / channels : 0; }
    double seconds() const { return sampleRate ? static_cast<double>(frames()) / sampleRate : 0.0; }
    bool empty() const { return samples.empty(); }
};

enum class AudioCategory {
    Birds,
    Atmosphere,   // nature / city / traffic beds
    WindAmbience,
    MicWind,      // wind striking a microphone
    Night,        // reserved
    Footsteps,
    Doors,
    Leaves,
    Machinery,
    Objects,
    PlayerMovement,
    Clothing,
    Unknown,
    Count
};
const char* audioCategoryName(AudioCategory category);

enum class Surface { Concrete, Wood, Gravel, Grass, Dirt, Tile, Count };
const char* surfaceName(Surface surface);
bool parseSurface(const std::string& name, Surface& out);

struct AudioFile {
    std::filesystem::path path;
    std::string relative;     // path below the audio root, for logs and the UI
    AudioCategory category = AudioCategory::Unknown;
    Surface surface = Surface::Concrete; // footsteps only
};

struct AudioDiscovery {
    std::filesystem::path root;
    bool rootExists = false;
    std::vector<AudioFile> files;
    std::vector<std::string> skipped; // unsupported or unclassified files, reserved categories
    uint32_t count(AudioCategory category) const;
};

AudioDiscovery discoverAudio(const std::filesystem::path& root);

// Decodes a file to float PCM at 'sampleRate'. mono = average the channels. maxSeconds > 0 stops
// after that much audio. Returns an empty buffer (and logs) on failure.
PcmBuffer decodeAudioFile(const std::filesystem::path& path, uint32_t sampleRate, bool mono, double maxSeconds,
                          std::string* error = nullptr, double* fileSeconds = nullptr);

// --- offline processing --------------------------------------------------------------------------
void lowPass(PcmBuffer& buffer, double cutoffHz, int passes = 1);  // 2nd-order Butterworth per pass
void highPass(PcmBuffer& buffer, double cutoffHz, int passes = 1);
float rmsLevel(const PcmBuffer& buffer);
void normalizeRms(PcmBuffer& buffer, float targetRms, float maxPeak = 0.9f);
// Crossfades the last 'seconds' into the start so the buffer loops without a seam.
void makeLoopable(PcmBuffer& buffer, double seconds);
// RMS per window (seconds) over the buffer.
std::vector<float> activityEnvelope(const PcmBuffer& buffer, double window);

// Splits a mono walking recording into single footsteps (one footfall per slice, at most
// 0.45 s, tail cut at the noise floor, band-cleaned, normalised); see audio_library.cpp.
struct FootstepSegmentStats {
    uint32_t onsets = 0;          // candidate footfalls found
    uint32_t kept = 0;
    uint32_t rejectedDouble = 0;  // a second strong transient inside the slice (two steps, scuff + step)
    uint32_t rejectedWeak = 0;    // too quiet against the recording's noise floor
    uint32_t rejectedShort = 0;
    float meanSeconds = 0.0f;     // mean length of the kept slices
};
std::vector<PcmBuffer> segmentFootsteps(const PcmBuffer& mono, FootstepSegmentStats* stats = nullptr);
// Evens out the loudness: the RMS envelope (window seconds) is pulled towards its mean by
// 'amount' (0 = unchanged, 1 = flat). Keeps the texture, removes bursts.
void compressDynamics(PcmBuffer& buffer, double window, float amount);
// A path the Windows file APIs accept even beyond MAX_PATH (extended-length prefix).
std::filesystem::path extendedPath(const std::filesystem::path& path);
// Stereo buffer from two mono buffers (left, right), as long as the shorter one.
PcmBuffer interleaveStereo(const PcmBuffer& left, const PcmBuffer& right);

} // namespace audio
