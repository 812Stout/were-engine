#include "audio/audio_library.h"

#include "core/log.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <miniaudio.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <numbers>

namespace audio {

namespace {

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// RBJ biquad (direct form I), applied per channel.
struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
    static Biquad make(bool lowPassFilter, double cutoff, double sampleRate) {
        const double q = 0.70710678;
        const double w0 = 2.0 * std::numbers::pi * std::clamp(cutoff, 10.0, sampleRate * 0.45) / sampleRate;
        const double alpha = std::sin(w0) / (2.0 * q), cw = std::cos(w0);
        Biquad f;
        const double a0 = 1.0 + alpha;
        if (lowPassFilter) {
            f.b0 = (1.0 - cw) / 2.0 / a0;
            f.b1 = (1.0 - cw) / a0;
            f.b2 = f.b0;
        } else {
            f.b0 = (1.0 + cw) / 2.0 / a0;
            f.b1 = -(1.0 + cw) / a0;
            f.b2 = f.b0;
        }
        f.a1 = -2.0 * cw / a0;
        f.a2 = (1.0 - alpha) / a0;
        return f;
    }
};

void applyBiquad(PcmBuffer& buffer, const Biquad& f) {
    const uint32_t ch = std::max(buffer.channels, 1u);
    for (uint32_t c = 0; c < ch; ++c) {
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (size_t i = c; i < buffer.samples.size(); i += ch) {
            const double x = buffer.samples[i];
            const double y = f.b0 * x + f.b1 * x1 + f.b2 * x2 - f.a1 * y1 - f.a2 * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
            buffer.samples[i] = static_cast<float>(y);
        }
    }
}

} // namespace

const char* audioCategoryName(AudioCategory category) {
    switch (category) {
    case AudioCategory::Birds: return "birds";
    case AudioCategory::Atmosphere: return "atmosphere";
    case AudioCategory::WindAmbience: return "wind ambience";
    case AudioCategory::MicWind: return "microphone wind";
    case AudioCategory::Night: return "night (reserved)";
    case AudioCategory::Footsteps: return "footsteps";
    case AudioCategory::Doors: return "doors";
    case AudioCategory::Leaves: return "leaves";
    case AudioCategory::Machinery: return "machinery";
    case AudioCategory::Objects: return "objects";
    case AudioCategory::PlayerMovement: return "player movement";
    case AudioCategory::Clothing: return "clothing";
    default: return "unclassified";
    }
}

const char* surfaceName(Surface surface) {
    switch (surface) {
    case Surface::Concrete: return "concrete";
    case Surface::Wood: return "wood";
    case Surface::Gravel: return "gravel";
    case Surface::Grass: return "grass";
    case Surface::Dirt: return "dirt";
    case Surface::Tile: return "tile";
    default: return "?";
    }
}

bool parseSurface(const std::string& name, Surface& out) {
    const std::string n = lower(name);
    for (int i = 0; i < static_cast<int>(Surface::Count); ++i)
        if (n == surfaceName(static_cast<Surface>(i))) {
            out = static_cast<Surface>(i);
            return true;
        }
    return false;
}

uint32_t AudioDiscovery::count(AudioCategory category) const {
    uint32_t n = 0;
    for (const AudioFile& f : files) n += f.category == category ? 1 : 0;
    return n;
}

AudioDiscovery discoverAudio(const std::filesystem::path& root) {
    AudioDiscovery result;
    result.root = root;
    std::error_code ec;
    result.rootExists = std::filesystem::is_directory(root, ec);
    if (!result.rootExists) {
        LOG_WARN("audio", "Audio folder '{}' does not exist: the engine runs without sound assets", root.string());
        return result;
    }
    for (auto it = std::filesystem::recursive_directory_iterator(root, ec); !ec && it != std::filesystem::recursive_directory_iterator();
         it.increment(ec)) {
        if (!it->is_regular_file()) continue;
        const std::filesystem::path path = it->path();
        const std::string ext = lower(path.extension().string());
        std::filesystem::path relativePath = std::filesystem::relative(path, root, ec);
        const std::string relative = relativePath.generic_string();
        if (ext != ".wav" && ext != ".mp3" && ext != ".ogg" && ext != ".flac") {
            result.skipped.push_back(relative + " (unsupported format)");
            continue;
        }
        std::vector<std::string> parts;
        for (const auto& part : relativePath.parent_path()) parts.push_back(lower(part.string()));
        const auto has = [&](const char* name) { return std::find(parts.begin(), parts.end(), name) != parts.end(); };
        const std::string file = lower(path.filename().string());
        AudioFile entry;
        entry.path = path;
        entry.relative = relative;
        if (has("footsteps")) {
            entry.category = AudioCategory::Footsteps;
            const auto at = std::find(parts.begin(), parts.end(), "footsteps");
            if (at + 1 == parts.end() || !parseSurface(*(at + 1), entry.surface)) {
                result.skipped.push_back(relative + " (footsteps outside a known surface folder)");
                continue;
            }
        } else if (has("night")) {
            result.skipped.push_back(relative + " (night ambience is reserved for later)");
            continue;
        } else if (has("birds")) {
            entry.category = AudioCategory::Birds;
        } else if (has("wind")) {
            entry.category = file.find("mic") != std::string::npos ? AudioCategory::MicWind : AudioCategory::WindAmbience;
        } else if (has("nature") || has("city") || has("traffic")) {
            entry.category = AudioCategory::Atmosphere;
        } else if (has("doors") || has("door")) {
            entry.category = AudioCategory::Doors;
        } else if (has("leaves")) {
            entry.category = AudioCategory::Leaves;
        } else if (has("machinery")) {
            entry.category = AudioCategory::Machinery;
        } else if (has("objects")) {
            entry.category = AudioCategory::Objects;
        } else if (has("clothing")) {
            entry.category = AudioCategory::Clothing;
        } else if (has("movement")) {
            entry.category = AudioCategory::PlayerMovement;
        } else {
            result.skipped.push_back(relative + " (folder not recognised)");
            continue;
        }
        result.files.push_back(entry);
    }
    std::sort(result.files.begin(), result.files.end(), [](const AudioFile& a, const AudioFile& b) { return a.relative < b.relative; });
    std::string summary;
    for (int c = 0; c < static_cast<int>(AudioCategory::Count); ++c)
        if (const uint32_t n = result.count(static_cast<AudioCategory>(c)))
            summary += std::format("{}{} {}", summary.empty() ? "" : ", ", n, audioCategoryName(static_cast<AudioCategory>(c)));
    LOG_INFO("audio", "Audio assets in '{}': {} files ({}){}", root.string(), result.files.size(),
             summary.empty() ? std::string("none") : summary,
             result.skipped.empty() ? std::string() : std::format(", {} skipped", result.skipped.size()));
    for (const std::string& s : result.skipped) LOG_INFO("audio", "  skipped: {}", s);
    return result;
}

PcmBuffer decodeAudioFile(const std::filesystem::path& path, uint32_t sampleRate, bool mono, double maxSeconds, std::string* error,
                          double* fileSeconds) {
    PcmBuffer buffer;
    buffer.name = path.filename().string();
    buffer.sampleRate = sampleRate;
    ma_decoder_config config = ma_decoder_config_init(ma_format_f32, mono ? 1 : 0, sampleRate);
    ma_decoder decoder;
#if defined(_WIN32)
    // Windows paths longer than MAX_PATH (260) only open with the extended-length prefix; one of
    // the bird recordings has a 230-character file name.
    std::error_code ec;
    std::wstring wide = std::filesystem::absolute(path, ec).make_preferred().wstring();
    if (ec) wide = path.wstring();
    const std::wstring prefix = L"\\\\?\\";
    if (wide.size() >= 240 && wide.rfind(prefix, 0) != 0) wide = prefix + wide;
    const ma_result opened = ma_decoder_init_file_w(wide.c_str(), &config, &decoder);
#else
    const ma_result opened = ma_decoder_init_file(path.string().c_str(), &config, &decoder);
#endif
    if (opened != MA_SUCCESS) {
        LOG_WARN("audio", "Cannot decode '{}' ({}): skipped", path.string(), ma_result_description(opened));
        if (error) {
            std::error_code sizeError;
            const uintmax_t size = std::filesystem::file_size(extendedPath(path), sizeError);
            if (!sizeError && size == 0)
                *error = "the file is empty";
            else if (opened == MA_DOES_NOT_EXIST)
                *error = "the file does not exist or cannot be opened";
            else
                *error = std::format("not a readable WAV, MP3, FLAC or OGG Vorbis file (decoder: {})", ma_result_description(opened));
        }
        return buffer;
    }
    if (fileSeconds) {
        ma_uint64 length = 0;
        *fileSeconds = ma_decoder_get_length_in_pcm_frames(&decoder, &length) == MA_SUCCESS ? static_cast<double>(length) / sampleRate : 0.0;
    }
    buffer.channels = decoder.outputChannels;
    const uint64_t maxFrames = maxSeconds > 0.0 ? static_cast<uint64_t>(maxSeconds * sampleRate) : ~0ull;
    std::vector<float> chunk(static_cast<size_t>(4096) * buffer.channels);
    uint64_t total = 0;
    while (total < maxFrames) {
        const uint64_t want = std::min<uint64_t>(4096, maxFrames - total);
        ma_uint64 read = 0;
        const ma_result r = ma_decoder_read_pcm_frames(&decoder, chunk.data(), want, &read);
        if (read == 0) break;
        buffer.samples.insert(buffer.samples.end(), chunk.begin(), chunk.begin() + static_cast<std::ptrdiff_t>(read * buffer.channels));
        total += read;
        if (r != MA_SUCCESS) break;
    }
    ma_decoder_uninit(&decoder);
    if (buffer.samples.empty()) LOG_WARN("audio", "'{}' decoded to no audio: skipped", path.string());
    return buffer;
}

void lowPass(PcmBuffer& buffer, double cutoffHz, int passes) {
    const Biquad f = Biquad::make(true, cutoffHz, buffer.sampleRate);
    for (int i = 0; i < passes; ++i) applyBiquad(buffer, f);
}

void highPass(PcmBuffer& buffer, double cutoffHz, int passes) {
    const Biquad f = Biquad::make(false, cutoffHz, buffer.sampleRate);
    for (int i = 0; i < passes; ++i) applyBiquad(buffer, f);
}

float rmsLevel(const PcmBuffer& buffer) {
    if (buffer.samples.empty()) return 0.0f;
    double sum = 0.0;
    for (float s : buffer.samples) sum += static_cast<double>(s) * s;
    return static_cast<float>(std::sqrt(sum / static_cast<double>(buffer.samples.size())));
}

void normalizeRms(PcmBuffer& buffer, float targetRms, float maxPeak) {
    const float rms = rmsLevel(buffer);
    if (rms <= 1e-7f) return;
    float peak = 0.0f;
    for (float s : buffer.samples) peak = std::max(peak, std::abs(s));
    const float gain = std::min(targetRms / rms, peak > 0.0f ? maxPeak / peak : 1.0f);
    for (float& s : buffer.samples) s *= gain;
}

void makeLoopable(PcmBuffer& buffer, double seconds) {
    const uint64_t frames = buffer.frames();
    const uint64_t fade = std::min<uint64_t>(static_cast<uint64_t>(seconds * buffer.sampleRate), frames / 3);
    if (fade < 16) return;
    const uint32_t ch = buffer.channels;
    // Equal-power crossfade of the tail into the head, then drop the tail.
    for (uint64_t i = 0; i < fade; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(fade);
        const float gIn = static_cast<float>(std::sin(t * std::numbers::pi * 0.5));
        const float gOut = static_cast<float>(std::cos(t * std::numbers::pi * 0.5));
        for (uint32_t c = 0; c < ch; ++c) {
            float& head = buffer.samples[i * ch + c];
            const float tail = buffer.samples[(frames - fade + i) * ch + c];
            head = head * gIn + tail * gOut;
        }
    }
    buffer.samples.resize((frames - fade) * ch);
}

std::vector<float> activityEnvelope(const PcmBuffer& buffer, double window) {
    std::vector<float> out;
    const uint64_t frames = buffer.frames();
    const uint64_t step = std::max<uint64_t>(1, static_cast<uint64_t>(window * buffer.sampleRate));
    for (uint64_t start = 0; start < frames; start += step) {
        const uint64_t end = std::min(frames, start + step);
        double sum = 0.0;
        for (uint64_t i = start * buffer.channels; i < end * buffer.channels; ++i)
            sum += static_cast<double>(buffer.samples[i]) * buffer.samples[i];
        out.push_back(static_cast<float>(std::sqrt(sum / static_cast<double>(std::max<uint64_t>((end - start) * buffer.channels, 1)))));
    }
    return out;
}

std::filesystem::path extendedPath(const std::filesystem::path& path) {
#if defined(_WIN32)
    std::error_code ec;
    std::wstring wide = std::filesystem::absolute(path, ec).make_preferred().wstring();
    if (ec) return path;
    const std::wstring prefix = L"\\\\?\\";
    if (wide.size() >= 240 && wide.rfind(prefix, 0) != 0) wide = prefix + wide;
    return std::filesystem::path(wide);
#else
    return path;
#endif
}

void compressDynamics(PcmBuffer& buffer, double window, float amount) {
    const size_t channels = buffer.channels;
    const size_t frames = static_cast<size_t>(buffer.frames());
    const size_t hop = std::max<size_t>(1, static_cast<size_t>(window * buffer.sampleRate / 2.0));
    if (frames < hop * 4) return;
    // RMS per half window, then a centred moving average over the window.
    std::vector<float> env;
    for (size_t start = 0; start < frames; start += hop) {
        double sum = 0.0;
        const size_t end = std::min(frames, start + hop);
        for (size_t f = start; f < end; ++f)
            for (size_t c = 0; c < channels; ++c) sum += static_cast<double>(buffer.samples[f * channels + c]) * buffer.samples[f * channels + c];
        env.push_back(static_cast<float>(std::sqrt(sum / static_cast<double>((end - start) * channels))));
    }
    std::vector<float> smooth(env.size());
    double mean = 0.0;
    for (size_t i = 0; i < env.size(); ++i) {
        const size_t a = i > 0 ? i - 1 : 0, b = std::min(env.size() - 1, i + 1);
        smooth[i] = (env[a] + env[i] + env[b]) / 3.0f;
        mean += smooth[i];
    }
    mean /= static_cast<double>(env.size());
    if (mean <= 1e-9) return;
    // Gain per frame, interpolated between envelope points.
    for (size_t f = 0; f < frames; ++f) {
        const float pos = static_cast<float>(f) / static_cast<float>(hop) - 0.5f;
        const size_t i0 = static_cast<size_t>(std::clamp(pos, 0.0f, static_cast<float>(env.size() - 1)));
        const size_t i1 = std::min(env.size() - 1, i0 + 1);
        const float t = std::clamp(pos - static_cast<float>(i0), 0.0f, 1.0f);
        const float e = std::max(smooth[i0] + (smooth[i1] - smooth[i0]) * t, 1e-9f);
        const float gain = std::clamp(std::pow(e / static_cast<float>(mean), -amount), 0.25f, 4.0f);
        for (size_t c = 0; c < channels; ++c) buffer.samples[f * channels + c] *= gain;
    }
}

PcmBuffer interleaveStereo(const PcmBuffer& left, const PcmBuffer& right) {
    PcmBuffer out;
    out.channels = 2;
    out.sampleRate = left.sampleRate;
    out.name = left.name + " + " + right.name;
    const uint64_t frames = std::min(left.frames(), right.frames());
    out.samples.resize(static_cast<size_t>(frames) * 2);
    for (uint64_t f = 0; f < frames; ++f) {
        out.samples[f * 2] = left.samples[f * left.channels];
        out.samples[f * 2 + 1] = right.samples[f * right.channels];
    }
    return out;
}

// Footfalls cut out of continuous walking recordings.
//   onsets    rising edges of the short-term energy (10 ms windows every 5 ms, high-passed so
//             handling rumble does not count), well above the recording's noise floor
//   slice     10 ms before the onset up to the next onset, at most 0.45 s, the tail cut where
//             the energy has decayed into the noise floor
//   checks    one footfall per slice: a second transient of more than 45 % of the first after
//             the first has decayed (a double step, a scuff, a heel-toe pair far apart) rejects
//             the slice unless it can be cut before it; slices that barely rise above the floor
//             are rejected
//   cleanup   80 Hz high-pass (rumble, handling) and 9 kHz low-pass (hiss), short fades, the
//             footfall's loudest 50 ms normalised to a common level
std::vector<PcmBuffer> segmentFootsteps(const PcmBuffer& mono, FootstepSegmentStats* stats) {
    FootstepSegmentStats local;
    FootstepSegmentStats& st = stats ? *stats : local;
    st = {};
    std::vector<PcmBuffer> steps;
    if (mono.channels != 1 || mono.frames() < mono.sampleRate / 4) return steps;
    const uint32_t rate = mono.sampleRate;
    PcmBuffer filtered = mono;
    highPass(filtered, 120.0);
    const uint32_t hop = rate / 200, win = rate / 100;
    std::vector<float> energy;
    for (uint64_t start = 0; start + win <= filtered.frames(); start += hop) {
        double sum = 0.0;
        for (uint64_t i = start; i < start + win; ++i) sum += static_cast<double>(filtered.samples[i]) * filtered.samples[i];
        energy.push_back(static_cast<float>(std::sqrt(sum / win)));
    }
    if (energy.size() < 20) return steps;
    std::vector<float> sorted = energy;
    std::sort(sorted.begin(), sorted.end());
    const float floor = std::max(sorted[sorted.size() / 5], 1e-6f);
    const float loud = sorted[std::min(sorted.size() - 1, sorted.size() * 99 / 100)];
    if (loud <= floor * 2.0f) return steps;
    const float threshold = floor + 0.22f * (loud - floor);
    const size_t minGap = static_cast<size_t>(0.2 * 200); // 0.2 s in hops

    std::vector<size_t> onsets;
    for (size_t k = 1; k < energy.size(); ++k) {
        if (energy[k] < threshold || energy[k - 1] >= threshold) continue;
        float recent = energy[k];
        for (size_t j = (k > 12 ? k - 12 : 0); j < k; ++j) recent = std::min(recent, energy[j]);
        if (energy[k] < recent * 2.0f) continue;
        if (!onsets.empty() && k - onsets.back() < minGap) continue;
        onsets.push_back(k);
    }
    st.onsets = static_cast<uint32_t>(onsets.size());
    double totalSeconds = 0.0;
    for (size_t i = 0; i < onsets.size(); ++i) {
        const size_t onset = onsets[i];
        size_t endHop = std::min(energy.size(), onset + static_cast<size_t>(0.45 * 200));
        if (i + 1 < onsets.size()) endHop = std::min(endHop, onsets[i + 1] > 4 ? onsets[i + 1] - 4 : onsets[i + 1]);
        // The footfall's peak within the first 60 ms.
        size_t peakHop = onset;
        for (size_t k = onset; k < std::min(endHop, onset + 12); ++k)
            if (energy[k] > energy[peakHop]) peakHop = k;
        const float peakEnergy = energy[peakHop];
        if (peakEnergy < floor * 4.0f) {
            ++st.rejectedWeak;
            continue;
        }
        // After the footfall has decayed below 30 % of its peak, a new rise above 45 % is a
        // second event: cut before it (if enough is left) or reject.
        bool decayed = false;
        size_t secondEvent = 0;
        for (size_t k = peakHop + 1; k < endHop; ++k) {
            if (!decayed && energy[k] < peakEnergy * 0.3f) decayed = true;
            if (decayed && energy[k] > peakEnergy * 0.45f) {
                secondEvent = k;
                break;
            }
        }
        if (secondEvent) {
            if (secondEvent - onset < 24) { // less than 120 ms of clean footfall
                ++st.rejectedDouble;
                continue;
            }
            endHop = secondEvent - 3;
        }
        // Tail: stop once the energy stays near the noise floor (or 4 % of the peak) for 40 ms.
        const float tailLevel = std::max(floor * 1.8f, peakEnergy * 0.04f);
        size_t quiet = 0;
        for (size_t k = peakHop + 4; k < endHop; ++k) {
            quiet = energy[k] < tailLevel ? quiet + 1 : 0;
            if (quiet >= 8) {
                endHop = k - 4;
                break;
            }
        }
        const uint64_t onsetFrame = static_cast<uint64_t>(onset) * hop;
        const uint64_t start = onsetFrame > rate / 100 ? onsetFrame - rate / 100 : 0;
        const uint64_t end = std::min<uint64_t>(mono.frames(), static_cast<uint64_t>(endHop) * hop + win);
        if (end <= start + rate * 8 / 100) {
            ++st.rejectedShort;
            continue;
        }
        PcmBuffer step;
        step.channels = 1;
        step.sampleRate = rate;
        step.name = std::format("{} #{}", mono.name, steps.size() + 1);
        step.samples.assign(mono.samples.begin() + static_cast<std::ptrdiff_t>(start), mono.samples.begin() + static_cast<std::ptrdiff_t>(end));
        highPass(step, 80.0);
        lowPass(step, 9000.0);
        const size_t fadeIn = std::min<size_t>(rate / 500, step.samples.size() / 4);
        const size_t fadeOut = std::min<size_t>(rate * 4 / 100, step.samples.size() / 3);
        for (size_t s = 0; s < fadeIn; ++s) step.samples[s] *= static_cast<float>(s) / static_cast<float>(fadeIn);
        for (size_t s = 0; s < fadeOut; ++s) step.samples[step.samples.size() - 1 - s] *= static_cast<float>(s) / static_cast<float>(fadeOut);
        float peakRms = 0.0f;
        const size_t w = rate / 20;
        for (size_t s = 0; s + w <= step.samples.size(); s += w / 2) {
            double sum = 0.0;
            for (size_t j = s; j < s + w; ++j) sum += static_cast<double>(step.samples[j]) * step.samples[j];
            peakRms = std::max(peakRms, static_cast<float>(std::sqrt(sum / w)));
        }
        float peak = 0.0f;
        for (float s : step.samples) peak = std::max(peak, std::abs(s));
        const float gain = std::min(0.18f / std::max(peakRms, 1e-6f), 0.9f / std::max(peak, 1e-6f));
        for (float& s : step.samples) s *= gain;
        totalSeconds += step.seconds();
        steps.push_back(std::move(step));
    }
    st.kept = static_cast<uint32_t>(steps.size());
    st.meanSeconds = steps.empty() ? 0.0f : static_cast<float>(totalSeconds / static_cast<double>(steps.size()));
    return steps;
}

} // namespace audio
