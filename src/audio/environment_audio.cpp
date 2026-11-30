#include "audio/environment_audio.h"

#include "core/log.h"
#include "debug/debug_draw.h"
#include "explore/collision_world.h"
#include "scene/scene.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <format>
#include <fstream>
#include <sstream>

namespace audio {

namespace {

constexpr double kBirdDecodeSeconds = 90.0;      // per bird recording
constexpr double kAmbienceDecodeSeconds = 90.0;
constexpr double kWindDecodeSeconds = 60.0;

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool containsAny(const std::string& text, std::initializer_list<const char*> words) {
    for (const char* w : words)
        if (text.find(w) != std::string::npos) return true;
    return false;
}

// Footstep surface from a material name. Unknown names fall back to the configured surface.
bool classifySurface(const std::string& materialName, Surface& out) {
    const std::string n = lower(materialName);
    if (containsAny(n, {"wood", "plank", "parquet", "timber", "deck", "board"})) out = Surface::Wood;
    else if (containsAny(n, {"tile", "marble", "ceramic", "mosaic"})) out = Surface::Tile;
    else if (containsAny(n, {"gravel", "pebble"})) out = Surface::Gravel;
    else if (containsAny(n, {"grass", "lawn", "turf"})) out = Surface::Grass;
    else if (containsAny(n, {"dirt", "mud", "soil", "sand", "earth"})) out = Surface::Dirt;
    else if (containsAny(n, {"concrete", "stone", "pav", "asphalt", "road", "street", "cobble", "brick", "sidewalk",
                             "floor", "ground", "curb", "kerb", "step", "stair"}))
        out = Surface::Concrete;
    else
        return false;
    return true;
}

bool isTreeMaterial(const std::string& name) {
    return containsAny(lower(name), {"tree", "leaf", "leaves", "foliage", "plant", "bush", "ivy", "branch", "hedge", "shrub"});
}

float smooth01(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Copy of 'pcm' rotated by 'fraction' of its length (a decorrelated twin for the other channel).
PcmBuffer rotated(const PcmBuffer& pcm, double fraction) {
    PcmBuffer out = pcm;
    const size_t frames = static_cast<size_t>(pcm.frames());
    if (frames == 0) return out;
    const size_t shift = static_cast<size_t>(static_cast<double>(frames) * fraction) % frames;
    std::rotate(out.samples.begin(), out.samples.begin() + static_cast<std::ptrdiff_t>(shift * pcm.channels), out.samples.end());
    return out;
}

std::string seconds(double s) { return std::format("{:.1f} s", s); }

const AudioFile* largestFile(const std::vector<const AudioFile*>& files) {
    const AudioFile* best = nullptr;
    uintmax_t largest = 0;
    for (const AudioFile* f : files) {
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(extendedPath(f->path), ec);
        if (!ec && (best == nullptr || size > largest)) {
            largest = size;
            best = f;
        }
    }
    return best;
}

} // namespace

const char* emitterKindName(AudioEmitter::Kind kind) {
    switch (kind) {
    case AudioEmitter::Kind::BirdRoof: return "bird_roof";
    case AudioEmitter::Kind::BirdTree: return "bird_tree";
    default: return "bird";
    }
}

EnvironmentAudio::~EnvironmentAudio() { shutdown(); }

float EnvironmentAudio::random(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(m_rng); }

void EnvironmentAudio::init(AudioEngine* engine, const std::filesystem::path& audioRoot) {
    m_engine = engine;
    m_discovery = discoverAudio(audioRoot);
    m_stats.deviceAvailable = engine && engine->available();
    m_lastStep.fill(-1);
    m_secondLastStep.fill(-1);
    if (!m_stats.deviceAvailable) return; // nothing would ever play: do not decode either
    m_loader = std::thread([this] { loadAssets(); });
}

void EnvironmentAudio::shutdown() {
    if (m_loader.joinable()) m_loader.join();
    waitForAcousticJob();
    // Every voice of the engine reads from buffers owned here, including voices no handle refers
    // to any more (fading out, finished but not reclaimed yet): stop them all before the buffers go.
    if (m_engine) m_engine->stopAll();
    m_footstepVoices.clear();
    m_engine = nullptr;
}

void EnvironmentAudio::report(const AudioFile& file, const char* role, bool loaded, const std::string& detail) {
    // Loader thread only; the main thread reads m_stats.files once m_loaded is set.
    AudioFileReport r;
    r.file = file.relative;
    r.role = role;
    r.loaded = loaded;
    r.detail = detail;
    if (loaded)
        LOG_INFO("audio", "  loaded  {:<22} {} - {}", role, file.relative, detail);
    else
        LOG_WARN("audio", "  FAILED  {:<22} {} - {}", role, file.relative, detail);
    std::lock_guard lock(m_reportMutex);
    m_stats.files.push_back(std::move(r));
}

// Worker thread: decode and prepare everything once (nothing is decoded while sounds play).
void EnvironmentAudio::loadAssets() {
    const auto start = std::chrono::steady_clock::now();
    const uint32_t rate = m_engine->sampleRate();
    uint32_t files = 0, failed = 0;
    double decodedSeconds = 0.0;
    uint64_t bytes = 0;
    const auto decode = [&](const AudioFile& file, const char* role, bool mono, double maxSeconds, PcmBuffer& out) {
        std::string error;
        out = decodeAudioFile(file.path, rate, mono, maxSeconds, &error);
        if (out.empty()) {
            ++failed;
            report(file, role, false, error.empty() ? "decoded to no audio" : error);
            return false;
        }
        ++files;
        decodedSeconds += out.seconds();
        bytes += out.samples.size() * sizeof(float);
        return true;
    };
    const auto unused = [&](const AudioFile& file, const char* role, const char* why) {
        AudioFileReport r;
        r.file = file.relative;
        r.role = role;
        r.detail = why;
        LOG_INFO("audio", "  unused  {:<22} {} - {}", role, file.relative, why);
        std::lock_guard lock(m_reportMutex);
        m_stats.files.push_back(std::move(r));
    };
    LOG_INFO("audio", "Loading audio assets from '{}' ({} files discovered):", m_discovery.root.string(), m_discovery.files.size());

    // --- footsteps: slices per recording; per surface the recording with the most clean slices -----
    struct Candidate {
        std::string file;
        std::vector<PcmBuffer> steps;
    };
    std::array<std::vector<Candidate>, static_cast<size_t>(Surface::Count)> candidates;
    std::vector<const AudioFile*> birdFiles, micFiles, windFiles, atmosphereFiles;
    for (const AudioFile& file : m_discovery.files) {
        switch (file.category) {
        case AudioCategory::Footsteps: {
            PcmBuffer pcm;
            if (!decode(file, "footsteps", true, 0.0, pcm)) break;
            FootstepSegmentStats st;
            std::vector<PcmBuffer> steps = segmentFootsteps(pcm, &st);
            const std::string detail =
                std::format("{}, {}: {} footfalls kept of {} found ({} double, {} weak, {} short rejected), mean {:.2f} s",
                            surfaceName(file.surface), seconds(pcm.seconds()), st.kept, st.onsets, st.rejectedDouble,
                            st.rejectedWeak, st.rejectedShort, st.meanSeconds);
            if (steps.empty()) {
                ++failed;
                report(file, "footsteps", false, detail + " - no usable footfalls");
            } else {
                report(file, "footsteps", true, detail);
                candidates[static_cast<size_t>(file.surface)].push_back({file.relative, std::move(steps)});
            }
            break;
        }
        case AudioCategory::Birds: birdFiles.push_back(&file); break;
        case AudioCategory::MicWind: micFiles.push_back(&file); break;
        case AudioCategory::WindAmbience: windFiles.push_back(&file); break;
        case AudioCategory::Atmosphere: atmosphereFiles.push_back(&file); break;
        default: unused(file, audioCategoryName(file.category), "discovered, no system uses this category yet"); break;
        }
    }
    for (size_t s = 0; s < candidates.size(); ++s) {
        auto& list = candidates[s];
        if (list.empty()) continue;
        // One recording per surface: mixing recordings mixes shoes and rooms from step to step.
        std::sort(list.begin(), list.end(), [](const Candidate& a, const Candidate& b) { return a.steps.size() > b.steps.size(); });
        std::vector<PcmBuffer> chosen;
        std::string source;
        if (list.front().steps.size() >= 6) {
            chosen = std::move(list.front().steps);
            source = list.front().file;
        } else {
            for (Candidate& c : list) {
                source += (source.empty() ? "" : " + ") + c.file;
                for (PcmBuffer& b : c.steps) chosen.push_back(std::move(b));
            }
        }
        for (const PcmBuffer& step : chosen) {
            // Heavier variant for landings: low-passed (more thud, less scuff).
            PcmBuffer heavy = step;
            lowPass(heavy, 1500.0, 2);
            normalizeRms(heavy, rmsLevel(step) * 1.1f, 0.95f);
            m_heavySteps[s].push_back(std::move(heavy));
        }
        m_steps[s] = std::move(chosen);
        m_stats.footstepSource[s] = source;
        LOG_INFO("audio", "Footsteps on {}: {} samples, all from {}", surfaceName(static_cast<Surface>(s)), m_steps[s].size(), source);
    }

    // --- birds: calls (high-passed: the recordings also carry traffic and wind below ~1.2 kHz) -----
    // The recording that becomes the ambience bed is not also cut into calls (when there are
    // others): the same birds would be heard twice.
    const AudioFile* bedSource = atmosphereFiles.empty() ? largestFile(birdFiles) : atmosphereFiles.front();
    for (const AudioFile* file : birdFiles) {
        if (file == bedSource && birdFiles.size() > 1) continue;
        BirdSource bird;
        if (!decode(*file, "bird calls", true, kBirdDecodeSeconds, bird.pcm)) continue;
        highPass(bird.pcm, 1200.0, 2);
        normalizeRms(bird.pcm, 0.10f, 0.9f);
        bird.activity = activityEnvelope(bird.pcm, 0.1);
        std::vector<float> sorted = bird.activity;
        std::sort(sorted.begin(), sorted.end());
        bird.threshold = sorted.empty() ? 0.0f : sorted[sorted.size() * 7 / 10];
        report(*file, "bird calls", true, std::format("{} decoded, high-passed at 1.2 kHz", seconds(bird.pcm.seconds())));
        m_birds.push_back(std::move(bird));
    }

    // --- ambience bed: atmosphere recordings, else the longest bird recording (a whole park) -------
    {
        const AudioFile* source = bedSource;
        m_stats.atmosphereFromBirds = atmosphereFiles.empty() && source != nullptr;
        PcmBuffer bed;
        if (source && decode(*source, "ambience bed", false, kAmbienceDecodeSeconds, bed)) {
            if (bed.channels == 1) bed = interleaveStereo(bed, rotated(bed, 0.37));
            highPass(bed, 40.0);
            lowPass(bed, 10000.0);
            m_ambienceMuffled.pcm = bed;
            normalizeRms(bed, 0.05f, 0.7f);
            makeLoopable(bed, 3.0);
            // Indoors: the same outdoor sound through walls and windows.
            lowPass(m_ambienceMuffled.pcm, 450.0, 2);
            normalizeRms(m_ambienceMuffled.pcm, 0.03f, 0.7f);
            makeLoopable(m_ambienceMuffled.pcm, 3.0);
            m_ambienceOpen.pcm = std::move(bed);
            report(*source, "ambience bed", true,
                   std::format("{} stereo loop, open-air and muffled layers{}", seconds(m_ambienceOpen.pcm.seconds()),
                               m_stats.atmosphereFromBirds ? " (a bird recording stands in: no atmosphere recordings)" : ""));
        }
    }

    // --- environmental wind: wind recordings, else derived from the microphone wind recordings ------
    {
        const bool fromMic = windFiles.empty();
        const AudioFile* source = fromMic ? largestFile(micFiles) : windFiles.front();
        PcmBuffer air;
        if (source && decode(*source, "environmental wind", true, kWindDecodeSeconds, air)) {
            if (fromMic) {
                // Keep the airy whoosh, drop the microphone's rumble and the crackle above.
                highPass(air, 250.0, 2);
                lowPass(air, 2500.0, 2);
                // The microphone recording jumps 10+ dB within a fraction of a second (that is the
                // buffeting); environmental wind is steadier - the gust model adds the slow swells.
                compressDynamics(air, 0.4, 0.8f);
            } else {
                highPass(air, 60.0);
            }
            PcmBuffer stereo = interleaveStereo(air, rotated(air, 0.45)); // decorrelated: wide, not inside the head
            m_windMuffled.pcm = stereo;
            normalizeRms(stereo, 0.05f, 0.7f);
            makeLoopable(stereo, 2.5);
            lowPass(m_windMuffled.pcm, 400.0, 2);
            compressDynamics(m_windMuffled.pcm, 0.4, 0.8f); // the low band keeps the recording's bursts
            normalizeRms(m_windMuffled.pcm, 0.035f, 0.7f);
            makeLoopable(m_windMuffled.pcm, 2.5);
            m_windOpen.pcm = std::move(stereo);
            m_stats.windFromMicrophone = fromMic;
            report(*source, "environmental wind", true,
                   std::format("{} stereo loop{}", seconds(m_windOpen.pcm.seconds()),
                               fromMic ? ", derived from the microphone recording (250-2500 Hz band): no environmental wind recordings"
                                       : ""));
        }
    }

    // --- microphone buffeting: the longest microphone wind recording -------------------------------
    {
        const AudioFile* source = largestFile(micFiles);
        PcmBuffer pcm;
        if (source && decode(*source, "microphone buffeting", true, kWindDecodeSeconds, pcm)) {
            m_rumble.pcm = pcm;
            highPass(m_rumble.pcm, 28.0);          // no sub-sonic energy
            lowPass(m_rumble.pcm, 140.0, 2);        // the deep thump of wind on the capsule
            normalizeRms(m_rumble.pcm, 0.12f, 0.6f);
            makeLoopable(m_rumble.pcm, 1.0);
            m_flutter.pcm = pcm;
            highPass(m_flutter.pcm, 150.0);
            lowPass(m_flutter.pcm, 900.0, 2);       // the flapping, without hiss
            normalizeRms(m_flutter.pcm, 0.06f, 0.6f);
            makeLoopable(m_flutter.pcm, 1.0);
            report(*source, "microphone buffeting", true,
                   std::format("{}: rumble (<140 Hz) and flutter (150-900 Hz) layers", seconds(m_rumble.pcm.seconds())));
        }
        for (const AudioFile* f : micFiles)
            if (f != source) unused(*f, "microphone wind", "not needed: the longer microphone recording is used");
    }

    // --- what still needs recordings ------------------------------------------------------------------
    std::vector<std::string> missing;
    for (size_t s = 0; s < m_steps.size(); ++s)
        if (m_steps[s].empty()) {
            const Surface instead = availableSurface(static_cast<Surface>(s));
            missing.push_back(std::format("footsteps/{} (plays {} instead)", surfaceName(static_cast<Surface>(s)),
                                          instead == Surface::Count ? "nothing" : surfaceName(instead)));
        }
    if (m_birds.empty()) missing.push_back("ambience/birds: bird calls (no birds)");
    if (m_rumble.pcm.empty()) missing.push_back("ambience/wind with 'mic' in the name: microphone wind buffeting (none)");
    if (windFiles.empty())
        missing.push_back(m_stats.windFromMicrophone
                              ? "ambience/wind recordings without 'mic' in the name: environmental wind (derived from the microphone recording for now)"
                              : "ambience/wind: environmental wind (none)");
    if (atmosphereFiles.empty())
        missing.push_back(m_stats.atmosphereFromBirds && !m_ambienceOpen.pcm.empty()
                              ? "ambience/traffic, city or nature: outdoor atmosphere (a bird recording stands in)"
                              : "ambience/traffic, city, nature or birds: outdoor ambience (none)");
    if (m_discovery.count(AudioCategory::Leaves) == 0) missing.push_back("ambience/leaves: rustling foliage (no system uses it yet)");

    m_stats.filesDecoded = files;
    m_stats.filesFailed = failed;
    m_stats.secondsDecoded = decodedSeconds;
    m_stats.bytes = bytes;
    m_stats.loadSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    for (size_t s = 0; s < m_steps.size(); ++s) m_stats.footstepSamples[s] = static_cast<uint32_t>(m_steps[s].size());
    m_stats.birdSources = static_cast<uint32_t>(m_birds.size());
    m_stats.atmosphereBed = !m_ambienceOpen.pcm.empty();
    m_stats.windBed = !m_windOpen.pcm.empty();
    m_stats.buffetingAvailable = !m_rumble.pcm.empty();
    m_stats.missing = missing;
    const auto level = [](const PcmBuffer& b) {
        float peak = 0.0f;
        for (float s : b.samples) peak = std::max(peak, std::abs(s));
        const float rms = rmsLevel(b);
        return b.empty() ? std::string("none") : std::format("RMS {:.1f} dBFS, peak {:.2f}", 20.0f * std::log10(std::max(rms, 1e-7f)), peak);
    };
    LOG_INFO("audio", "Prepared layers: ambience open {} / muffled {}; wind open {} / muffled {}; rumble {}; flutter {}",
             level(m_ambienceOpen.pcm), level(m_ambienceMuffled.pcm), level(m_windOpen.pcm), level(m_windMuffled.pcm),
             level(m_rumble.pcm), level(m_flutter.pcm));
    LOG_INFO("audio", "Audio ready after {:.2f} s (worker thread): {} decodes, {} failed, {:.0f} s of audio, {:.0f} MiB; {} bird "
             "sources; ambience {}; environmental wind {}; microphone buffeting {}",
             m_stats.loadSeconds, files, failed, decodedSeconds, bytes / 1048576.0, m_stats.birdSources,
             m_stats.atmosphereBed ? (m_stats.atmosphereFromBirds ? "from a bird recording" : "yes") : "NONE",
             m_stats.windBed ? (m_stats.windFromMicrophone ? "derived from microphone wind" : "yes") : "NONE",
             m_stats.buffetingAvailable ? "yes" : "NONE");
    for (const std::string& m : missing) LOG_INFO("audio", "  still needs recordings: {}", m);
    m_loaded.store(true, std::memory_order_release);
}

// ---------------------------------------------------------------------------------------------
// Scene: surfaces and emitter placement
// ---------------------------------------------------------------------------------------------

void EnvironmentAudio::setScene(const scene::Scene& scene, const explore::CollisionWorld* world,
                                const std::filesystem::path& emitterFile, const std::filesystem::path& surfaceFile,
                                const std::filesystem::path& zonesFile) {
    waitForAcousticJob(); // it reads the previous scene's collision world
    ++m_emitterGeneration;
    m_zones.clear();
    if (std::ifstream in(zonesFile); !zonesFile.empty() && in) {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string kind;
            Zone z;
            glm::vec3 a, b;
            if (!(ls >> kind >> a.x >> a.y >> a.z >> b.x >> b.y >> b.z) || (kind != "indoor" && kind != "outdoor")) continue;
            z.indoor = kind == "indoor";
            z.box.expand(a);
            z.box.expand(b);
            m_zones.push_back(z);
        }
        LOG_INFO("audio", "Audio zones: {} from '{}'", m_zones.size(), zonesFile.string());
    }
    for (AudioEmitter& e : m_emitters)
        if (m_engine) m_engine->stop(e.voice, 200.0f);
    m_world = world;
    m_sceneBounds = scene.bounds;
    classifyAcoustics(scene);
    m_probe = Probe{};

    // --- surfaces ---------------------------------------------------------------------------------
    m_surfaceOverrides.clear();
    if (std::ifstream in(surfaceFile); in) {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t eq = line.find('=');
            if (eq == std::string::npos) continue;
            auto trim = [](std::string s) {
                s.erase(0, s.find_first_not_of(" \t"));
                s.erase(s.find_last_not_of(" \t\r") + 1);
                return s;
            };
            Surface surface;
            if (parseSurface(trim(line.substr(eq + 1)), surface)) m_surfaceOverrides[trim(line.substr(0, eq))] = surface;
        }
    }
    m_materialNames.clear();
    m_materialSurfaces.clear();
    std::map<std::string, uint32_t> counts;
    uint32_t unknown = 0;
    for (const scene::Material& material : scene.materials) {
        m_materialNames.push_back(material.name);
        Surface surface = Surface::Concrete;
        if (const auto it = m_surfaceOverrides.find(material.name); it != m_surfaceOverrides.end()) {
            surface = it->second;
        } else if (!classifySurface(material.name, surface)) {
            surface = Surface::Count; // = use the fallback at runtime
            ++unknown;
        }
        m_materialSurfaces.push_back(surface);
        if (surface != Surface::Count) ++counts[surfaceName(surface)];
    }
    std::string summary;
    for (const auto& [name, n] : counts) summary += std::format("{}{} {}", summary.empty() ? "" : ", ", n, name);
    LOG_INFO("audio", "Footstep surfaces from material names: {}; {} materials use the fallback surface; {} overrides from '{}'",
             summary.empty() ? std::string("none") : summary, unknown, m_surfaceOverrides.size(), surfaceFile.string());

    // --- emitter candidates -----------------------------------------------------------------------
    m_roofCandidates.clear();
    m_treeCandidates.clear();
    m_groundLevel = scene.bounds.valid() ? scene.bounds.min.y : 0.0f;
    if (world && world->valid()) {
        // Downward rays on a grid: upward-facing tops well above the walkable level are rooftops,
        // ledges and cornices.
        const std::vector<glm::vec3> hits = explore::sampleTopSurfaces(*world, 40, 0.3f);
        m_groundLevel = explore::estimateGroundLevel(hits);
        for (const glm::vec3& h : hits)
            if (h.y > m_groundLevel + 5.0f) m_roofCandidates.push_back(h + glm::vec3(0.0f, 1.2f, 0.0f));
    }
    for (const scene::Instance& inst : scene.instances) {
        const scene::Primitive& prim = scene.primitives[inst.primitive];
        if (prim.material < 0 || !isTreeMaterial(scene.materials[static_cast<size_t>(prim.material)].name)) continue;
        const core::AABB& wb = inst.worldBounds;
        const glm::vec3 extent = wb.extent();
        if (extent.y < 1.5f) continue; // pot plants, small shrubs
        m_treeCandidates.push_back(glm::vec3(wb.center().x, wb.max.y - extent.y * 0.25f, wb.center().z));
    }

    // --- emitters: from the configuration file, otherwise automatic --------------------------------
    m_emitters.clear();
    m_stats.emittersFromFile = false;
    if (std::ifstream in(emitterFile); in) {
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            std::string kind;
            AudioEmitter e;
            if (!(ls >> kind >> e.position.x >> e.position.y >> e.position.z)) continue;
            ls >> e.loudness;
            e.kind = kind == "bird_roof" ? AudioEmitter::Kind::BirdRoof : kind == "bird_tree" ? AudioEmitter::Kind::BirdTree
                                                                                              : AudioEmitter::Kind::Bird;
            m_emitters.push_back(e);
        }
        m_stats.emittersFromFile = !m_emitters.empty();
    }
    if (m_emitters.empty()) placeEmittersAutomatically();
    for (AudioEmitter& e : m_emitters) e.nextCall = m_time + random(0.3f, 4.0f);
    m_stats.emitters = static_cast<uint32_t>(m_emitters.size());
    LOG_INFO("audio", "Audio emitters: {} bird emitters ({}); walkable level {:.2f} m; candidates: {} rooftop, {} tree",
             m_emitters.size(),
             m_stats.emittersFromFile ? std::format("from '{}'", emitterFile.string()) : std::string("placed automatically"),
             m_groundLevel, m_roofCandidates.size(), m_treeCandidates.size());
}

void EnvironmentAudio::placeEmittersAutomatically() {
    ++m_emitterGeneration;
    for (AudioEmitter& e : m_emitters)
        if (m_engine) m_engine->stop(e.voice, 200.0f);
    m_emitters.clear();
    std::mt19937 rng(7u);
    // Farthest-point sampling: spread the emitters over the candidates, at least 8 m apart.
    const auto pick = [&](const std::vector<glm::vec3>& candidates, size_t count, AudioEmitter::Kind kind) {
        if (candidates.empty()) return;
        std::vector<glm::vec3> chosen;
        chosen.push_back(candidates[std::uniform_int_distribution<size_t>(0, candidates.size() - 1)(rng)]);
        while (chosen.size() < count) {
            float bestDistance = -1.0f;
            glm::vec3 best{};
            for (const glm::vec3& c : candidates) {
                float nearest = FLT_MAX;
                for (const glm::vec3& p : chosen) nearest = std::min(nearest, glm::distance(c, p));
                for (const AudioEmitter& e : m_emitters) nearest = std::min(nearest, glm::distance(c, e.position));
                if (nearest > bestDistance) {
                    bestDistance = nearest;
                    best = c;
                }
            }
            if (bestDistance < 8.0f) break;
            chosen.push_back(best);
        }
        for (const glm::vec3& p : chosen) {
            AudioEmitter e;
            e.kind = kind;
            e.position = p;
            e.loudness = std::uniform_real_distribution<float>(0.75f, 1.0f)(rng);
            m_emitters.push_back(e);
        }
    };
    pick(m_treeCandidates, 4, AudioEmitter::Kind::BirdTree);
    pick(m_roofCandidates, m_treeCandidates.empty() ? 7 : 4, AudioEmitter::Kind::BirdRoof);
    if (m_emitters.empty() && m_sceneBounds.valid()) {
        // No usable geometry hints: four emitters above the corners of the scene.
        const core::AABB& b = m_sceneBounds;
        for (int i = 0; i < 4; ++i) {
            AudioEmitter e;
            e.kind = AudioEmitter::Kind::Bird;
            e.position = glm::vec3((i & 1) ? b.max.x : b.min.x, b.max.y, (i & 2) ? b.max.z : b.min.z);
            m_emitters.push_back(e);
        }
    }
    for (AudioEmitter& e : m_emitters) e.nextCall = m_time + random(0.3f, 4.0f);
    m_stats.emitters = static_cast<uint32_t>(m_emitters.size());
    m_stats.emittersFromFile = false;
}

bool EnvironmentAudio::saveEmitters(const std::filesystem::path& file) const {
    std::error_code ec;
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream out(file);
    if (!out) return false;
    out << "# Were Engine audio emitters. One per line: <bird_roof|bird_tree|bird> <x> <y> <z> [loudness]\n";
    for (const AudioEmitter& e : m_emitters)
        out << std::format("{} {:.3f} {:.3f} {:.3f} {:.2f}\n", emitterKindName(e.kind), e.position.x, e.position.y, e.position.z,
                           e.loudness);
    return static_cast<bool>(out);
}

bool EnvironmentAudio::saveSurfaceOverrides(const std::filesystem::path& file) const {
    std::error_code ec;
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream out(file);
    if (!out) return false;
    out << "# Were Engine footstep surfaces: <material name> = <concrete|wood|gravel|grass|dirt|tile>\n";
    for (const auto& [name, surface] : m_surfaceOverrides) out << name << " = " << surfaceName(surface) << "\n";
    return static_cast<bool>(out);
}

Surface EnvironmentAudio::surfaceForMaterial(int material, Surface fallback) const {
    if (material < 0 || material >= static_cast<int>(m_materialSurfaces.size())) return fallback;
    const Surface s = m_materialSurfaces[static_cast<size_t>(material)];
    return s == Surface::Count ? fallback : s;
}

void EnvironmentAudio::setSurfaceOverride(int material, Surface surface) {
    if (material < 0 || material >= static_cast<int>(m_materialSurfaces.size())) return;
    m_materialSurfaces[static_cast<size_t>(material)] = surface;
    m_surfaceOverrides[m_materialNames[static_cast<size_t>(material)]] = surface;
}

const std::string& EnvironmentAudio::materialName(int material) const {
    static const std::string none = "(none)";
    return material >= 0 && material < static_cast<int>(m_materialNames.size()) ? m_materialNames[static_cast<size_t>(material)]
                                                                                 : none;
}

// Nearest surface that actually has samples: tile -> concrete, grass -> dirt, ...
Surface EnvironmentAudio::availableSurface(Surface wanted) const {
    const auto has = [&](Surface s) { return !m_steps[static_cast<size_t>(s)].empty(); };
    if (has(wanted)) return wanted;
    static const Surface chains[static_cast<size_t>(Surface::Count)][3] = {
        {Surface::Tile, Surface::Gravel, Surface::Wood},      // concrete
        {Surface::Concrete, Surface::Tile, Surface::Dirt},    // wood
        {Surface::Dirt, Surface::Concrete, Surface::Grass},   // gravel
        {Surface::Dirt, Surface::Gravel, Surface::Concrete},  // grass
        {Surface::Gravel, Surface::Grass, Surface::Concrete}, // dirt
        {Surface::Concrete, Surface::Wood, Surface::Gravel},  // tile
    };
    for (Surface s : chains[static_cast<size_t>(wanted)])
        if (has(s)) return s;
    for (int s = 0; s < static_cast<int>(Surface::Count); ++s)
        if (has(static_cast<Surface>(s))) return static_cast<Surface>(s);
    return Surface::Count;
}

// ---------------------------------------------------------------------------------------------
// Per frame
// ---------------------------------------------------------------------------------------------

// Acoustic probe of the listener's surroundings (CPU, on the collision world's BVH, a few times
// per second - never per frame):
//   connection  how open the surroundings are to the outdoors: 40 rays over the upper
//               hemisphere and the horizon. A ray that leaves the scene (nothing within 45 m)
//               counts 1; one that escapes after a single mirror reflection counts its surface's
//               reflectivity x 0.5. An open square scores ~1, a street under an archway or an
//               awning stays clearly connected (the street ahead and behind is open), a sealed
//               room scores 0. A roof overhead alone never makes a place "indoors".
//   openings    points on the escaping rays (or their reflection points): the ways sound from
//               outside can reach the listener; used as diffraction points for the emitters
//   exposure    rays upwind, low and over the rooftops: the wind itself (buffeting)
//   sky         share of near-vertical rays escaping (reported only)
// Glass and foliage count (acoustic rays), configured zones override the result.
EnvironmentAudio::Probe EnvironmentAudio::computeProbe(const glm::vec3& origin, const glm::vec3& windDirection, float rotation) const {
    Probe result;
    uint32_t& rays = result.rays;
    if (!m_world || !m_world->valid()) return result;
    const float k = m_worldScale;
    const float maxDistance = 45.0f * k;
    // --- connection: Fibonacci directions from 3 degrees below the horizon to the zenith ------------
    constexpr int kProbeRays = 40;
    float connection = 0.0f;
    int skyOpen = 0, skyTotal = 0;
    for (int i = 0; i < kProbeRays; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) / kProbeRays;
        const float y = glm::mix(-0.05f, 1.0f, t);           // uniform in solid angle over the band
        const float r = std::sqrt(std::max(1.0f - y * y, 0.0f));
        const float phi = static_cast<float>(i) * 2.3999632f + rotation; // golden angle, rotated per probe
        const glm::vec3 d(r * std::cos(phi), y, r * std::sin(phi));
        explore::RayHit hit;
        ++rays;
        const bool blocked = m_world->raycast(origin, d, maxDistance, hit, true);
        if (y > 0.95f) {
            ++skyTotal;
            skyOpen += blocked ? 0 : 1;
        }
        if (!blocked) {
            connection += 1.0f;
            result.openings.push_back(origin + d * std::min(6.0f * k, maxDistance));
            continue;
        }
        // One mirror reflection: sound from outside reaching the listener off a wall or ceiling.
        const MaterialAcoustics& m = acoustics(hit.material);
        const glm::vec3 reflected = glm::reflect(d, hit.normal);
        explore::RayHit second;
        ++rays;
        if (!m_world->raycast(hit.position + hit.normal * (0.02f * k), reflected, maxDistance, second, true)) {
            connection += 0.5f * (1.0f - m.absorption);
            result.openings.push_back(hit.position + hit.normal * (0.3f * k));
        }
    }
    // Raised openings: above each street-level opening, as far up as the air is free (up to
    // 14 m): sound from rooftops comes over the roofline and down into the street. Each keeps
    // the opening it hangs from (the path bends twice).
    for (size_t i = 0; i < result.openings.size() && i < 24; ++i) {
        explore::RayHit up;
        ++rays;
        const glm::vec3& base = result.openings[i];
        const float free = m_world->raycast(base, glm::vec3(0, 1, 0), 14.0f * k, up, true) ? up.distance - 0.3f * k : 14.0f * k;
        if (free > 2.0f * k) result.raised.push_back({base, base + glm::vec3(0.0f, free, 0.0f)});
    }
    // Normalised so that an open field (all rays escape) gives 1.
    result.connection = std::clamp(connection / kProbeRays, 0.0f, 1.0f);
    result.sky = skyTotal ? static_cast<float>(skyOpen) / static_cast<float>(skyTotal) : 0.0f;

    // --- wind exposure: rays upwind, low ones and over the rooftops ----------------------------------
    glm::vec3 upwind = -windDirection;
    upwind.y = 0.0f;
    if (glm::dot(upwind, upwind) < 1e-6f) upwind = glm::vec3(0, 0, 1);
    upwind = glm::normalize(upwind);
    const glm::vec3 side = glm::normalize(glm::cross(upwind, glm::vec3(0, 1, 0)));
    int exposed = 0, total = 0;
    for (float yaw : {-0.5f, -0.2f, 0.2f, 0.5f})
        for (float rise : {0.08f, 0.35f, 0.7f, 1.2f}) {
            const glm::vec3 d = glm::normalize(upwind * std::cos(yaw) + side * std::sin(yaw) + glm::vec3(0, rise, 0));
            explore::RayHit hit;
            ++total;
            ++rays;
            if (!m_world->raycast(origin, d, 15.0f * k, hit, true)) ++exposed;
        }
    result.exposure = static_cast<float>(exposed) / static_cast<float>(total);
    // Configured zones win over the rays (openings in a model must not let the street in).
    for (const Zone& z : m_zones)
        if (glm::all(glm::greaterThanEqual(origin, z.box.min)) && glm::all(glm::lessThanEqual(origin, z.box.max))) {
            result.connection = result.exposure = result.sky = z.indoor ? 0.0f : 1.0f;
            if (z.indoor) {
                result.openings.clear();
                result.raised.clear();
            }
            break;
        }
    return result;
}

// Material acoustics from material names (no acoustic data in the scenes): how much sound a
// surface lets through, how dull it makes it, how much of a reflection it absorbs.
void EnvironmentAudio::classifyAcoustics(const scene::Scene& scene) {
    m_materialAcoustics.clear();
    for (const scene::Material& material : scene.materials) {
        const std::string n = lower(material.name);
        MaterialAcoustics m;                       // masonry, stone, concrete, plaster: the default
        if (containsAny(n, {"glass", "window"})) m = {0.18f, 3000.0f, 0.05f};
        else if (containsAny(n, {"leaf", "leaves", "foliage", "plant", "bush", "ivy", "hedge", "tree", "flower", "grass"})) m = {0.7f, 9000.0f, 0.5f};
        else if (containsAny(n, {"curtain", "cloth", "fabric", "awning", "canvas", "parasol", "umbrella"})) m = {0.45f, 5000.0f, 0.55f};
        else if (containsAny(n, {"wood", "door", "plank", "shutter"})) m = {0.06f, 900.0f, 0.12f};
        else if (containsAny(n, {"metal", "iron", "steel", "forge", "chrome"})) m = {0.03f, 1200.0f, 0.04f};
        m_materialAcoustics.push_back(m);
    }
}

const EnvironmentAudio::MaterialAcoustics& EnvironmentAudio::acoustics(int material) const {
    static const MaterialAcoustics masonry;
    return material >= 0 && material < static_cast<int>(m_materialAcoustics.size()) ? m_materialAcoustics[static_cast<size_t>(material)]
                                                                                     : masonry;
}

void EnvironmentAudio::accountPropagation(std::chrono::steady_clock::time_point start, uint32_t rays) {
    m_propagationSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    m_propagationRays += rays;
}

// Sound path from an emitter to the listener (CPU rays, refreshed a few times per second per
// calling emitter):
//   direct        nothing in between: full level, full bandwidth
//   transmission  through up to four surfaces: their transmission factors multiply, the
//                 dullest one sets the low-pass (glass lets some through, walls hardly any)
//   diffraction   around a corner or over a roof edge: via an opening found by the probe, a point
//                 above the emitter or between them. Loss grows with the detour (extra path
//                 length), and a longer detour removes more treble; the sound then seems to come
//                 from that opening, at the length of the bent path.
// The strongest path wins (power), so a call is never cut off just because one ray is blocked.
EnvironmentAudio::Path EnvironmentAudio::computePath(const glm::vec3& emitter, const glm::vec3& listener, const Probe& probe) const {
    Path result;
    result.virtualPosition = emitter;
    uint32_t& rays = result.rays;
    const float k = m_worldScale;
    if (!m_world || !m_world->valid()) return result;
    const glm::vec3 toEmitter = emitter - listener;
    const float direct = glm::length(toEmitter);
    if (direct < 1e-3f) return result;
    const glm::vec3 dir = toEmitter / direct;
    // A bird sits in its tree or on its ledge: the last metre to it is not an obstacle (emitters
    // placed in canopies are inside branch geometry).
    const float perch = std::min(1.0f * k, direct * 0.5f);
    const auto blocked = [&](const glm::vec3& p) {
        const glm::vec3 d = emitter - p;
        const float len = glm::length(d);
        return len > perch && m_world->occluded(p, emitter - d / len * perch, true);
    };
    // Transmission (and the direct test: no hit = direct path).
    float transmission = 1.0f, cutoff = 20000.0f;
    glm::vec3 from = listener;
    float travelled = 0.0f;
    int hits = 0;
    for (; hits < 4; ++hits) {
        explore::RayHit hit;
        ++rays;
        if (!m_world->raycast(from, dir, direct - perch - travelled, hit, true)) break;
        const MaterialAcoustics& m = acoustics(hit.material);
        transmission *= m.transmission;
        cutoff = std::min(cutoff, m.cutoffHz);
        travelled += hit.distance + 0.05f * k;
        from = listener + dir * travelled;
        if (transmission < 1e-3f) break;
    }
    if (hits == 0) return result; // direct
    if (hits >= 4) transmission = 0.0f; // too much in the way
    float bestGain = transmission;
    float bestCutoff = cutoff;
    glm::vec3 bestVirtual = emitter;
    int bestKind = 1;
    // Diffraction candidates (path listener -> [via] -> point -> emitter):
    //   probe openings      seen from the listener by construction
    //   raised openings     above an opening (via it): over the roofline into the street
    //   above the emitter / raised midpoint: roof edges between the two (need both legs tested)
    struct Candidate {
        glm::vec3 point, via;
        float length, gain;
        int checks;  // 1: only point -> emitter; 2: also listener -> point
    };
    std::vector<Candidate> candidates;
    const auto add = [&](const glm::vec3& point, const glm::vec3& via, float viaLength, int checks) {
        const float length = viaLength + glm::distance(via, point) + glm::distance(point, emitter);
        const float detour = (length - direct) / k; // real metres
        // Loss: about -6 dB for a 2 m detour, -12 dB for 9 m; treble goes first.
        const float gain = 1.0f / (1.0f + 0.5f * detour);
        if (gain > bestGain) candidates.push_back({point, via, length, gain, checks});
    };
    for (const glm::vec3& p : probe.openings) add(p, listener, 0.0f, 1);
    for (const RaisedOpening& r : probe.raised) add(r.top, r.base, glm::distance(listener, r.base), 1);
    add(emitter + glm::vec3(0.0f, 3.0f * k, 0.0f), listener, 0.0f, 2);
    add(glm::mix(listener, emitter, 0.5f) + glm::vec3(0.0f, 0.4f * direct, 0.0f), listener, 0.0f, 2);
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) { return a.gain > b.gain; });
    // Strongest first: the first open path is the best one.
    for (const Candidate& c : candidates) {
        ++rays;
        if (blocked(c.point)) continue;
        if (c.checks == 2) {
            ++rays;
            if (m_world->occluded(listener, c.point, true)) continue;
        }
        const float detour = (c.length - direct) / k;
        bestGain = c.gain;
        bestCutoff = std::clamp(16000.0f / (1.0f + 0.8f * detour), 700.0f, 20000.0f);
        // Heard from the direction the sound arrives from (the first bend), at the bent length.
        bestVirtual = listener + glm::normalize((c.via == listener ? c.point : c.via) - listener) * c.length;
        bestKind = 2;
        break;
    }
    result.gain = bestGain;
    result.cutoff = bestCutoff;
    result.virtualPosition = bestVirtual;
    result.kind = bestKind;
    return result;
}

void EnvironmentAudio::applyPath(AudioEmitter& e, const Path& path) {
    e.pathGainTarget = path.gain;
    e.cutoffTarget = path.cutoff;
    e.virtualTarget = path.virtualPosition;
    e.pathKind = path.kind;
}

// Synchronous propagation of one emitter (a call starting, test hooks).
void EnvironmentAudio::propagate(AudioEmitter& e, const glm::vec3& listener) {
    const auto start = std::chrono::steady_clock::now();
    const Path path = computePath(e.position, listener, m_probe);
    applyPath(e, path);
    accountPropagation(start, path.rays);
}

// Background acoustic job: the probe at the listener and the paths of the calling emitters,
// a few times per second on a worker thread (the collision world is immutable while it runs).
void EnvironmentAudio::pollAcousticJob(const ListenerState& listener, const EnvironmentAudioSettings& settings) {
    if (m_job.valid() && m_job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        JobResult r = m_job.get();
        m_probe = std::move(r.probe);
        m_connectionTarget = m_probe.connection;
        m_skyTarget = m_probe.sky;
        m_exposureTarget = m_probe.exposure;
        if (r.emitterGeneration == m_emitterGeneration)
            for (const auto& [index, path] : r.paths)
                if (index < m_emitters.size()) applyPath(m_emitters[index], path);
        m_propagationSeconds += r.seconds;
        m_propagationRays += r.rays;
        m_probeKnown = true;
    }
    if (m_job.valid() || m_time < m_nextQuery || !m_world) return;
    m_nextQuery = m_time + 0.25;
    std::vector<std::pair<size_t, glm::vec3>> calling;
    for (size_t i = 0; i < m_emitters.size(); ++i)
        if (m_engine->playing(m_emitters[i].voice)) calling.emplace_back(i, m_emitters[i].position);
    const glm::vec3 origin = listener.position, wind = settings.wind.direction;
    const float rotation = m_probeRotation;
    m_probeRotation = std::fmod(m_probeRotation + 0.7f, 6.2831853f);
    const uint64_t generation = m_emitterGeneration;
    m_job = std::async(std::launch::async, [this, origin, wind, rotation, calling, generation] {
        const auto start = std::chrono::steady_clock::now();
        JobResult r;
        r.emitterGeneration = generation;
        r.probe = computeProbe(origin, wind, rotation);
        r.rays = r.probe.rays;
        for (const auto& [index, position] : calling) {
            Path path = computePath(position, origin, r.probe);
            r.rays += path.rays;
            r.paths.emplace_back(index, path);
        }
        r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return r;
    });
}

void EnvironmentAudio::waitForAcousticJob() {
    if (m_job.valid()) m_job.wait();
    m_job = {};
}



// Shared gust model: wind strength factor = slowly wandering base + random gusts.
void EnvironmentAudio::updateGusts(float dt, const WindParameters& wind) {
    const float gustiness = std::clamp(wind.gustiness, 0.0f, 1.0f);
    if (m_time >= m_nextBaseChange) {
        m_windBaseTarget = random(0.25f, 0.45f);
        m_nextBaseChange = m_time + random(4.0f, 9.0f);
    }
    m_windBase += (m_windBaseTarget - m_windBase) * std::min(1.0f, dt / 3.0f);
    if (m_time >= m_nextGust && gustiness > 0.0f) {
        Gust g;
        g.start = m_time;
        g.peak = gustiness * random(0.35f, 0.9f);
        g.attack = random(1.5f, 3.0f);   // gusts swell over seconds
        g.hold = random(0.5f, 2.5f);
        g.release = random(2.0f, 4.5f);
        m_gusts.push_back(g);
        const float mean = 1.0f / std::max(wind.gustFrequency, 0.01f);
        m_nextGust = m_time + std::clamp(-std::log(std::max(random(0.0f, 1.0f), 1e-4f)) * mean, 1.5f, mean * 4.0f);
    }
    float gust = 0.0f;
    for (const Gust& g : m_gusts) {
        const float t = static_cast<float>(m_time - g.start);
        if (t < g.attack) gust += g.peak * smooth01(t / g.attack);
        else if (t < g.attack + g.hold) gust += g.peak;
        else gust += g.peak * (1.0f - smooth01((t - g.attack - g.hold) / g.release));
    }
    std::erase_if(m_gusts, [&](const Gust& g) { return m_time - g.start > g.attack + g.hold + g.release; });
    // Overlapping gusts saturate softly instead of adding up without bound.
    m_stats.gust = m_windHold >= 0.0f ? m_windHold : 1.4f * std::tanh((m_windBase * (1.0f - 0.3f * gustiness) + gust) / 1.4f);
}

void EnvironmentAudio::stopBirdCalls() {
    if (!m_engine) return;
    for (AudioEmitter& e : m_emitters) m_engine->stop(e.voice, 30.0f);
}

void EnvironmentAudio::triggerGust(float strength) {
    Gust g;
    g.start = m_time;
    g.peak = strength;
    g.attack = 2.0f;
    g.hold = 1.5f;
    g.release = 2.5f;
    m_gusts.push_back(g);
}

void EnvironmentAudio::keepLooping(LoopLayer& layer, Bus bus) {
    if (layer.pcm.empty() || m_engine->playing(layer.voice)) return;
    PlayParams p;
    p.buffer = &layer.pcm;
    p.bus = bus;
    p.loop = true;
    p.volume = 0.0f; // faded up by the level updates
    p.startFrame = static_cast<uint64_t>(random(0.0f, 0.8f) * static_cast<float>(layer.pcm.frames()));
    layer.voice = m_engine->play(p);
}

void EnvironmentAudio::updateBeds(const ListenerState& listener, const EnvironmentAudioSettings& settings) {
    const float outdoor = m_stats.outdoor;   // connection to the outdoors (gate, smoothed)
    const float exposure = m_stats.windExposure;
    keepLooping(m_ambienceOpen, Bus::Ambience);
    keepLooping(m_ambienceMuffled, Bus::Ambience);
    keepLooping(m_windOpen, Bus::Wind);
    keepLooping(m_windMuffled, Bus::Wind);
    // Ambience: open air outdoors; the muffled layer only colours the way through a doorway
    // (strongest half way); fully inside, the outdoor ambience is gone - a quiet interior.
    const float ambienceOpen = 0.9f * outdoor * std::sqrt(outdoor), ambienceMuffled = 1.4f * outdoor * std::sqrt(outdoor) * (1.0f - outdoor);
    m_engine->setVolume(m_ambienceOpen.voice, ambienceOpen, 250.0f);
    m_engine->setVolume(m_ambienceMuffled.voice, ambienceMuffled, 250.0f);
    // Fewer open directions = sound arriving more by reflection: duller.
    m_engine->setLowpass(m_ambienceOpen.voice, glm::mix(2500.0f, 20000.0f, std::sqrt(std::clamp(m_stats.connection, 0.0f, 1.0f))));
    m_stats.ambienceGain = std::sqrt(ambienceOpen * ambienceOpen + ambienceMuffled * ambienceMuffled);

    // Wind: strength from the gust model and the wind speed; the open-air layer where the upwind
    // side is open, a muffled layer behind walls and indoors.
    const WindParameters& wind = settings.wind;
    const float speedFactor = std::clamp(wind.speed / 8.0f, 0.0f, 1.5f);
    const float strength = speedFactor * std::clamp(m_stats.gust, 0.0f, 1.5f);
    const float openness = outdoor * (0.55f + 0.45f * exposure);
    m_stats.windLevel = strength * openness;
    // Muffled wind only where it is outdoors but sheltered; none indoors.
    const float windOpen = 1.1f * m_stats.windLevel, windMuffled = 0.16f * strength * (outdoor - openness);
    m_engine->setVolume(m_windOpen.voice, windOpen, 200.0f);
    m_engine->setVolume(m_windMuffled.voice, windMuffled, 200.0f);
    m_stats.windGain = std::sqrt(windOpen * windOpen + windMuffled * windMuffled);
    // Heard a little more from the side the wind comes from; slightly brighter in gusts.
    glm::vec3 airDir = wind.direction;
    airDir.y = 0.0f;
    airDir = glm::dot(airDir, airDir) > 1e-8f ? glm::normalize(airDir) : glm::vec3(1, 0, 0);
    glm::vec3 forward = listener.forward;
    forward.y = 0.0f;
    forward = glm::dot(forward, forward) > 1e-6f ? glm::normalize(forward) : glm::vec3(0, 0, -1);
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    m_engine->setPan(m_windOpen.voice, std::clamp(glm::dot(right, -airDir) * 0.3f, -0.3f, 0.3f));
    m_engine->setPitch(m_windOpen.voice, 0.95f + 0.08f * std::clamp(m_stats.gust, 0.0f, 1.2f));
}

void EnvironmentAudio::update(float dt, const ListenerState& listener, const EnvironmentAudioSettings& settings,
                              const std::vector<explore::FootstepEvent>& events) {
    m_time += dt;
    if (!m_engine || !m_engine->available()) return;
    m_engine->update();
    m_stats.loaded = m_loaded.load(std::memory_order_acquire);
    if (!m_stats.loaded) return; // still decoding: stay silent

    m_engine->setMasterVolume(settings.master);
    m_engine->setBusVolume(Bus::Ambience, settings.ambience);
    m_engine->setBusVolume(Bus::Birds, settings.birds);
    m_engine->setBusVolume(Bus::Footsteps, settings.footsteps);
    m_engine->setBusVolume(Bus::Wind, settings.windAmbience);
    m_engine->setBusVolume(Bus::Buffeting, settings.buffetingEnabled ? settings.buffeting : 0.0f, 400.0f);
    m_engine->setSpatialization(settings.spatial);
    m_engine->setListener(listener.position, listener.forward, listener.up);

    // Listener velocity (smoothed) for the relative airflow; teleports are ignored.
    if (m_haveListener && dt > 0.0f) {
        const glm::vec3 v = (listener.position - m_lastListener) / dt;
        if (glm::length(v) < 40.0f) m_listenerVelocity += (v - m_listenerVelocity) * std::min(1.0f, dt * 5.0f);
    }
    m_lastListener = listener.position;
    m_haveListener = true;

    // Acoustic probe and the calling emitters' paths: a background job every 0.25 s.
    pollAcousticJob(listener, settings);
    if (!m_probeKnown && m_world) {
        // The very first probe is computed right away (one-off): the first frame must already
        // know whether it is inside.
        const auto start = std::chrono::steady_clock::now();
        m_probe = computeProbe(listener.position, settings.wind.direction, 0.0f);
        m_connectionTarget = m_probe.connection;
        m_skyTarget = m_probe.sky;
        m_exposureTarget = m_probe.exposure;
        accountPropagation(start, m_probe.rays);
        m_probeKnown = true;
    }
    // Connected outdoor amount: a covered street (~0.2 connection and more) is fully outdoors,
    // a sealed room (0) is not; in between a doorway.
    const float outdoorTarget = smooth01(m_connectionTarget / 0.12f);
    // The very first measurement is taken as it is: starting indoors must not begin with a burst
    // of outdoor sound.
    if (!m_environmentKnown) {
        m_environmentKnown = true;
        m_stats.skyOpenness = m_skyTarget;
        m_stats.windExposure = m_exposureTarget;
        m_stats.connection = m_connectionTarget;
        m_stats.outdoor = outdoorTarget;
    }
    // One smoothing stage (0.8 s time constant: a doorway crossfade of two to three seconds).
    m_stats.skyOpenness += (m_skyTarget - m_stats.skyOpenness) * std::min(1.0f, dt / 0.3f);
    m_stats.windExposure += (m_exposureTarget - m_stats.windExposure) * std::min(1.0f, dt / 0.6f);
    m_stats.connection += (m_connectionTarget - m_stats.connection) * std::min(1.0f, dt / 0.8f);
    m_stats.outdoor += (outdoorTarget - m_stats.outdoor) * std::min(1.0f, dt / 0.8f);
    // Propagation cost, per second of simulated time.
    m_propagationWindow += dt;
    if (m_propagationWindow >= 1.0) {
        m_stats.propagationMsPerSecond = static_cast<float>(m_propagationSeconds * 1000.0 / m_propagationWindow);
        m_stats.propagationRaysPerSecond = static_cast<uint32_t>(static_cast<double>(m_propagationRays) / m_propagationWindow);
        m_propagationSeconds = 0.0;
        m_propagationRays = 0;
        m_propagationWindow = 0.0;
    }

    updateGusts(dt, settings.wind);
    updateBeds(listener, settings);

    // --- birds --------------------------------------------------------------------------------------
    // Each call follows its propagation path (level, low-pass, apparent position), smoothed; in a
    // place with no connection to the outdoors (a sealed room) the calls fade out.
    const float birdsOutdoor = smooth01(m_stats.outdoor / 0.5f);
    uint32_t calling = 0;
    for (const AudioEmitter& e : m_emitters) calling += m_engine->playing(e.voice) ? 1u : 0u;
    const float follow = std::min(1.0f, dt / 0.3f);
    for (AudioEmitter& e : m_emitters) {
        if (m_engine->playing(e.voice)) {
            e.pathGain += (e.pathGainTarget - e.pathGain) * follow;
            e.cutoff += (e.cutoffTarget - e.cutoff) * follow;
            e.virtualPosition += (e.virtualTarget - e.virtualPosition) * follow;
            e.occlusion = e.pathGain;
            m_engine->setVolume(e.voice, e.callVolume * e.pathGain * birdsOutdoor, 300.0f);
            m_engine->setLowpass(e.voice, e.cutoff);
            m_engine->setPosition(e.voice, e.virtualPosition);
            continue;
        }
        if (m_time < e.nextCall) continue;
        if (birdsOutdoor < 0.05f) {  // indoors: no new calls
            e.nextCall = m_time + random(1.0f, 3.0f);
            continue;
        }
        if (calling >= static_cast<uint32_t>(std::max(settings.maxBirdCalls, 0))) {
            e.nextCall = m_time + random(1.0f, 3.0f); // too many at once: a little later
            continue;
        }
        if (startBirdCall(e)) ++calling;
        e.nextCall = m_time + random(settings.birdIntervalMin, std::max(settings.birdIntervalMax, settings.birdIntervalMin + 0.1f));
    }
    m_stats.activeBirdCalls = calling;

    updateBuffeting(dt, listener, settings);
    for (const explore::FootstepEvent& event : events) playFootstep(event, listener, settings);
    while (!m_footstepVoices.empty() && !m_engine->playing(m_footstepVoices.front())) m_footstepVoices.pop_front();
}

bool EnvironmentAudio::startBirdCall(AudioEmitter& e) {
    if (m_birds.empty()) return false;
    BirdSource& source = m_birds[std::uniform_int_distribution<size_t>(0, m_birds.size() - 1)(m_rng)];
    const uint64_t frames = source.pcm.frames();
    const uint32_t rate = source.pcm.sampleRate;
    const uint64_t length = std::min<uint64_t>(static_cast<uint64_t>(random(1.6f, 4.2f) * static_cast<float>(rate)), frames / 2);
    if (length < rate / 2) return false;
    // Start where the recording is actively calling (several tries).
    uint64_t start = 0;
    for (int attempt = 0; attempt < 12; ++attempt) {
        start = static_cast<uint64_t>(random(0.0f, 1.0f) * static_cast<float>(frames - length));
        const size_t window = static_cast<size_t>(start / (rate / 10));
        if (window < source.activity.size() && source.activity[window] >= source.threshold) break;
    }
    PlayParams p;
    p.buffer = &source.pcm;
    p.startFrame = start;
    p.frameCount = length;
    p.bus = Bus::Birds;
    p.positional = true;
    p.position = e.position;
    // Full level within 8 m, then inverse distance with a gentle rolloff: about -9 dB at 30 m,
    // -14 dB at 60 m - birds on the next roof stay audible, as they are.
    p.minDistance = 8.0f;
    p.maxDistance = 150.0f;
    p.rolloff = 0.8f;
    p.pitch = random(0.94f, 1.06f);
    if (m_haveListener) propagate(e, m_lastListener);
    e.pathGain = e.pathGainTarget;
    e.cutoff = e.cutoffTarget;
    e.virtualPosition = e.virtualTarget;
    e.occlusion = e.pathGain;
    p.position = e.virtualPosition;
    p.lowpassHz = e.cutoff;
    e.callVolume = e.loudness * random(0.6f, 1.0f);
    p.volume = e.callVolume * e.pathGain * smooth01(m_stats.outdoor / 0.5f);
    p.fadeInMs = 60.0f;
    p.fadeOutMs = 300.0f;
    e.voice = m_engine->play(p);
    if (!e.voice.valid()) return false;
    ++e.calls;
    ++m_stats.birdCallsStarted;
    if (e.pathKind != 0) ++m_stats.birdCallsOccluded;
    return true;
}

bool EnvironmentAudio::triggerBirdCall(size_t emitter) {
    if (!m_loaded || !m_engine || emitter >= m_emitters.size()) return false;
    m_engine->stop(m_emitters[emitter].voice);
    return startBirdCall(m_emitters[emitter]);
}

void EnvironmentAudio::updateBuffeting(float dt, const ListenerState& listener, const EnvironmentAudioSettings& settings) {
    if (m_rumble.pcm.empty()) return;
    keepLooping(m_rumble, Bus::Buffeting);
    keepLooping(m_flutter, Bus::Buffeting);
    const WindParameters& wind = settings.wind;
    // Airflow at the microphone: the (gusting) wind minus the listener's own motion.
    glm::vec3 airDir = wind.direction;
    airDir.y = 0.0f;
    airDir = glm::dot(airDir, airDir) > 1e-8f ? glm::normalize(airDir) : glm::vec3(1, 0, 0);
    glm::vec3 air = airDir * wind.speed * std::clamp(m_stats.gust, 0.0f, 1.5f) - m_listenerVelocity;
    air.y = 0.0f;
    const float airSpeed = glm::length(air);
    const glm::vec3 flow = airSpeed > 1e-4f ? air / airSpeed : glm::vec3(0.0f);
    glm::vec3 forward = listener.forward;
    forward.y = 0.0f;
    forward = glm::dot(forward, forward) > 1e-6f ? glm::normalize(forward) : glm::vec3(0, 0, -1);
    const glm::vec3 right = glm::normalize(glm::cross(forward, glm::vec3(0, 1, 0)));
    // Facing into the airflow: the wind comes at the front of the microphone.
    const float into = std::clamp(0.5f + 0.5f * glm::dot(forward, -flow), 0.0f, 1.0f);
    m_stats.facing = 0.25f + 0.75f * std::pow(into, 1.5f);
    // The wind itself: upwind exposure (behind buildings it still swirls, 0.45); a place with no
    // connection to the outdoors has no wind. Independent of how audible birds or traffic are.
    const float shelter = smooth01(m_stats.connection / 0.05f) * (0.45f + 0.55f * m_stats.windExposure);
    const float atMic = std::clamp(settings.buffetingIntensity, 0.0f, 1.0f) * (airSpeed / 5.0f) * m_stats.facing * shelter;
    // A microphone only starts to buffet above some airflow, then quickly.
    m_stats.buffetingDrive = smooth01((atMic - 0.15f) / 0.45f);
    // Irregular bursts: a new burst level every 40-180 ms; strong drive = frequent strong bursts.
    if (m_time >= m_nextBurst) {
        const float d = m_stats.buffetingDrive;
        m_burstTarget = random(0.0f, 1.0f) < 0.25f + 0.65f * d ? random(0.35f, 1.0f) : random(0.0f, 0.2f);
        m_nextBurst = m_time + random(0.04f, 0.18f);
    }
    m_burst += (m_burstTarget - m_burst) * std::min(1.0f, dt * 18.0f);
    const float level = m_stats.buffetingDrive * (0.35f + 0.65f * m_burst);
    m_stats.buffetingLevel = settings.buffetingEnabled ? level : 0.0f;
    m_engine->setVolume(m_rumble.voice, 0.85f * level, 30.0f);
    m_engine->setVolume(m_flutter.voice, 0.45f * level * m_stats.buffetingDrive, 30.0f);
    const float pan = std::clamp(glm::dot(right, -flow) * 0.35f, -0.35f, 0.35f); // the windward side
    m_engine->setPan(m_rumble.voice, pan * 0.5f);
    m_engine->setPan(m_flutter.voice, pan);
    m_engine->setPitch(m_flutter.voice, 0.9f + 0.2f * m_burst);
}

void EnvironmentAudio::playFootstep(const explore::FootstepEvent& event, const ListenerState& listener,
                                    const EnvironmentAudioSettings& settings) {
    const Surface wanted = surfaceForMaterial(event.material, settings.fallbackSurface);
    const Surface surface = availableSurface(wanted);
    m_stats.lastGroundMaterial = materialName(event.material);
    if (surface == Surface::Count) return; // no footstep recordings at all
    m_stats.lastSurface = wanted == surface ? surfaceName(surface)
                                            : std::format("{} (as {}: no {} samples)", surfaceName(wanted), surfaceName(surface),
                                                          surfaceName(wanted));
    const bool landing = event.type == explore::FootstepEvent::Type::Land;
    const size_t si = static_cast<size_t>(surface);
    const auto& pool = landing ? m_heavySteps[si] : m_steps[si];
    if (pool.empty()) return;
    // Random sample, never one of the last two of this surface.
    int index = std::uniform_int_distribution<int>(0, static_cast<int>(pool.size()) - 1)(m_rng);
    for (int attempt = 0; attempt < 6 && pool.size() > 2 && (index == m_lastStep[si] || index == m_secondLastStep[si]); ++attempt)
        index = std::uniform_int_distribution<int>(0, static_cast<int>(pool.size()) - 1)(m_rng);
    m_secondLastStep[si] = m_lastStep[si];
    m_lastStep[si] = index;

    // At the ground under the camera, the stepping foot a little to its side and ahead, attached
    // to the listener (listener space: +x right, +y up, -z ahead) so it follows while walking.
    const float side = event.leftFoot ? -0.12f : 0.12f;
    PlayParams p;
    p.buffer = &pool[static_cast<size_t>(index)];
    p.bus = Bus::Footsteps;
    p.positional = true;
    p.listenerRelative = true;
    p.position = glm::vec3(side, -listener.groundDepth, -0.15f);
    p.minDistance = 2.5f; // full level within this distance: the own feet are not attenuated
    p.maxDistance = 10.0f;
    p.fadeOutMs = 40.0f;
    const uint64_t frames = p.buffer->frames();
    const uint32_t rate = p.buffer->sampleRate;
    switch (event.type) {
    case explore::FootstepEvent::Type::Step: {
        // Speed sets the force of a step: softer when creeping or crouching, firmer when sprinting.
        const float speedGain = std::clamp(0.55f + 0.3f * event.speed, 0.5f, 1.0f);
        p.volume = 0.55f * speedGain * random(0.85f, 1.0f) * (event.sprinting ? 1.25f : 1.0f);
        p.pitch = random(0.97f, 1.03f) * (event.sprinting ? 1.03f : 1.0f);
        // Sprinting: shorter ring-out and slight timing jitter between the alternating feet.
        p.frameCount = std::min<uint64_t>(frames, static_cast<uint64_t>((event.sprinting ? 0.32 : 0.45) * rate));
        p.delayMs = event.sprinting ? random(0.0f, 12.0f) : random(0.0f, 5.0f);
        ++m_stats.footstepsPlayed;
        break;
    }
    case explore::FootstepEvent::Type::Jump:
        // The push-off is a footstep too: a quiet, short one.
        p.volume = 0.35f * random(0.85f, 1.0f);
        p.pitch = random(1.0f, 1.05f);
        p.frameCount = std::min<uint64_t>(frames, static_cast<uint64_t>(0.22 * rate));
        ++m_stats.jumpsPlayed;
        break;
    case explore::FootstepEvent::Type::Land: {
        // Impact speed (m/s): ~2.9 after a normal jump, ~4.4 after a 1 m drop.
        if (event.speed < 0.8f) return; // stepping off a kerb: the next footstep covers it
        const float impact = std::clamp((event.speed - 1.0f) / 5.0f, 0.0f, 1.0f);
        p.volume = 0.35f + 0.45f * impact;
        p.pitch = random(0.87f, 0.92f) - 0.05f * impact;
        p.position.x = 0.0f;
        ++m_stats.landingsPlayed;
        if (event.speed > 3.5f && pool.size() > 1) {
            // Bigger drop: the second foot lands a moment later.
            PlayParams second = p;
            second.buffer = &pool[static_cast<size_t>((index + 1) % static_cast<int>(pool.size()))];
            second.volume = p.volume * 0.7f;
            second.delayMs = random(45.0f, 80.0f);
            second.position.x = 0.12f;
            if (VoiceHandle v = m_engine->play(second); v.valid()) m_footstepVoices.push_back(v);
        }
        break;
    }
    }
    // At most three footsteps overlap: the oldest fades out quickly.
    while (m_footstepVoices.size() >= 3) {
        m_engine->stop(m_footstepVoices.front(), 30.0f);
        m_footstepVoices.pop_front();
    }
    if (VoiceHandle v = m_engine->play(p); v.valid()) m_footstepVoices.push_back(v);
}

void EnvironmentAudio::drawDebug(dbg::DebugDraw& draw, const glm::vec3& listener) const {
    for (size_t i = 0; i < m_emitters.size(); ++i) {
        const AudioEmitter& e = m_emitters[i];
        const bool calling = m_engine && m_engine->playing(e.voice);
        const dbg::Color color = e.kind == AudioEmitter::Kind::BirdTree ? dbg::colors::Green
                                 : e.kind == AudioEmitter::Kind::BirdRoof ? dbg::colors::Cyan
                                                                           : dbg::colors::Yellow;
        draw.sphere(e.position, calling ? 0.6f : 0.35f, calling ? dbg::colors::Orange : color, dbg::DepthMode::AlwaysOnTop);
        if (calling) draw.line(listener, e.position, dbg::colors::Orange, dbg::DepthMode::Tested);
        draw.text3D(e.position + glm::vec3(0.0f, 0.8f, 0.0f),
                    std::format("{} {}{}{}", emitterKindName(e.kind), i, calling ? " calling" : "",
                                calling && e.occlusion < 1.0f ? " (behind geometry)" : ""),
                    color);
    }
}

} // namespace audio
