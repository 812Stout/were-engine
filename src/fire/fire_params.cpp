#include "fire/fire_params.h"

#include "core/log.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <fstream>
#include <functional>
#include <sstream>

namespace fire {

namespace {

// UTF-8 path text with forward slashes on every platform (path::string() is locale-encoded on Windows).
std::string pathText(const std::filesystem::path& path) {
    const std::u8string text = path.generic_u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}
std::filesystem::path pathFromText(const std::string& text) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

std::string trim(const std::string& text) {
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

bool parseFloat(const std::string& text, float& out) {
    // Locale independent: a German or French system must read "0.5" too.
    float value = 0.0f;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc() || end != text.data() + text.size() || !std::isfinite(value)) return false;
    out = value;
    return true;
}

bool parseVec3(const std::string& text, glm::vec3& out) {
    std::istringstream stream(text);
    std::string parts[3], extra;
    glm::vec3 value;
    if (!(stream >> parts[0] >> parts[1] >> parts[2]) || (stream >> extra)) return false;
    for (int i = 0; i < 3; ++i)
        if (!parseFloat(parts[i], value[i])) return false;
    out = value;
    return true;
}

struct Field {
    const char* key;
    std::function<std::string(const FireEmitter&)> write;
    std::function<bool(FireEmitter&, const std::string&)> read;
};

Field field(const char* key, float FireEmitter::*member) {
    return {key, [member](const FireEmitter& e) { return std::format("{}", e.*member); },
            [member](FireEmitter& e, const std::string& t) { return parseFloat(t, e.*member); }};
}
Field field(const char* key, glm::vec3 FireEmitter::*member) {
    return {key, [member](const FireEmitter& e) { return std::format("{} {} {}", (e.*member).x, (e.*member).y, (e.*member).z); },
            [member](FireEmitter& e, const std::string& t) { return parseVec3(t, e.*member); }};
}
Field field(const char* key, bool FireEmitter::*member) {
    return {key, [member](const FireEmitter& e) { return std::string(e.*member ? "1" : "0"); },
            [member](FireEmitter& e, const std::string& t) {
                if (t != "0" && t != "1" && t != "true" && t != "false") return false;
                e.*member = t == "1" || t == "true";
                return true;
            }};
}
Field field(const char* key, std::string FireEmitter::*member) {
    return {key, [member](const FireEmitter& e) { return e.*member; },
            [member](FireEmitter& e, const std::string& t) {
                e.*member = t;
                return true;
            }};
}

const std::vector<Field>& fields() {
    using E = FireEmitter;
    static const std::vector<Field> table = {
        field("name", &E::name),
        field("enabled", &E::enabled),
        {"source", [](const E& e) { return std::string(e.source == FireSource::VdbSequence ? "vdb" : "simulation"); },
         [](E& e, const std::string& t) {
             if (t != "vdb" && t != "simulation") return false;
             e.source = t == "vdb" ? FireSource::VdbSequence : FireSource::Simulation;
             return true;
         }},
        field("position", &E::position),
        field("size", &E::size),
        field("yaw", &E::yaw),
        field("scale", &E::scale),
        field("temperature_scale", &E::temperatureScale),
        field("temperature_offset", &E::temperatureOffset),
        field("density_scale", &E::densityScale),
        field("intensity", &E::intensity),
        field("soot_absorption", &E::sootAbsorption),
        field("smoke_extinction", &E::smokeExtinction),
        field("smoke_albedo", &E::smokeAlbedo),
        field("anisotropy", &E::anisotropy),
        field("multiple_scattering", &E::multipleScattering),
        field("distortion", &E::distortion),
        field("animation_speed", &E::animationSpeed),
        {"path", [](const E& e) { return pathText(e.path); },
         [](E& e, const std::string& t) {
             e.path = pathFromText(t);
             return true;
         }},
        field("fps", &E::framesPerSecond),
        field("loop", &E::loop),
        field("z_up", &E::zUp),
        field("density_grid", &E::densityGrid),
        field("temperature_grid", &E::temperatureGrid),
        field("flame_grid", &E::flameGrid),
        field("ambient_temperature", &E::ambientTemperature),
        field("temperature_range", &E::temperatureRange),
        field("burner_radius", &E::burnerRadius),
        field("fuel_rate", &E::fuelRate),
        field("flame_temperature", &E::flameTemperature),
        field("burn_rate", &E::burnRate),
        field("cooling_rate", &E::coolingRate),
        field("smoke_yield", &E::smokeYield),
        field("smoke_dissipation", &E::smokeDissipation),
        field("buoyancy", &E::buoyancy),
        field("expansion", &E::expansion),
        field("vorticity", &E::vorticity),
        field("turbulence", &E::turbulence),
        field("wind", &E::wind),
        {"seed", [](const E& e) { return std::to_string(e.seed); },
         [](E& e, const std::string& t) {
             const auto [end, ec] = std::from_chars(t.data(), t.data() + t.size(), e.seed);
             return ec == std::errc() && end == t.data() + t.size();
         }},
    };
    return table;
}

} // namespace

const char* fireSourceName(FireSource source) {
    switch (source) {
    case FireSource::Simulation: return "GPU simulation";
    case FireSource::VdbSequence: return "VDB sequence";
    default: return "?";
    }
}

const char* fireQualityName(FireQuality quality) {
    switch (quality) {
    case FireQuality::Low: return "low";
    case FireQuality::Medium: return "medium";
    case FireQuality::High: return "high";
    case FireQuality::Ultra: return "ultra";
    case FireQuality::Cinematic: return "cinematic";
    default: return "?";
    }
}

void applyFireQuality(FireSettings& s, FireQuality quality) {
    struct Preset {
        uint32_t divisor, steps;
        float stepVoxels;
        uint32_t lightGrid, lightSteps, sim, pressure, substeps, shadowSteps;
    };
    static constexpr Preset kPresets[] = {
        {2, 64, 1.50f, 24, 12, 64, 24, 1, 8},     // low
        {2, 96, 1.00f, 32, 16, 96, 32, 1, 12},    // medium
        {1, 160, 0.75f, 48, 24, 128, 40, 1, 16},  // high
        {1, 256, 0.50f, 64, 32, 192, 40, 1, 24},  // ultra
        {1, 448, 0.33f, 96, 48, 256, 48, 1, 32},  // cinematic: maximum fidelity
    };
    if (quality >= FireQuality::Count) return;
    const Preset& p = kPresets[static_cast<uint32_t>(quality)];
    s.quality = quality;
    s.renderDivisor = p.divisor;
    s.maxSteps = p.steps;
    s.stepVoxels = p.stepVoxels;
    s.lightGrid = p.lightGrid;
    s.lightSteps = p.lightSteps;
    s.simResolution = p.sim;
    s.pressureIterations = p.pressure;
    s.simSubsteps = p.substeps;
    s.shadowRaySteps = p.shadowSteps;
}

void sanitize(FireEmitter& e) {
    const auto clamp = [](float& v, float lo, float hi) { v = std::isfinite(v) ? std::clamp(v, lo, hi) : lo; };
    const auto clamp3 = [&](glm::vec3& v, float lo, float hi) {
        for (int i = 0; i < 3; ++i) clamp(v[i], lo, hi);
    };
    clamp3(e.position, -1e5f, 1e5f);
    clamp3(e.size, 0.1f, 200.0f);
    clamp(e.yaw, -3600.0f, 3600.0f);
    clamp(e.scale, 0.01f, 100.0f);
    clamp(e.temperatureScale, 0.0f, 4.0f);
    clamp(e.temperatureOffset, -2000.0f, 2000.0f);
    clamp(e.densityScale, 0.0f, 100.0f);
    clamp(e.intensity, 0.0f, 100.0f);
    clamp(e.sootAbsorption, 0.0f, 500.0f);
    clamp(e.smokeExtinction, 0.0f, 500.0f);
    clamp3(e.smokeAlbedo, 0.0f, 0.999f);
    clamp(e.anisotropy, -0.95f, 0.95f);
    clamp(e.multipleScattering, 0.0f, 1.0f);
    clamp(e.distortion, 0.0f, 20.0f);
    clamp(e.animationSpeed, 0.0f, 10.0f);
    clamp(e.framesPerSecond, 1.0f, 240.0f);
    clamp(e.ambientTemperature, 150.0f, 400.0f);
    clamp(e.temperatureRange, 0.0f, 6000.0f);
    clamp(e.burnerRadius, 0.01f, 100.0f);
    clamp(e.fuelRate, 0.0f, 10.0f);
    clamp(e.flameTemperature, 600.0f, 4000.0f);
    clamp(e.burnRate, 0.05f, 20.0f);
    clamp(e.coolingRate, 0.0f, 20.0f);
    clamp(e.smokeYield, 0.0f, 10.0f);
    clamp(e.smokeDissipation, 0.0f, 10.0f);
    clamp(e.buoyancy, 0.0f, 10.0f);
    clamp(e.expansion, 0.0f, 5.0f);
    clamp(e.vorticity, 0.0f, 5.0f);
    clamp(e.turbulence, 0.0f, 10.0f);
    clamp3(e.wind, -30.0f, 30.0f);
}

const char* firePresetName(FirePreset preset) {
    switch (preset) {
    case FirePreset::Campfire: return "campfire";
    case FirePreset::Torch: return "torch";
    case FirePreset::Bonfire: return "bonfire";
    case FirePreset::Blaze: return "blaze";
    case FirePreset::Smoke: return "smoke";
    default: return "?";
    }
}

FireEmitter presetEmitter(FirePreset preset) {
    FireEmitter e;
    e.name = firePresetName(preset);
    switch (preset) {
    case FirePreset::Campfire: // a wood fire: half a metre of flame, little smoke
        e.size = {1.6f, 2.8f, 1.6f};
        e.burnerRadius = 0.26f;
        e.smokeYield = 0.5f;
        break;
    case FirePreset::Torch:
        e.size = {0.7f, 1.4f, 0.7f};
        e.burnerRadius = 0.09f;
        e.burnRate = 2.4f;
        e.smokeYield = 0.4f;
        e.sootAbsorption = 14.0f; // a thin flame needs dense soot to be as bright
        break;
    case FirePreset::Bonfire:
        e.size = {3.2f, 6.4f, 3.2f};
        e.burnerRadius = 0.7f;
        e.burnRate = 1.0f;
        break;
    case FirePreset::Blaze: // burning fuel: tall flames under dark, rolling smoke
        e.size = {5.0f, 10.0f, 5.0f};
        e.burnerRadius = 1.2f;
        e.burnRate = 0.8f;
        e.smokeYield = 2.2f;
        e.smokeAlbedo = glm::vec3(0.22f, 0.21f, 0.20f);
        e.vorticity = 0.5f;
        break;
    case FirePreset::Smoke: // smouldering: no visible flame, pale smoke
        e.size = {2.4f, 5.0f, 2.4f};
        e.burnerRadius = 0.3f;
        e.flameTemperature = 700.0f;
        e.sootAbsorption = 0.0f;
        e.smokeYield = 2.0f;
        e.smokeAlbedo = glm::vec3(0.86f);
        break;
    default: break;
    }
    return e;
}

uint32_t newEmitterId() {
    static uint32_t next = 0;
    return ++next;
}

bool loadEmitters(const std::filesystem::path& file, std::vector<FireEmitter>& out, std::string* error) {
    std::ifstream in(file);
    if (!in) {
        if (error) *error = "cannot open " + pathText(file);
        return false;
    }
    std::vector<FireEmitter> loaded;
    std::string line;
    int number = 0;
    while (std::getline(in, line)) {
        ++number;
        if (const size_t comment = line.find('#'); comment != std::string::npos) line.erase(comment);
        line = trim(line);
        if (line.empty()) continue;
        if (line == "[emitter]") {
            loaded.emplace_back();
            loaded.back().id = newEmitterId();
            continue;
        }
        const size_t equals = line.find('=');
        if (equals == std::string::npos || loaded.empty()) {
            LOG_WARN("fire", "{}:{}: expected '[emitter]' or 'key = value'", pathText(file), number);
            continue;
        }
        const std::string key = trim(line.substr(0, equals)), value = trim(line.substr(equals + 1));
        const auto& table = fields();
        const auto it = std::find_if(table.begin(), table.end(), [&](const Field& f) { return key == f.key; });
        if (it == table.end()) LOG_WARN("fire", "{}:{}: unknown key '{}'", pathText(file), number, key);
        else if (!it->read(loaded.back(), value)) LOG_WARN("fire", "{}:{}: bad value '{}' for '{}'", pathText(file), number, value, key);
    }
    for (FireEmitter& e : loaded) {
        sanitize(e);
        if (!e.path.empty() && e.path.is_relative()) e.path = (file.parent_path() / e.path).lexically_normal();
    }
    out = std::move(loaded);
    return true;
}

bool saveEmitters(const std::filesystem::path& file, const std::vector<FireEmitter>& emitters, std::string* error) {
    std::error_code ec;
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), ec);
    // Written beside the target and renamed, so a failed save never destroys the existing scene.
    std::filesystem::path temporary = file;
    temporary += ".tmp";
    {
        std::ofstream outFile(temporary, std::ios::trunc);
        outFile << "# Were Engine fire emitters\n";
        for (const FireEmitter& e : emitters) {
            outFile << "\n[emitter]\n";
            for (const Field& f : fields()) outFile << f.key << " = " << f.write(e) << "\n";
        }
        outFile.flush();
        if (!outFile) {
            if (error) *error = "cannot write " + pathText(temporary);
            std::filesystem::remove(temporary, ec);
            return false;
        }
    }
    std::filesystem::rename(temporary, file, ec);
    if (ec) {
        if (error) *error = "cannot replace " + pathText(file) + ": " + ec.message();
        std::filesystem::remove(temporary, ec);
        return false;
    }
    return true;
}

} // namespace fire
