#include "weather/weather_params.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace weather {

namespace {

constexpr const char* kFieldNames[WeatherParams::kFieldCount] = {
    "time_of_day", "sun_from_time", "sun_elevation", "sun_azimuth", "latitude", "sun_azimuth_offset",
    "year", "month", "day", "utc_offset", "longitude", "observer_elevation",
    "cloud_coverage", "cloud_density", "cloud_base", "cloud_top", "cloud_type", "convection", "erosion", "anvil",
    "cloud_scale", "cirrus", "clear_radius",
    "wind_speed", "wind_direction", "gustiness",
    "rain_intensity", "snow_intensity", "wetness_override", "puddle_amount", "drainage_intensity", "hydrology_time_scale",
    "turbidity", "fog_density", "fog_height", "sun_intensity", "auto_exposure", "exposure_compensation", "exposure_adaptation",
    "bortle", "skyglow_scale", "skyglow_temperature",
    "lightning_frequency", "transition_seconds", "audio_volume",
    "cloud_stretch", "cloud_band_direction", "cloud_undulation",
    "mid_coverage", "mid_base", "mid_top", "mid_type", "mid_density", "mid_stretch", "mid_undulation",
    "cirrus_base", "cirrus_thickness", "cirrus_stretch", "wind_aloft_speed", "wind_aloft_direction",
    "deck_edge",
};

size_t indexOf(const float WeatherParams::*member) {
    static const WeatherParams probe{};
    return static_cast<size_t>(&(probe.*member) - probe.fields());
}

} // namespace

const char* presetName(WeatherPreset preset) {
    switch (preset) {
    case WeatherPreset::Clear: return "Clear skies";
    case WeatherPreset::PartlyCloudy: return "Partly cloudy";
    case WeatherPreset::ToweringCumulus: return "Towering cumulus";
    case WeatherPreset::GoldenHourCumulonimbus: return "Golden-hour cumulonimbus";
    case WeatherPreset::Overcast: return "Overcast";
    case WeatherPreset::LightRain: return "Light rain";
    case WeatherPreset::HeavyRain: return "Heavy rain";
    case WeatherPreset::Thunderstorm: return "Thunderstorm";
    case WeatherPreset::Fog: return "Fog";
    case WeatherPreset::Snow: return "Snow";
    case WeatherPreset::TwilightDeck: return "Twilight deck (after sunset)";
    default: return "?";
    }
}

const char* presetId(WeatherPreset preset) {
    switch (preset) {
    case WeatherPreset::Clear: return "clear";
    case WeatherPreset::PartlyCloudy: return "partly_cloudy";
    case WeatherPreset::ToweringCumulus: return "towering_cumulus";
    case WeatherPreset::GoldenHourCumulonimbus: return "golden_hour_cumulonimbus";
    case WeatherPreset::Overcast: return "overcast";
    case WeatherPreset::LightRain: return "light_rain";
    case WeatherPreset::HeavyRain: return "heavy_rain";
    case WeatherPreset::Thunderstorm: return "thunderstorm";
    case WeatherPreset::Fog: return "fog";
    case WeatherPreset::Snow: return "snow";
    case WeatherPreset::TwilightDeck: return "twilight_deck";
    default: return "unknown";
    }
}

const char* fieldName(size_t index) { return index < WeatherParams::kFieldCount ? kFieldNames[index] : nullptr; }

bool fieldIsAngle(size_t index) {
    return index == indexOf(&WeatherParams::sunAzimuth) || index == indexOf(&WeatherParams::windDirection) ||
           index == indexOf(&WeatherParams::sunAzimuthOffset) || index == indexOf(&WeatherParams::cloudBandDirection) ||
           index == indexOf(&WeatherParams::windAloftDirection);
}

// Presets describe physical conditions only - cloud amount, type, density and altitude, rain and snow
// rates, aerosols (turbidity), mist (fog) - never colours or brightness: how the scene looks follows
// from the atmosphere and cloud model. Fog in the precipitation presets is the mist alone; falling rain
// and snow add their own extinction (rainExtinction / snowExtinction), so it is not counted twice.
WeatherParams presetParams(WeatherPreset preset) {
    WeatherParams p; // defaults: a pleasant afternoon with a few fair-weather cumulus
    switch (preset) {
    case WeatherPreset::Clear:
        p.cloudCoverage = 0.0f;
        p.cirrus = 0.05f;
        p.turbidity = 1.6f;
        p.windSpeed = 2.0f;
        break;
    case WeatherPreset::PartlyCloudy:
        p.cloudCoverage = 0.52f;
        p.cloudType = 0.45f;
        p.convection = 0.35f;
        p.cloudBase = 1300.0f;
        p.cloudTop = 3200.0f;
        p.cirrus = 0.2f;
        p.turbidity = 2.0f;
        break;
    case WeatherPreset::ToweringCumulus:
        p.timeOfDay = 16.0f;
        p.cloudCoverage = 0.48f;
        p.cloudType = 0.75f;
        p.convection = 0.85f;
        p.cloudBase = 1200.0f;
        p.cloudTop = 8000.0f;
        p.erosion = 0.55f;
        p.cloudScale = 1.3f;
        p.cloudDensity = 1.2f;
        p.cirrus = 0.05f;
        p.turbidity = 2.5f;
        p.windSpeed = 3.0f;
        break;
    case WeatherPreset::GoldenHourCumulonimbus:
        // The reference photographs: a wall of cumulonimbus towers rising to the tropopause,
        // lit by a sun a few degrees above the horizon, seen from under clear air with haze.
        // The low sun is set explicitly (not from the clock) so the preset looks the same at any
        // latitude; the warm colour comes only from the sunlight's path through the atmosphere.
        p.sunFromTime = 0.0f;
        p.timeOfDay = 19.3f;
        p.sunElevation = 3.0f;
        // 105 deg with north = +Z / east = -X (astronomy.h) is the world direction this preset was composed with
        // (255 deg in the pre-2026-11-23 mirrored convention): the sun low over the scene's -X side.
        p.sunAzimuth = 105.0f;
        p.cloudCoverage = 0.58f;
        p.cloudType = 1.0f;
        p.convection = 0.95f;
        p.cloudBase = 1100.0f;
        p.cloudTop = 11500.0f;
        p.erosion = 0.6f;
        p.anvil = 0.35f;
        p.cloudScale = 1.7f;
        p.cloudDensity = 1.35f;
        p.cirrus = 0.0f;
        p.clearRadius = 9.0f;
        p.windSpeed = 3.0f;
        p.gustiness = 0.3f;
        p.turbidity = 3.6f;
        p.fogDensity = 0.02f;
        p.fogHeight = 400.0f;
        break;
    case WeatherPreset::Overcast:
        p.cloudCoverage = 0.97f;
        p.cloudType = 0.12f;
        p.convection = 0.15f;
        p.cloudBase = 900.0f;
        p.cloudTop = 2600.0f;
        p.erosion = 0.3f;
        p.cloudDensity = 0.9f;
        p.cirrus = 0.0f;
        p.windSpeed = 5.0f;
        p.turbidity = 3.0f;
        p.fogDensity = 0.03f;
        p.fogHeight = 300.0f;
        break;
    case WeatherPreset::LightRain:
        p.cloudCoverage = 0.92f;
        p.cloudType = 0.2f;
        p.convection = 0.25f;
        p.cloudBase = 800.0f;
        p.cloudTop = 3000.0f;
        p.cloudDensity = 1.1f;
        p.cirrus = 0.0f;
        p.rainIntensity = 2.0f;
        p.windSpeed = 5.0f;
        p.turbidity = 4.0f;
        p.fogDensity = 0.05f; // mist only: the rain's own extinction (~0.6 /km) comes from rainIntensity
        p.fogHeight = 300.0f;
        break;
    case WeatherPreset::HeavyRain:
        p.cloudCoverage = 1.0f;
        p.cloudType = 0.35f;
        p.convection = 0.4f;
        p.cloudBase = 600.0f;
        p.cloudTop = 5000.0f;
        p.cloudDensity = 1.5f;
        p.cirrus = 0.0f;
        p.rainIntensity = 16.0f;
        p.windSpeed = 8.0f;
        p.gustiness = 0.6f;
        p.turbidity = 5.0f;
        p.fogDensity = 0.08f; // mist; the rain itself adds ~2.1 /km (visibility ~1.6 km together)
        p.fogHeight = 250.0f;
        break;
    case WeatherPreset::Thunderstorm:
        p.cloudCoverage = 1.0f;
        p.cloudType = 1.0f;
        p.convection = 0.9f;
        p.cloudBase = 700.0f;
        p.cloudTop = 12000.0f;
        p.anvil = 0.6f;
        p.cloudDensity = 2.0f;
        p.cirrus = 0.0f;
        p.rainIntensity = 35.0f;
        p.windSpeed = 12.0f;
        p.gustiness = 0.85f;
        p.turbidity = 5.0f;
        p.fogDensity = 0.1f; // mist; the rain itself adds ~3.4 /km
        p.fogHeight = 250.0f;
        p.lightningFrequency = 4.0f;
        p.transitionSeconds = 30.0f;
        break;
    case WeatherPreset::Fog:
        p.timeOfDay = 8.0f;
        p.cloudCoverage = 0.85f;
        p.cloudType = 0.05f;
        p.convection = 0.05f;
        p.cloudBase = 500.0f;
        p.cloudTop = 1400.0f;
        p.cloudDensity = 0.6f;
        p.cirrus = 0.0f;
        p.windSpeed = 1.0f;
        p.gustiness = 0.1f;
        p.turbidity = 6.0f;
        p.fogDensity = 6.0f; // ~650 m visibility
        p.fogHeight = 80.0f;
        p.wetnessOverride = 0.35f;
        break;
    case WeatherPreset::Snow:
        p.timeOfDay = 12.0f;
        p.cloudCoverage = 0.95f;
        p.cloudType = 0.15f;
        p.convection = 0.2f;
        p.cloudBase = 700.0f;
        p.cloudTop = 2800.0f;
        p.cloudDensity = 1.0f;
        p.cirrus = 0.0f;
        p.snowIntensity = 0.7f;
        p.windSpeed = 3.0f;
        p.turbidity = 3.0f;
        p.fogDensity = 0.1f; // the falling snow itself adds ~4 /km
        p.fogHeight = 300.0f;
        break;
    case WeatherPreset::TwilightDeck:
        // The reference photographs (references/, 2026-12-02): a few minutes after sunset, broad bands of
        // stratocumulus under a thinner altocumulus layer, lit from below by the sun under the horizon.
        // Physical conditions only: sun 1 deg below the horizon, decks at 1.7-2.9 km and 3.6-4.3 km. (At -2.5 deg
        // every deck within ~130 km is in the Earth's shadow: the photographs' lit undersides reach 40 deg.)
        p.sunFromTime = 0.0f;
        p.sunElevation = -1.0f; // geometric; ~5 min after sunset at mid latitudes in late autumn
        p.sunAzimuth = 255.0f;
        p.timeOfDay = 17.2f;
        p.cloudCoverage = 0.72f;
        p.cloudDensity = 1.0f;
        p.cloudBase = 1700.0f;
        p.cloudTop = 2900.0f;
        p.cloudType = 0.28f;
        p.convection = 0.15f;
        p.erosion = 0.45f;
        p.cloudScale = 1.4f;
        p.cloudStretch = 3.5f;
        p.cloudBandDirection = 345.0f;
        p.cloudUndulation = 260.0f;
        p.midCoverage = 0.45f;
        p.midBase = 3600.0f;
        p.midTop = 4300.0f;
        p.midType = 0.27f;
        p.midDensity = 0.55f;
        p.midStretch = 4.0f;
        p.midUndulation = 180.0f;
        p.cirrus = 0.0f; // none visible in the photographs (a cirrus would still be white at this sun: lit from 7.5 km)
        p.cirrusBase = 8000.0f;
        p.windSpeed = 4.0f;
        p.windAloftSpeed = 14.0f;
        p.windAloftDirection = 80.0f;
        p.turbidity = 2.2f;
        p.fogDensity = 0.0f;
        p.deckEdge = 35.0f; // the sheet ends towards the sunset: the glowing horizon band of the photographs
        break;
    default: break;
    }
    return p;
}

WeatherParams blend(const WeatherParams& a, const WeatherParams& b, float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    WeatherParams out;
    const size_t timeIndex = indexOf(&WeatherParams::timeOfDay);
    for (size_t i = 0; i < WeatherParams::kFieldCount; ++i) {
        const float x = a.fields()[i];
        const float y = b.fields()[i];
        float d = y - x;
        if (fieldIsAngle(i)) d = std::remainder(d, 360.0f);
        else if (i == timeIndex) d = std::remainder(d, 24.0f);
        float v = x + d * t;
        if (fieldIsAngle(i)) v = std::fmod(v + 720.0f, 360.0f);
        else if (i == timeIndex) v = std::fmod(v + 48.0f, 24.0f);
        out.fields()[i] = v;
    }
    return out;
}

bool saveParams(const WeatherParams& params, const std::filesystem::path& file, const std::string& comment) {
    std::error_code ec;
    if (file.has_parent_path()) std::filesystem::create_directories(file.parent_path(), ec);
    std::ofstream out(file);
    if (!out) return false;
    out << "# Were Engine weather preset\n";
    if (!comment.empty()) out << "# " << comment << "\n";
    for (size_t i = 0; i < WeatherParams::kFieldCount; ++i) out << kFieldNames[i] << " = " << params.fields()[i] << "\n";
    return static_cast<bool>(out);
}

bool loadParams(const std::filesystem::path& file, WeatherParams& inOut, std::string* error) {
    std::ifstream in(file);
    if (!in) {
        if (error) *error = "cannot open " + file.string();
        return false;
    }
    std::string line;
    int lineNumber = 0;
    while (std::getline(in, line)) {
        ++lineNumber;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        auto trim = [](std::string s) {
            const size_t b = s.find_first_not_of(" \t\r");
            const size_t e = s.find_last_not_of(" \t\r");
            return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
        };
        const std::string key = trim(line.substr(0, eq));
        const std::string value = trim(line.substr(eq + 1));
        for (size_t i = 0; i < WeatherParams::kFieldCount; ++i) {
            if (key != kFieldNames[i]) continue;
            char* end = nullptr;
            const float v = std::strtof(value.c_str(), &end);
            if (end == value.c_str() || !std::isfinite(v)) {
                if (error) *error = "line " + std::to_string(lineNumber) + ": bad value for " + key;
                return false;
            }
            inOut.fields()[i] = v;
        }
    }
    return true;
}

} // namespace weather
