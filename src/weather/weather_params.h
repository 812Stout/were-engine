// Weather state: every quantity the atmosphere, cloud, precipitation, hydrology and audio systems
// read, as one interpolatable value type, plus the named presets.
//
// Units: altitudes in real metres above the scene's ground plane, wind in m/s, rain in mm/h,
// fog density as an extinction coefficient in 1/km at the ground. All fields are plain floats so
// that a transition can blend any two states field by field (WeatherSystem).
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace weather {

enum class WeatherPreset : uint32_t {
    Clear,
    PartlyCloudy,
    ToweringCumulus,
    GoldenHourCumulonimbus, // showcase preset (reference photographs)
    Overcast,
    LightRain,
    HeavyRain,
    Thunderstorm,
    Fog,
    Snow,
    TwilightDeck, // reference photographs (2026-12-02): stratocumulus / altocumulus bands after sunset
    Count
};
const char* presetName(WeatherPreset preset);
// Stable identifier used in preset files ("golden_hour_cumulonimbus").
const char* presetId(WeatherPreset preset);

struct WeatherParams {
    // --- sun / time --------------------------------------------------------------------------
    float timeOfDay = 14.0f;        // hours, 0..24 (drives the sun when sunFromTime > 0.5)
    float sunFromTime = 1.0f;       // 1 = sun position from time of day + latitude, 0 = elevation/azimuth below
    float sunElevation = 45.0f;     // degrees above the horizon (manual mode)
    float sunAzimuth = 210.0f;      // degrees clockwise from +Z ("north") towards +X
    float latitude = 45.0f;         // degrees, for the time-of-day sun path
    float sunAzimuthOffset = 0.0f;  // degrees: rotates the whole sky (sun, moon, stars) about +Y (aligns a scene's north)
    // Absolute time and place (astronomy.h). timeOfDay is the local clock; UTC = timeOfDay - utcOffset.
    float year = 2026.0f;
    float month = 3.0f;
    float day = 20.0f;              // day of the month (the clock carries the fraction)
    float utcOffset = 0.0f;         // hours of the local clock ahead of UTC
    float longitude = 0.0f;         // degrees, east positive
    float observerElevation = 0.0f; // metres above sea level (thinner air above the site)

    // --- clouds ------------------------------------------------------------------------------
    float cloudCoverage = 0.3f;     // 0..1 share of the sky with cloud
    float cloudDensity = 1.0f;      // extinction multiplier (1 = ~0.05 /m in cloud cores)
    float cloudBase = 1500.0f;      // m
    float cloudTop = 4500.0f;       // m: tallest towers reach this altitude
    float cloudType = 0.5f;         // 0 stratiform layer .. 0.5 cumulus .. 1 cumulonimbus
    float convection = 0.5f;        // 0..1 vertical development: towers, cauliflower tops
    float erosion = 0.5f;           // 0..1 detail-noise erosion of the edges
    float anvil = 0.0f;             // 0..1 spreading of the tallest towers at the top
    float cloudScale = 1.0f;        // horizontal size of the cloud cells (1 = ~3 km cells)
    float cirrus = 0.1f;            // 0..1 thin high ice cloud layer at ~9 km
    // Composition control (not physics): clouds thin out within this distance of the observer, so
    // distant towers are seen from clear air as in a photograph. 0 = off.
    float clearRadius = 0.0f;       // km

    // --- wind --------------------------------------------------------------------------------
    float windSpeed = 4.0f;         // m/s at the ground (clouds move ~3x faster aloft)
    float windDirection = 60.0f;    // degrees, direction the wind blows TOWARDS (clockwise from +Z)
    float gustiness = 0.4f;         // 0..1

    // --- precipitation and surfaces -----------------------------------------------------------
    float rainIntensity = 0.0f;     // mm/h (light 1-2, moderate 4, heavy 10-25, cloudburst 50+)
    float snowIntensity = 0.0f;     // 0..1 (water equivalent ~2 mm/h at 1)
    float wetnessOverride = -1.0f;  // < 0 = simulated; 0..1 forces the surface wetness
    float puddleAmount = 1.0f;      // multiplier on standing water depth (0 = none)
    float drainageIntensity = 1.0f; // multiplier on drain capacity
    float hydrologyTimeScale = 30.0f; // simulated seconds per real second (puddles in minutes, not hours)

    // --- atmosphere ---------------------------------------------------------------------------
    float turbidity = 2.0f;         // 1 = very clean air .. 10 = heavy haze (aerosol amount)
    float fogDensity = 0.0f;        // ground fog extinction, 1/km (visibility ~ 3.9 / density km)
    float fogHeight = 60.0f;        // m: fog density e-folding height
    float sunIntensity = 1.0f;      // multiplier on the solar constant (artistic; 1 = physical)
    float autoExposure = 1.0f;      // 1 = exposure follows the scene illuminance like a camera
    float exposureCompensation = 0.0f; // EV added on top
    // Artistic exposure control, kept apart from the physics: the share of a change in scene
    // illuminance (log2) that auto exposure compensates. 0 = fixed exposure (a storm is as dark as
    // physics makes it), 1 = a camera meter that cancels it. Below 1 heavy cloud cover stays darker
    // than a clear day, as the eye perceives it.
    float exposureAdaptation = 0.35f;

    // --- night sky -----------------------------------------------------------------------------
    // Bortle class (1 pristine .. 9 inner city): a user-facing handle on the artificial zenith sky
    // brightness (mag/arcsec^2), which is what the renderer uses - as an upward light source scattered
    // by the actual air, so haze, fog and rain change the glow and cloud bases reflect it.
    float bortle = 4.0f;
    float skyglowScale = 1.0f;          // multiplier on the artificial brightness of that class
    float skyglowTemperature = 3200.0f; // K: ~2000 sodium, 3000-4000 LED street lighting

    // --- storm --------------------------------------------------------------------------------
    float lightningFrequency = 0.0f; // strikes per minute
    float transitionSeconds = 20.0f;
    float audioVolume = 1.0f;

    // --- cloud layers (atmosphere overhaul 2026-12-02) -----------------------------------------
    // The primary layer is cloudCoverage .. cloudScale above. Bands: stratiform and altocumulus decks
    // are elongated along an axis (rolls / bands / streets) and their bases undulate.
    float cloudStretch = 1.5f;       // primary layer: elongation along the band axis (1 = isotropic)
    float cloudBandDirection = 150.0f; // degrees clockwise from +Z: the axis the bands run along
    float cloudUndulation = 120.0f;  // m: depth of the rolls of the primary layer's base / top
    float midCoverage = 0.0f;        // mid-level layer (altostratus 0 .. altocumulus 0.3 .. castellanus 0.5)
    float midBase = 3800.0f;         // m
    float midTop = 4600.0f;          // m
    float midType = 0.3f;
    float midDensity = 0.6f;         // extinction multiplier (thinner droplets / lower water content than low clouds)
    float midStretch = 2.5f;
    float midUndulation = 150.0f;    // m
    float cirrusBase = 8500.0f;      // m: the ice layer (coverage = cirrus above)
    float cirrusThickness = 1200.0f; // m
    float cirrusStretch = 5.0f;      // fibrous elongation along the band axis
    float windAloftSpeed = 12.0f;    // m/s at 5 km (clouds drift with the wind at their own altitude)
    float windAloftDirection = 75.0f; // degrees, direction the wind aloft blows TOWARDS
    // Large-scale distribution: the water-cloud layers end this far from the observer towards the sun's (key
    // light's) azimuth (the trailing edge of a front / a stratocumulus sheet). 0 = they continue.
    float deckEdge = 0.0f;           // km

    // Iteration helpers: every field is a float, in declaration order.
    static constexpr size_t kFieldCount = 61;
    float* fields() { return &timeOfDay; }
    const float* fields() const { return &timeOfDay; }
};
static_assert(sizeof(WeatherParams) == WeatherParams::kFieldCount * sizeof(float), "WeatherParams must stay all-float");

// Name of field i (for preset files), nullptr past the end.
const char* fieldName(size_t index);
// Whether field i is an angle in degrees (blends along the shorter arc).
bool fieldIsAngle(size_t index);

WeatherParams presetParams(WeatherPreset preset);

// Linear blend a -> b at t (angles along the shorter arc, time of day across midnight).
WeatherParams blend(const WeatherParams& a, const WeatherParams& b, float t);

// "name = value" text files; unknown keys are ignored, missing keys keep 'base'.
bool saveParams(const WeatherParams& params, const std::filesystem::path& file, const std::string& comment = {});
bool loadParams(const std::filesystem::path& file, WeatherParams& inOut, std::string* error = nullptr);

} // namespace weather
