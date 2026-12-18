// Weather simulation front end: the current weather state, transitions between states, the sun,
// lightning, wind-driven cloud motion, exposure, and the surface hydrology. Produces one
// WeatherFrame per rendered frame for the renderer and the audio.
//
// Transitions blend every parameter from the state at the moment the transition began to the
// target over 'transitionSeconds', with physically ordered lags so that a change of weather reads
// as weather and not as a cross-fade:
//   - clouds build first (coverage / development lead), precipitation follows once the cloud
//     deck is there, and rain stops before the clouds clear;
//   - fog and haze change slowest; the sun path is blended along the shorter arc.
// Surface wetness is never blended: it is the hydrology's response to the rain over time.
#pragma once

#include "weather/astronomy.h"
#include "weather/cloud_optics.h"
#include "weather/hydrology.h"
#include "weather/weather_params.h"

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace weather {

struct LightningStrike {
    double time = 0.0;         // seconds (WeatherSystem clock) of the flash
    glm::vec3 position{0.0f};  // metres relative to the camera's ground point; y = altitude of the channel top
    float distance = 0.0f;     // metres from the listener (horizontal)
    float intensity = 1.0f;    // 0.3 .. 1.5
    bool cloudToGround = true;
    bool thunderPlayed = false;
};

// Lighting the GPU measured from what it actually rendered (WeatherRenderer reads it back a few
// frames later): the sky light from the procedural sky cube (clouds included), the sun's visibility
// through the real cloud field, the statistics of that field. Replaces the CPU estimates of the
// same quantities in exposure, surface drying and the UI as soon as it is available.
struct GpuLightingFeedback {
    bool valid = false;
    glm::vec3 skyIrradiance{0.0f};   // horizontal irradiance from the sky hemisphere (renderer units)
    glm::vec3 averageRadiance{0.0f}; // 4 pi average radiance (sky + ground)
    float localSunVisibility = 1.0f; // cloud transmittance of the sun's beam at the camera
    float regionalSunVisibility = 1.0f; // statistical (far field) beam transmittance below the deck
    float tauMean = 0.0f;            // area-mean vertical optical depth of the cloud layer
    float cover = 0.0f;              // measured cloud fraction (largest over the layer's altitudes)
    float midLayerSunVisibility = 1.0f; // statistical beam transmittance from the middle of the layer (sunlit cloud faces)
    // Log-average luminance of the final HDR frame (renderer units, before exposure), < 0 = not measured:
    // the camera's own meter - it sees artificial light, moonlight, everything in view.
    float sceneLogLuminance = -1.0f;
};

// One cloud layer as the renderer draws it (shaders: CloudLayerData in weather_common.glsl). Layers are
// sorted by altitude and never overlap. Built from WeatherParams by WeatherSystem: the primary layer (the
// cloud* parameters), the mid-level layer (mid*) and the cirrus ice layer (cirrus*).
struct CloudLayerDesc {
    float base = 0.0f, top = 0.0f;   // m
    float coverage = 0.0f;           // 0..1
    float extinction = 0.0f;         // 1/m at density 1 (density multiplier applied)
    float type = 0.0f, convection = 0.0f, erosion = 0.5f, anvil = 0.0f;
    glm::vec2 offset{0.0f};          // wind drift of this layer's air mass (m)
    float evolution = 0.0f;
    float scale = 1.0f;              // horizontal size of the cells / bands
    glm::vec2 bandAxis{0.0f, 1.0f};  // world XZ direction the bands run along (unit)
    float stretch = 1.0f;            // elongation along bandAxis
    float undulation = 0.0f;         // m: depth of the base / top rolls
    bool ice = false;
    float shear = 0.0f;              // m of horizontal drift of a column's upper parts per m of height
    glm::vec2 shearDirection{1.0f, 0.0f};
    float dropletDiameter = 16.0f;   // um (phase function of water droplets)
    float detailScale = 450.0f;      // m: period of the detail erosion noise
};
constexpr int kMaxCloudLayers = 4;   // shaders: kMaxCloudLayers
constexpr float kCloudExtinction = 0.06f;  // 1/m in the core of a low water cloud at density 1 (LWC ~0.4 g/m^3, r_eff ~10 um)
constexpr float kIceExtinction = 0.0012f;  // 1/m in a cirrus at density 1 (IWC ~0.02 g/m^3, r_eff ~30 um)

// Horizontal wind (m/s, world XZ) at altitude h: the ground wind blending into the wind aloft (at 5 km)
// with height, stronger still towards the tropopause.
glm::vec2 windAtAltitude(const WeatherParams& p, float h);

// Everything the GPU passes and the audio need for one frame.
struct WeatherFrame {
    WeatherParams params;      // the blended state
    glm::vec3 sunDirection{0.0f, 1.0f, 0.0f};
    float sunElevation = 45.0f;
    glm::vec3 sunIrradiance{0.0f};   // at the ground, after the air, mist and precipitation (before clouds)
    glm::vec3 skyIrradiance{0.0f};   // horizontal clear-sky irradiance (no clouds)
    glm::vec3 skyZenith{0.0f};       // clear-sky radiance at the zenith
    glm::vec3 sunAtClouds{0.0f};     // sun irradiance at 3 km altitude (where cumulus faces are lit)
    glm::vec3 sunAboveClouds{0.0f};  // sun irradiance (normal incidence) at the top of the cloud layer
    glm::vec3 skyAboveClouds{0.0f};  // clear-sky irradiance falling onto the top of the cloud layer
    glm::vec2 cloudOffset{0.0f};     // metres the primary layer has been carried by the wind
    std::array<CloudLayerDesc, kMaxCloudLayers> cloudLayers{}; // sorted by altitude
    int cloudLayerCount = 0;
    float cloudEvolution = 0.0f;     // slowly increasing "time" that reshapes the clouds
    glm::vec2 windVector{0.0f};      // m/s at the ground, XZ
    float gust = 0.0f;               // current gust factor (0..1)
    float exposureEv = 0.0f;         // auto exposure (EV to add) incl. compensation
    float meteredIlluminance = 0.0f; // luminance of the exposure meter's key (renderer units)
    float lightningFlash = 0.0f;     // current flash brightness (decays over ~0.2 s, flickers)
    glm::vec3 lightningPosition{0.0f};
    float rainIntensity = 0.0f;      // mm/h, as falling now (lags the cloud change)
    float snowIntensity = 0.0f;
    float rainExtinction = 0.0f;     // 1/m, falling rain (rainExtinction(), below the cloud base)
    float snowExtinction = 0.0f;     // 1/m, falling snow
    float groundExtinction = 0.0f;   // 1/m, total extinction of the air at the ground (green), for the UI
    // Share of the sun's direct beam blocked by clouds over the region (1 - beam transmittance;
    // measured by the GPU once available, else estimated from the parameters).
    float overcast = 0.0f;
    float directTransmittance = 1.0f; // beam transmittance at the camera (1 - overcast locally)
    // Diffuse (two-stream) transmittance of one cloud column of the layer: ~0.3 under a stratus
    // deck, ~0.04 under a cumulonimbus.
    float deckTransmittance = 1.0f;
    CloudLayerEstimate cloudStats;   // statistics of the layer (measured cover / tau when valid)
    glm::vec3 diffuseIrradiance{0.0f}; // horizontal irradiance from the sky hemisphere (with clouds)
    glm::vec3 groundIrradiance{0.0f};  // total horizontal irradiance at the ground (sun + sky)
    bool gpuMeasured = false;        // the lighting values above come from GpuLightingFeedback

    // --- astronomy (astronomy.h) -------------------------------------------------------------------
    astro::SkyState sky;             // the full ephemeris for this instant and observer
    double julianDayUt = 0.0;
    glm::vec3 moonDirection{0.0f, -1.0f, 0.0f}; // apparent, topocentric, world frame
    float moonAngularRadius = 0.0045f;           // radians
    float moonElevation = -90.0f;                // degrees (apparent)
    glm::vec3 moonIrradiance{0.0f};   // illuminance from the Moon outside the atmosphere (renderer units, colour)
    glm::vec3 moonAtGround{0.0f};     // ... after the air, mist and precipitation (normal incidence)
    glm::vec3 moonAboveClouds{0.0f};  // ... at the top of the cloud layer
    glm::vec3 moonSkyAboveClouds{0.0f}; // moonlit clear sky falling onto the cloud layer
    glm::vec3 sunFromMoon{0.0f, 1.0f, 0.0f};
    glm::vec3 moonAxisX{1, 0, 0}, moonAxisY{0, 1, 0}, moonAxisZ{0, 0, 1};
    float moonDiscNormalisation = 0.0f; // 1 / integral of the Lommel-Seeliger shape over the disc (sr^-1)
    float earthshineRadiance = 0.0f;    // radiance scale of the earthlit side (units, before albedo / transmittance)
    glm::mat3 j2000ToWorld{1.0f};       // catalogue (J2000 equatorial) directions -> world
    // Scene key light: the celestial light whose direct illuminance on the ground is larger (0 sun,
    // 1 moon). It casts the shadows (shadow maps, ray-traced shadows, the path tracer's light sampling,
    // the cloud shadow map); the other one lights the scene unshadowed. Cloud march weights: each light
    // gets the explicit cone march with this weight (blended with the statistical estimate), < 0 = off
    // (its light at the clouds is below 1e-4 of the other's).
    int keyLight = 0;
    glm::vec3 keyLightDirection{0.0f, 1.0f, 0.0f};
    glm::vec3 keyLightIrradiance{0.0f};    // at the ground, normal incidence
    float keyLightAngularRadius = 0.0047f;
    glm::vec3 secondLightDirection{0.0f, -1.0f, 0.0f};
    glm::vec3 secondLightIrradiance{0.0f};
    float sunMarchWeight = 1.0f, moonMarchWeight = -1.0f;

    // --- night sky ---------------------------------------------------------------------------------
    float airglowZenithRadiance = 0.0f;   // renderer units (natural airglow at the zenith, outside the air)
    float artificialZenithRadiance = 0.0f; // target artificial zenith brightness of the Bortle class (reference air)
    float artificialSourceRadiance = 0.0f; // L0 of the upward artificial light field (units), see skyglow model
    glm::vec3 skyglowColour{1.0f};
    float artificialZenithMagnitude = 99.0f; // mag/arcsec^2 (for the UI)
    double time = 0.0;               // seconds since start
    float transitionProgress = 1.0f;
    bool transitioning = false;
};

class WeatherSystem {
public:
    WeatherSystem();

    // Immediate change (no transition).
    void setParams(const WeatherParams& params);
    // Blends to 'target' over target.transitionSeconds (0 = immediate).
    void transitionTo(const WeatherParams& target);
    void transitionToPreset(WeatherPreset preset);
    WeatherPreset lastPreset() const { return m_lastPreset; }

    // Edits from the developer UI go to the target and apply immediately.
    WeatherParams& editableTarget() { return m_target; }
    void applyEdits() { m_current = m_start = m_target; m_progress = 1.0f; }

    void update(float dt);
    const WeatherFrame& frame() const { return m_frame; }
    const WeatherParams& current() const { return m_current; }
    const WeatherParams& target() const { return m_target; }

    // Time of day flow (hours per real second; 0 = frozen).
    void setTimeFlow(float hoursPerSecond) { m_timeFlow = hoursPerSecond; }
    float timeFlow() const { return m_timeFlow; }

    // Lightning: strikes that happened (oldest first), for thunder scheduling. The audio marks
    // thunderPlayed; strikes older than 60 s are dropped.
    std::vector<LightningStrike>& strikes() { return m_strikes; }
    void triggerLightning(float distanceMetres = -1.0f);

    HydrologyWorker& hydrology() { return m_hydrology; }
    const HydrologyWorker& hydrology() const { return m_hydrology; }

    bool enabled() const { return m_enabled; }
    void setEnabled(bool enabled) { m_enabled = enabled; }

    // Deterministic mode for captures / tests: fixed seed and frozen evolution.
    void setDeterministic(uint32_t seed);
    // Time flow advances the calendar too (midnight carries into the next day).

    // Lighting measured by the GPU (latest readback); invalid feedback reverts to the estimates.
    void setGpuLighting(const GpuLightingFeedback& feedback) { m_gpu = feedback; }

private:
    void computeFrame(float dt);

    WeatherParams m_start, m_current, m_target;
    WeatherPreset m_lastPreset = WeatherPreset::PartlyCloudy;
    float m_progress = 1.0f;
    float m_timeFlow = 0.0f;
    double m_time = 0.0;
    glm::vec2 m_cloudOffset{0.0f};
    std::array<glm::vec2, 3> m_layerOffsets{}; // primary, mid-level, cirrus
    float m_evolution = 0.0f;
    float m_gust = 0.0f, m_gustTarget = 0.0f;
    double m_nextGust = 0.0;
    float m_exposure = 0.0f;
    bool m_haveExposure = false;
    double m_nextStrike = 0.0;
    float m_flash = 0.0f;
    std::vector<LightningStrike> m_strikes;
    std::mt19937 m_rng{7u};
    HydrologyWorker m_hydrology;
    // Atmosphere integrals are cached: recomputed only when the sun or the air changes.
    glm::vec3 m_cacheKey{-1000.0f};
    glm::vec3 m_cachedSun{0.0f}, m_cachedSky{0.0f}, m_cachedZenith{0.0f}, m_cachedSunAloft{0.0f};
    glm::vec4 m_topCacheKey{-1000.0f};
    glm::vec4 m_moonCacheKey{-1000.0f};
    glm::vec3 m_cachedMoonSkyTop{0.0f};
    glm::vec3 m_cachedMoonGround{0.0f}, m_cachedMoonTop{0.0f}, m_cachedMoon3km{0.0f}, m_cachedMoonSkyGround{0.0f};
    glm::vec3 m_cachedSunTop{0.0f}, m_cachedSkyTop{0.0f};
    GpuLightingFeedback m_gpu;
    WeatherFrame m_frame;
    bool m_enabled = true;
};

// Cloud base and top as the renderer uses them (top >= base + 200 m).
glm::vec2 cloudLayer(const WeatherParams& p);

} // namespace weather
