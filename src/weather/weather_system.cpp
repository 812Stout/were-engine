#include "weather/weather_system.h"

#include "weather/atmosphere_model.h"

#include <algorithm>
#include <cmath>

namespace weather {

namespace {

constexpr float kPi = 3.14159265358979f;

float smooth(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Lagged progress: the share of a transition a parameter has completed when the transition as a
// whole is at t. 'lead' > 0 moves early, < 0 late.
float lagged(float t, float lead) {
    if (lead >= 0.0f) return smooth(t * (1.0f + lead));
    return smooth((t + lead) / (1.0f + lead));
}

} // namespace

glm::vec2 cloudLayer(const WeatherParams& p) {
    const float base = std::clamp(p.cloudBase, 150.0f, 8000.0f);
    const float top = std::clamp(p.cloudTop, base + 200.0f, 16000.0f);
    return {base, top};
}

glm::vec2 windAtAltitude(const WeatherParams& p, float h) {
    const auto vec = [](float speed, float directionDeg) {
        const float r = directionDeg * kPi / 180.0f;
        return glm::vec2(std::sin(r), std::cos(r)) * speed;
    };
    const glm::vec2 ground = vec(std::max(p.windSpeed, 0.0f), p.windDirection);
    const glm::vec2 aloft = vec(std::max(p.windAloftSpeed, 0.0f), p.windAloftDirection);
    if (h <= 5000.0f) {
        const float s = std::pow(std::clamp(h / 5000.0f, 0.0f, 1.0f), 0.6f); // boundary layer: fast change near the ground
        return ground + (aloft - ground) * s;
    }
    return aloft * (1.0f + 0.35f * std::min((h - 5000.0f) / 5000.0f, 1.0f));
}

WeatherSystem::WeatherSystem() {
    m_current = m_start = m_target = presetParams(m_lastPreset);
    computeFrame(0.0f);
}

void WeatherSystem::setParams(const WeatherParams& params) {
    m_current = m_start = m_target = params;
    m_progress = 1.0f;
}

void WeatherSystem::transitionTo(const WeatherParams& target) {
    m_start = m_current;
    m_target = target;
    m_progress = target.transitionSeconds <= 0.0f ? 1.0f : 0.0f;
    if (m_progress >= 1.0f) m_current = m_target;
}

void WeatherSystem::transitionToPreset(WeatherPreset preset) {
    m_lastPreset = preset;
    WeatherParams p = presetParams(preset);
    // Keep the user's clock and sun-path settings when the preset follows the clock.
    if (p.sunFromTime > 0.5f && m_current.sunFromTime > 0.5f) {
        p.timeOfDay = m_current.timeOfDay;
        p.latitude = m_current.latitude;
        p.sunAzimuthOffset = m_current.sunAzimuthOffset;
    }
    p.audioVolume = m_current.audioVolume;
    // Place, date and light pollution are not weather: a preset keeps them.
    p.year = m_current.year;
    p.month = m_current.month;
    p.day = m_current.day;
    p.utcOffset = m_current.utcOffset;
    p.longitude = m_current.longitude;
    p.latitude = m_current.latitude;
    p.observerElevation = m_current.observerElevation;
    p.bortle = m_current.bortle;
    p.skyglowScale = m_current.skyglowScale;
    p.skyglowTemperature = m_current.skyglowTemperature;
    p.exposureAdaptation = m_current.exposureAdaptation;
    transitionTo(p);
}

void WeatherSystem::setDeterministic(uint32_t seed) {
    m_rng.seed(seed);
    m_time = 0.0;
    m_cloudOffset = glm::vec2(0.0f);
    m_layerOffsets = {};
    m_evolution = 0.0f;
    m_strikes.clear();
    m_nextStrike = 1e30;
    m_flash = 0.0f;
    m_gust = m_gustTarget = 0.0f;
}

void WeatherSystem::triggerLightning(float distanceMetres) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    LightningStrike s;
    s.time = m_time;
    const float distance = distanceMetres > 0.0f ? distanceMetres : 600.0f + std::pow(u(m_rng), 0.7f) * 9000.0f;
    const float angle = u(m_rng) * 2.0f * kPi;
    s.distance = distance;
    s.position = glm::vec3(std::sin(angle) * distance, cloudLayer(m_current).x + 500.0f, std::cos(angle) * distance);
    s.intensity = 0.4f + u(m_rng) * 1.0f;
    s.cloudToGround = u(m_rng) < 0.35f;
    m_strikes.push_back(s);
    m_flash = std::max(m_flash, s.intensity * std::clamp(3000.0f / (distance + 500.0f), 0.15f, 1.0f));
}

void WeatherSystem::update(float dt) {
    dt = std::clamp(dt, 0.0f, 0.25f);
    m_time += dt;
    if (m_progress < 1.0f) {
        const float duration = std::max(m_target.transitionSeconds, 0.01f);
        m_progress = std::min(1.0f, m_progress + dt / duration);
        const float t = m_progress;
        WeatherParams p = blend(m_start, m_target, smooth(t));
        // Physically ordered lags (see header).
        const bool rainStarting = m_target.rainIntensity + m_target.snowIntensity > m_start.rainIntensity + m_start.snowIntensity;
        const bool cloudsBuilding = m_target.cloudCoverage > m_start.cloudCoverage;
        const auto lerpField = [&](float WeatherParams::*field, float lead) {
            p.*field = m_start.*field + (m_target.*field - m_start.*field) * lagged(t, lead);
        };
        lerpField(&WeatherParams::cloudCoverage, cloudsBuilding ? 0.6f : -0.35f);
        lerpField(&WeatherParams::convection, cloudsBuilding ? 0.4f : -0.2f);
        lerpField(&WeatherParams::cloudDensity, cloudsBuilding ? 0.4f : -0.3f);
        lerpField(&WeatherParams::rainIntensity, rainStarting ? -0.45f : 0.5f);
        lerpField(&WeatherParams::snowIntensity, rainStarting ? -0.45f : 0.5f);
        lerpField(&WeatherParams::lightningFrequency, rainStarting ? -0.5f : 0.6f);
        lerpField(&WeatherParams::fogDensity, -0.2f);
        lerpField(&WeatherParams::turbidity, -0.1f);
        m_current = p;
    } else {
        m_current = m_target;
    }
    if (m_timeFlow != 0.0f) {
        // The calendar follows the clock: the date is renormalised through the Julian day, so the Moon's
        // phase and the stars advance with accelerated time (no accumulated angles, no drift).
        double hours = static_cast<double>(m_current.timeOfDay) + static_cast<double>(m_timeFlow) * dt;
        const double days = std::floor(hours / 24.0);
        hours -= days * 24.0;
        if (days != 0.0) {
            int y, mo;
            double d;
            astro::calendarDate(astro::julianDay(static_cast<int>(m_current.year), static_cast<int>(m_current.month),
                                                 std::floor(m_current.day) + days),
                                y, mo, d);
            for (WeatherParams* w : {&m_current, &m_target, &m_start}) {
                w->year = static_cast<float>(y);
                w->month = static_cast<float>(mo);
                w->day = static_cast<float>(std::floor(d + 1e-6));
            }
        }
        m_current.timeOfDay = static_cast<float>(hours);
        m_target.timeOfDay = m_start.timeOfDay = m_current.timeOfDay;
    }
    computeFrame(dt);
}

void WeatherSystem::computeFrame(float dt) {
    const WeatherParams& p = m_current;
    WeatherFrame& f = m_frame;
    f.params = p;
    f.time = m_time;
    f.transitionProgress = m_progress;
    f.transitioning = m_progress < 1.0f;

    // Sun and Moon from the ephemeris for the absolute time and place (astronomy.h). In manual sun mode
    // the sun takes its elevation / azimuth from the parameters; the Moon and the stars always follow
    // the clock.
    const double utcHours = static_cast<double>(p.timeOfDay) - static_cast<double>(p.utcOffset);
    f.julianDayUt = astro::julianDay(static_cast<int>(std::lround(p.year)), std::clamp(static_cast<int>(std::lround(p.month)), 1, 12),
                                     std::floor(static_cast<double>(p.day)) + utcHours / 24.0);
    astro::Observer observer;
    observer.latitudeDeg = std::clamp(static_cast<double>(p.latitude), -89.9, 89.9);
    observer.longitudeDeg = p.longitude;
    observer.elevationM = std::max(p.observerElevation, 0.0f);
    f.sky = astro::computeSky(f.julianDayUt, observer, p.sunAzimuthOffset);
    glm::vec2 sun(p.sunElevation, p.sunAzimuth + p.sunAzimuthOffset);
    if (p.sunFromTime > 0.5f) {
        sun = glm::vec2(static_cast<float>(f.sky.sunApparentAltitudeDeg), static_cast<float>(f.sky.sunAzimuthDeg) + p.sunAzimuthOffset);
        f.sunDirection = glm::vec3(f.sky.sunWorld);
    } else {
        f.sunDirection = sunDirectionFromAngles(sun.x, sun.y);
    }
    f.sunElevation = sun.x;
    f.moonDirection = glm::vec3(f.sky.moonWorld);
    f.moonElevation = static_cast<float>(f.sky.moonApparentAltitudeDeg);
    f.moonAngularRadius = static_cast<float>(f.sky.moonAngularRadiusDeg * astro::kDeg);
    f.sunFromMoon = glm::vec3(f.sky.sunFromMoonWorld);
    f.moonAxisX = glm::vec3(f.sky.moonAxisX);
    f.moonAxisY = glm::vec3(f.sky.moonAxisY);
    f.moonAxisZ = glm::vec3(f.sky.moonAxisZ);
    f.j2000ToWorld = glm::mat3(f.sky.j2000ToWorld);
    const glm::vec3 key(std::round(sun.x * 50.0f) / 50.0f, std::round(p.turbidity * 200.0f) / 200.0f,
                        std::round(p.sunIntensity * 500.0f) / 500.0f);
    if (key != m_cacheKey) {
        m_cacheKey = key;
        m_cachedSun = sunIrradianceAt(1.0f, key.x, std::max(key.y, 0.5f), key.z);
        m_cachedSky = skyIrradianceHorizontal(key.x, std::max(key.y, 0.5f), key.z);
        m_cachedZenith = skyRadiance(glm::vec3(0.0f, 1.0f, 0.0f), key.x, std::max(key.y, 0.5f), key.z);
        m_cachedSunAloft = sunIrradianceAt(3000.0f, key.x, std::max(key.y, 0.5f), key.z);
    }
    // Light arriving at the top of the cloud layer (the source of everything the deck diffuses
    // downwards). The sky integral is the most expensive one: coarser key (0.25 deg, 100 m).
    const glm::vec2 layer = cloudLayer(p);
    const glm::vec4 topKey(std::round(sun.x * 4.0f) / 4.0f, std::round(layer.y / 100.0f) * 100.0f, key.y, key.z);
    if (topKey != m_topCacheKey) {
        m_topCacheKey = topKey;
        m_cachedSunTop = sunIrradianceAt(topKey.y, topKey.x, std::max(key.y, 0.5f), key.z);
        m_cachedSkyTop = skyIrradianceHorizontal(topKey.x, std::max(key.y, 0.5f), key.z, topKey.y);
    }
    f.skyZenith = m_cachedZenith;
    f.sunAtClouds = m_cachedSunAloft;
    f.sunAboveClouds = m_cachedSunTop;
    f.skyAboveClouds = m_cachedSkyTop;
    // --- moonlight ------------------------------------------------------------------------------------
    // Brightness from Allen's lunar phase law (astronomy.cpp, opposition surge included), colour = the
    // sun's reflected by the slightly red lunar surface (B-V 0.92 vs the sun's 0.65). Through the air with
    // the same transmittance as sunlight.
    {
        using C = AtmosphereConstants;
        const glm::dvec3 tint = astro::colourFromBV(0.92) / astro::colourFromBV(0.65);
        const glm::vec3 colour = C::solarTint() * glm::vec3(tint) / (0.2126f * C::solarTint().x * static_cast<float>(tint.x) +
                                                                     0.7152f * C::solarTint().y * static_cast<float>(tint.y) +
                                                                     0.0722f * C::solarTint().z * static_cast<float>(tint.z));
        f.moonIrradiance = colour * static_cast<float>(astro::magnitudeToLux(f.sky.moonMagnitude) / astro::kLuxPerUnit);
        const float turbidity = std::max(p.turbidity, 0.5f);
        const float muMoon = std::sin(f.moonElevation * kPi / 180.0f);
        const glm::vec4 moonKey(std::round(f.moonElevation * 10.0f) / 10.0f, turbidity, cloudLayer(p).y, 0.0f);
        if (moonKey != m_moonCacheKey) {
            m_moonCacheKey = moonKey;
            m_cachedMoonGround = transmittanceToSpace(1.0f, muMoon, turbidity);
            m_cachedMoonTop = transmittanceToSpace(cloudLayer(p).y, muMoon, turbidity);
            m_cachedMoon3km = transmittanceToSpace(3000.0f, muMoon, turbidity);
            // Moonlit clear sky onto the cloud tops: the daylight sky for that elevation, scaled by the
            // Moon / Sun illuminance ratio (Rayleigh / Mie scattering is linear in the source).
            m_cachedMoonSkyTop = skyIrradianceHorizontal(moonKey.x, turbidity, 1.0f, moonKey.z) / (C::kSolarIrradiance * 1.0f);
            m_cachedMoonSkyGround = skyIrradianceHorizontal(moonKey.x, turbidity) / C::kSolarIrradiance;
        }
        const float sinMoon = std::max(std::sin(std::max(f.moonElevation, 0.5f) * kPi / 180.0f), 0.03f);
        const float moonMedia = (std::max(p.fogDensity, 0.0f) * 0.001f * std::max(p.fogHeight, 1.0f) +
                                 (rainExtinction(std::max(p.rainIntensity, 0.0f)) + snowExtinction(std::clamp(p.snowIntensity, 0.0f, 1.0f))) *
                                     cloudLayer(p).x) /
                                sinMoon;
        f.moonAtGround = f.moonIrradiance * m_cachedMoonGround * std::exp(-std::min(moonMedia, 40.0f));
        f.moonAboveClouds = f.moonIrradiance * m_cachedMoonTop;
        const float moonLum = 0.2126f * f.moonIrradiance.x + 0.7152f * f.moonIrradiance.y + 0.0722f * f.moonIrradiance.z;
        f.moonSkyAboveClouds = m_cachedMoonSkyTop * moonLum;

        // Disc normalisation: the Lommel-Seeliger shape mu0 / (mu0 + mu) integrated over the visible disc
        // (uniform albedo), so that the rendered disc delivers exactly the phase-law illuminance.
        const glm::vec3 v = -f.moonDirection, s = f.sunFromMoon;
        const glm::vec3 r = glm::normalize(std::abs(v.y) < 0.9f ? glm::cross(v, glm::vec3(0, 1, 0)) : glm::cross(v, glm::vec3(1, 0, 0)));
        const glm::vec3 u = glm::cross(r, v);
        double sum = 0.0;
        int count = 0;
        constexpr int kGrid = 32;
        for (int j = 0; j < kGrid; ++j)
            for (int i = 0; i < kGrid; ++i) {
                const float x = (i + 0.5f) / kGrid * 2.0f - 1.0f, y = (j + 0.5f) / kGrid * 2.0f - 1.0f;
                const float rr = x * x + y * y;
                if (rr >= 1.0f) continue;
                const glm::vec3 n = x * r + y * u + std::sqrt(1.0f - rr) * v;
                const float mu = glm::dot(n, v), mu0 = glm::dot(n, s);
                if (mu0 > 0.0f) sum += mu0 / (mu0 + mu);
                ++count;
            }
        const double discSolidAngle = astro::kPi * f.moonAngularRadius * f.moonAngularRadius;
        const double integral = discSolidAngle * sum / std::max(count, 1);
        f.moonDiscNormalisation = integral > 1e-12 ? static_cast<float>(1.0 / integral) : 0.0f;
        // Earthshine: sunlight reflected by the Earth (Bond albedo 0.30, Lambert phase function of the
        // Earth's phase ~ 180 deg - alpha) onto the Moon, relative to direct sunlight there; the earthlit
        // side is lit from the observer's direction (Lommel-Seeliger shape 1/2 everywhere).
        const double alphaE = astro::kPi - f.sky.moonPhaseAngleDeg * astro::kDeg;
        const double lambert = (std::sin(alphaE) + (astro::kPi - alphaE) * std::cos(alphaE)) / astro::kPi;
        const double re = astro::kEarthRadiusKm / f.sky.moonDistanceKm;
        const double ratio = 0.30 * re * re * std::max(lambert, 0.0);
        const double fullLux = astro::magnitudeToLux(-12.73 + 5.0 * std::log10(f.sky.moonTopoDistanceKm / astro::kMoonMeanDistanceKm * f.sky.sunDistanceAu));
        f.earthshineRadiance = static_cast<float>(fullLux / astro::kLuxPerUnit * ratio / std::max(discSolidAngle, 1e-12));
    }

    // Precipitation is part of the air (one extinction model shared with the shaders' airAt()):
    // rain and snow fall from the cloud base to the ground.
    f.rainIntensity = std::max(p.rainIntensity, 0.0f);
    f.snowIntensity = std::clamp(p.snowIntensity, 0.0f, 1.0f);
    f.rainExtinction = rainExtinction(f.rainIntensity);
    f.snowExtinction = snowExtinction(f.snowIntensity);
    // Ground fog (a horizontally uniform exponential layer, as on the GPU) and the precipitation
    // column dim the sun's beam further (the transmittance LUT holds the same media).
    const float sinSun = std::max(std::sin(std::max(sun.x, 0.5f) * kPi / 180.0f), 0.03f);
    const float fogDepth = std::max(p.fogDensity, 0.0f) * 0.001f * std::max(p.fogHeight, 1.0f) / sinSun;
    const float precipDepth = (f.rainExtinction + f.snowExtinction) * layer.x / sinSun;
    f.sunIrradiance = m_cachedSun * std::exp(-std::min(fogDepth + precipDepth, 40.0f));
    f.skyIrradiance = m_cachedSky;
    {
        // Extinction at the ground for the UI (green channel of the air model).
        const float turbidity = std::max(p.turbidity, 0.5f);
        using C = AtmosphereConstants;
        f.groundExtinction = C::rayleighScattering().y + (C::mieScatteringBase().x + C::mieAbsorptionBase().x) * turbidity +
                             std::max(p.fogDensity, 0.0f) * 0.001f + f.rainExtinction + f.snowExtinction;
    }

    // Wind and gusts. Clouds drift with the wind aloft (~3x the ground wind, at least 4 m/s).
    const float dirRad = p.windDirection * kPi / 180.0f;
    const glm::vec2 dir(std::sin(dirRad), std::cos(dirRad));
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    if (m_time >= m_nextGust) {
        m_gustTarget = u(m_rng) * p.gustiness;
        m_nextGust = m_time + 2.0 + u(m_rng) * 8.0 * (1.2 - p.gustiness);
    }
    m_gust += (m_gustTarget - m_gust) * std::min(1.0f, dt * 0.8f);
    f.gust = m_gust;
    f.windVector = dir * (p.windSpeed * (1.0f + m_gust * 0.8f));
    const float aloft = std::max(4.0f, p.windSpeed * 3.0f);
    m_cloudOffset += dir * (aloft * dt);
    // Convective clouds churn faster than stratiform decks.
    m_evolution += dt * (0.004f + 0.012f * p.convection);
    f.cloudOffset = m_cloudOffset;
    f.cloudEvolution = m_evolution;

    // --- cloud layers (2026-12-02): primary, mid-level, cirrus; sorted, non-overlapping ---------------
    {
        const auto axis = [](float deg) {
            const float r = deg * kPi / 180.0f;
            return glm::vec2(std::sin(r), std::cos(r));
        };
        // Column tilt from the wind shear over a cloud element's life (~2 minutes of differential drift),
        // capped at ~40 deg.
        const auto applyShear = [&](CloudLayerDesc& l) {
            const glm::vec2 dv = windAtAltitude(p, l.top) - windAtAltitude(p, l.base);
            const float len = glm::length(dv);
            l.shear = std::min(len * 120.0f / std::max(l.top - l.base, 100.0f), 0.8f);
            l.shearDirection = len > 1e-3f ? dv / len : glm::vec2(1.0f, 0.0f);
        };
        const glm::vec2 primary = cloudLayer(p);
        int n = 0;
        float highest = 0.0f;
        const float mids[3] = {0.5f * (primary.x + primary.y), 0.5f * (p.midBase + p.midTop), p.cirrusBase + 0.5f * p.cirrusThickness};
        for (int i = 0; i < 3; ++i) m_layerOffsets[i] += windAtAltitude(p, mids[i]) * dt;
        if (p.cloudCoverage > 0.001f || p.anvil > 0.001f) {
            CloudLayerDesc l;
            l.base = primary.x;
            l.top = primary.y;
            l.coverage = std::clamp(p.cloudCoverage, 0.0f, 1.0f);
            l.extinction = kCloudExtinction * std::max(p.cloudDensity, 0.0f);
            l.type = std::clamp(p.cloudType, 0.0f, 1.0f);
            l.convection = std::clamp(p.convection, 0.0f, 1.0f);
            l.erosion = std::clamp(p.erosion, 0.0f, 1.0f);
            l.anvil = std::clamp(p.anvil, 0.0f, 1.0f);
            l.offset = m_layerOffsets[0];
            l.scale = std::max(p.cloudScale, 0.2f);
            l.bandAxis = axis(p.cloudBandDirection);
            l.stretch = std::clamp(p.cloudStretch, 1.0f, 12.0f);
            l.undulation = std::clamp(p.cloudUndulation, 0.0f, 0.45f * (l.top - l.base));
            l.dropletDiameter = l.type > 0.5f ? 22.0f : 16.0f;
            l.detailScale = 450.0f * std::sqrt(l.scale);
            applyShear(l);
            f.cloudLayers[n++] = l;
            highest = l.top;
        }
        if (p.midCoverage > 0.001f) {
            CloudLayerDesc l;
            l.base = std::max(p.midBase, highest + 200.0f);
            l.top = std::max(p.midTop, l.base + 200.0f);
            l.coverage = std::clamp(p.midCoverage, 0.0f, 1.0f);
            l.extinction = kCloudExtinction * std::max(p.midDensity, 0.0f);
            l.type = std::clamp(p.midType, 0.0f, 0.6f);
            l.convection = 0.1f;
            l.erosion = 0.55f;
            l.offset = m_layerOffsets[1];
            l.scale = 0.7f * std::max(p.cloudScale, 0.2f); // altocumulus elements are smaller
            l.bandAxis = axis(p.cloudBandDirection);
            l.stretch = std::clamp(p.midStretch, 1.0f, 12.0f);
            l.undulation = std::clamp(p.midUndulation, 0.0f, 0.45f * (l.top - l.base));
            l.dropletDiameter = 12.0f;
            l.detailScale = 300.0f;
            applyShear(l);
            f.cloudLayers[n++] = l;
            highest = l.top;
        }
        if (p.cirrus > 0.001f) {
            CloudLayerDesc l;
            l.base = std::max(p.cirrusBase, highest + 300.0f);
            l.top = l.base + std::clamp(p.cirrusThickness, 200.0f, 4000.0f);
            l.coverage = std::clamp(p.cirrus, 0.0f, 1.0f);
            l.extinction = kIceExtinction;
            l.ice = true;
            l.erosion = 0.6f;
            l.offset = m_layerOffsets[2];
            l.scale = 1.5f;
            l.bandAxis = axis(p.cloudBandDirection + 25.0f);
            l.stretch = std::clamp(p.cirrusStretch, 1.0f, 12.0f);
            l.detailScale = 800.0f;
            applyShear(l);
            f.cloudLayers[n++] = l;
        }
        for (int i = 0; i < n; ++i) f.cloudLayers[i].evolution = m_evolution * (f.cloudLayers[i].ice ? 0.5f : 1.0f);
        f.cloudLayerCount = n;
    }

    // --- clouds: beam transmittance, diffuse transmittance, sky light ---------------------------
    // Statistics of the layer: measured on the GPU from the actual density field when available
    // (cloud_layer.comp), else estimated from the parameters (cloud_optics.h). Beam: Beer-Lambert in
    // cloud, gap probability between clouds. Diffuse: two-stream transmittance of the cloud columns.
    const bool measured = m_gpu.valid && std::isfinite(m_gpu.localSunVisibility) && std::isfinite(m_gpu.skyIrradiance.y);
    f.gpuMeasured = measured;
    CloudLayerEstimate est = estimateCloudLayer(p);
    if (measured) {
        est.cover = std::clamp(m_gpu.cover, 0.0f, 1.0f);
        est.tauMean = std::max(m_gpu.tauMean, 0.0f);
        if (est.cover > 0.01f) est.tauCloud = est.tauMean / est.cover;
    }
    f.cloudStats = est;
    const float mu0 = std::max(f.sunDirection.y, 0.0f);
    const float beamEstimate = estimateDirectTransmittance(est, mu0);
    f.directTransmittance = measured ? std::clamp(m_gpu.localSunVisibility, 0.0f, 1.0f) : beamEstimate;
    f.overcast = 1.0f - (measured ? std::clamp(m_gpu.regionalSunVisibility, 0.0f, 1.0f) : beamEstimate);
    f.deckTransmittance = twoStreamTransmittance(est.tauCloud);
    // Sky light at the ground: the clear sky through the gaps, the sky light and the sunlight the
    // cloud columns diffuse downwards (the sunlight entering at the top of the layer).
    const glm::vec3 diffuseEstimate = f.skyIrradiance * ((1.0f - est.cover) + est.cover * f.deckTransmittance) +
                                      f.sunAboveClouds * (mu0 * estimateDiffuseTransmittance(est, mu0));
    // Night sky (radiance budget in renderer units, 1 unit = 5333 cd/m^2):
    //   airglow    natural emission at ~90 km, V ~22.4 mag/arcsec^2 at the zenith (solar-cycle mean; the
    //              diffuse starlight comes from the Milky Way map, the bright stars from the catalogue)
    //   artificial the Bortle class's zenith brightness (total - natural 21.95 mag/arcsec^2) in reference
    //              air, as an upward light field L0 exp(-h / 2 km) scattered by the air (weather_common.glsl)
    {
        static constexpr float kBortleZenith[9] = {21.95f, 21.85f, 21.6f, 21.0f, 20.2f, 19.3f, 18.6f, 18.0f, 17.5f};
        const float b = std::clamp(p.bortle, 1.0f, 9.0f) - 1.0f;
        const int i0 = std::min(static_cast<int>(b), 7);
        const float mag = glm::mix(kBortleZenith[i0], kBortleZenith[i0 + 1], b - static_cast<float>(i0));
        const double natural = astro::magArcsec2ToCdm2(21.95);
        const double artificial = std::max(astro::magArcsec2ToCdm2(mag) - natural, 0.0) * std::max(p.skyglowScale, 0.0f);
        f.artificialZenithMagnitude = artificial > 0.0 ? static_cast<float>(-2.5 * std::log10(artificial / 10.8e4)) : 99.0f;
        f.artificialZenithRadiance = static_cast<float>(artificial / astro::kLuxPerUnit);
        f.airglowZenithRadiance = static_cast<float>(astro::magArcsec2ToCdm2(22.4) / astro::kLuxPerUnit);
        // Reference air (turbidity 2, no mist): vertical integral of the scattering coefficient weighted by
        // exp(-h / H): Rayleigh + Mie with their scale heights (green channel).
        using C = AtmosphereConstants;
        constexpr double H = 2000.0;
        const double tauRef = C::rayleighScattering().y * C::kRayleighScaleHeight * H / (C::kRayleighScaleHeight + H) +
                              C::mieScatteringBase().x * 2.0 * C::kMieScaleHeight * H / (C::kMieScaleHeight + H);
        f.artificialSourceRadiance = static_cast<float>(f.artificialZenithRadiance / tauRef);
        f.skyglowColour = glm::vec3(astro::colourFromTemperature(p.skyglowTemperature));
    }
    // CPU prior of the night sky light (the GPU measures the real one): moonlit sky, airglow (brighter
    // towards the horizon, ~1.6 x zenith on average), diffuse starlight (~22.8 mag/arcsec^2), artificial
    // skyglow (~2 x zenith on average).
    const float moonUp = std::max(f.moonDirection.y, 0.0f);
    const float moonLum = 0.2126f * f.moonIrradiance.x + 0.7152f * f.moonIrradiance.y + 0.0722f * f.moonIrradiance.z;
    const glm::vec3 moonSky = m_cachedMoonSkyGround * moonLum; // cached with the Moon's elevation (moon block)
    const glm::vec3 nightSky = glm::vec3(kPi * (f.airglowZenithRadiance * 1.6f + static_cast<float>(astro::magArcsec2ToCdm2(22.8) / astro::kLuxPerUnit))) +
                               f.skyglowColour * (kPi * f.artificialZenithRadiance * 2.0f);
    const glm::vec3 nightEstimate = (moonSky + nightSky) * ((1.0f - est.cover) + est.cover * f.deckTransmittance) +
                                    f.moonAboveClouds * (moonUp * estimateDiffuseTransmittance(est, moonUp));
    f.diffuseIrradiance = measured ? glm::max(m_gpu.skyIrradiance, glm::vec3(0.0f)) : diffuseEstimate + nightEstimate;
    const float moonBeam = estimateDirectTransmittance(est, moonUp);
    f.groundIrradiance = f.sunIrradiance * (mu0 * f.directTransmittance) + f.moonAtGround * (moonUp * moonBeam) + f.diffuseIrradiance;

    // Scene key light (casts the shadows) and cloud march weights (see WeatherFrame).
    {
        const auto lumv = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
        const float sunGround = lumv(f.sunIrradiance) * mu0, moonGround = lumv(f.moonAtGround) * moonUp;
        f.keyLight = moonGround > sunGround ? 1 : 0;
        f.keyLightDirection = f.keyLight == 0 ? f.sunDirection : f.moonDirection;
        f.keyLightIrradiance = f.keyLight == 0 ? f.sunIrradiance : f.moonAtGround;
        f.keyLightAngularRadius = f.keyLight == 0 ? 0.0047f : f.moonAngularRadius;
        f.secondLightDirection = f.keyLight == 0 ? f.moonDirection : f.sunDirection;
        f.secondLightIrradiance = f.keyLight == 0 ? f.moonAtGround : f.sunIrradiance;
        const float sun3 = lumv(f.sunAtClouds), moon3 = lumv(f.moonIrradiance * m_cachedMoon3km);
        const float ratio = moon3 / std::max(sun3 + moon3, 1e-30f);
        const auto ss = [](float a, float b, float x) {
            const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
            return t * t * (3.0f - 2.0f * t);
        };
        f.moonMarchWeight = moon3 < 1e-4f * sun3 || moon3 <= 0.0f ? -1.0f : ss(0.2f, 0.5f, ratio);
        f.sunMarchWeight = sun3 < 1e-4f * moon3 ? -1.0f : ss(0.2f, 0.5f, 1.0f - ratio);
        if (sun3 <= 0.0f && moon3 <= 0.0f) f.sunMarchWeight = 1.0f;
    }

    // Lightning: a Poisson process with the configured rate.
    if (p.lightningFrequency > 0.0f) {
        if (m_nextStrike > m_time + 600.0) m_nextStrike = m_time + 1.0;
        if (m_time >= m_nextStrike) {
            triggerLightning();
            const float rate = p.lightningFrequency / 60.0f;
            m_nextStrike = m_time + -std::log(std::max(1e-4f, u(m_rng))) / rate;
        }
    } else {
        m_nextStrike = 1e30;
    }
    // Flash: fast decay with re-strokes (a typical flash has 3-4 return strokes ~50 ms apart).
    m_flash *= std::exp(-dt * 9.0f);
    float flicker = 1.0f;
    if (!m_strikes.empty()) {
        const double age = m_time - m_strikes.back().time;
        if (age < 0.35) flicker = 0.6f + 0.4f * std::abs(std::sin(static_cast<float>(age) * 60.0f));
        f.lightningPosition = m_strikes.back().position;
    }
    f.lightningFlash = m_flash * flicker;
    std::erase_if(m_strikes, [&](const LightningStrike& s) { return m_time - s.time > 60.0; });

    // --- auto exposure ------------------------------------------------------------------------
    // The physics above produces radiance in absolute renderer units; exposure is a separate,
    // artistic camera control (WeatherParams::exposureAdaptation) and never stands in for
    // atmospheric lighting.
    // Metering like a photographer at golden hour: mostly on surfaces facing the sun (the sunlit
    // faces of clouds and buildings, lit at normal incidence even when the sun is low; the key is the
    // sunlight at cloud altitude, which keeps lit clouds out of the tone curve's shoulder and the sky
    // a deep blue), partly on the horizontal illuminance. Only sunlit surfaces count for the key: the
    // share of sunlit surfaces is measured (below; estimated as the clear share + cloud share x beam
    // transmittance before the first measurement) - zero under a closed deck, where the meter falls
    // back to the deck. The sunlight at altitude fades smoothly as the sun sets (no switch at the horizon).
    const auto lum = [](const glm::vec3& c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
    // Sunlit surfaces the camera can see: the ground and building faces the beam reaches (the sun
    // at the ground - after the air, mist and rain column - times the regional beam transmittance),
    // or cloud faces in the middle of the layer the beam reaches (the sun at cloud altitude), seen
    // through the gaps of the clouds below them (1 - cover). Each with the sunlight that actually
    // arrives there: a grazing sun under a raining deck lights nothing.
    const float midLayerVisibility = measured ? std::clamp(m_gpu.midLayerSunVisibility, 0.0f, 1.0f) : 1.0f;
    const float sunFacing = std::max(lum(f.sunIrradiance) * (1.0f - f.overcast), lum(f.sunAtClouds) * midLayerVisibility * (1.0f - est.cover));
    // Under a deck the brightest large surface is the deck itself: it is metered like a cloud face
    // of the same radiance (sunlit cloud faces, albedo ~0.8, have radiance ~E / 4: key = 4 x the
    // sky's mean radiance, E_sky / pi). Keeps a bright overcast sky out of the tone curve's
    // shoulder instead of brightening the scene until the deck's structure clips to white.
    const float skyKey = 4.0f * lum(f.diffuseIrradiance) / kPi;
    // Moonlit surfaces the same way (their light is the Moon's at the ground).
    const float moonFacing = lum(f.moonAtGround) * moonBeam;
    float natural = 0.92f * std::max(std::max(sunFacing, moonFacing), skyKey) + 0.08f * lum(f.groundIrradiance);
    // The camera's own meter (GPU log-average luminance of the frame, read back): an 18 % grey card's
    // illuminance equivalent. It sees what the natural-light model cannot - lamps, lit windows - and keeps
    // a lantern-lit square at night exposed like one.
    if (m_gpu.valid && m_gpu.sceneLogLuminance > 0.0f) natural = std::max(natural, kPi * m_gpu.sceneLogLuminance / 0.18f);
    const float meter = std::max(natural, 1e-9f);
    f.meteredIlluminance = meter;
    // Exposure (artistic camera / eye model, separate from the radiance): clear midday (~19 units) = EV 0.
    // Over the daylight range a share 'exposureAdaptation' of the log-illuminance change is compensated
    // (a storm stays darker than a clear day); below that the eye's dark adaptation takes over and the
    // compensated share rises to 0.95 per stop (s = stops below midday; a(s) = a0 + (0.95 - a0)
    // smoothstep(5, 12, s), EV = integral of a). Full Moon ~ EV +12.6, a moonless rural night is limited
    // by the adaptation range (EV 16): it stays dark.
    const float a0 = std::clamp(p.exposureAdaptation, 0.0f, 1.0f);
    constexpr float kDark = 0.95f, s1 = 5.0f, s2 = 12.0f;
    const float sStops = std::max(std::log2(19.0f / meter), -8.0f);
    float rampIntegral = 0.0f;
    if (sStops > s2) rampIntegral = 0.5f * (s2 - s1) + (sStops - s2);
    else if (sStops > s1) {
        const float t = (sStops - s1) / (s2 - s1);
        rampIntegral = (s2 - s1) * (t * t * t - 0.5f * t * t * t * t);
    }
    const float target = a0 * sStops + (kDark - a0) * rampIntegral;
    if (!m_haveExposure || dt <= 0.0f) {
        m_exposure = target;
        m_haveExposure = true;
    } else {
        // Light adaptation is fast (~0.5 s), dark adaptation slow (rods; accelerated to a few seconds).
        const float rate = target > m_exposure ? 0.35f : 2.0f;
        m_exposure += (target - m_exposure) * std::min(1.0f, dt * rate);
    }
    f.exposureEv = (p.autoExposure > 0.5f ? std::clamp(m_exposure, -2.0f, 16.0f) : 0.0f) + p.exposureCompensation;
}

} // namespace weather
