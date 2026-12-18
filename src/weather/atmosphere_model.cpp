#include "weather/atmosphere_model.h"

#include "weather/spectral.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace weather {

namespace {

constexpr float kPi = 3.14159265358979f;
using C = AtmosphereConstants;

// Distance along a ray from radius r with zenith cosine mu to the sphere of radius R (outer
// intersection), or -1 if none.
float rayToSphere(float r, float mu, float R) {
    const float b = r * mu;
    const float disc = b * b - (r * r - R * R);
    if (disc < 0.0f) return -1.0f;
    return -b + std::sqrt(disc);
}

bool rayHitsPlanet(float r, float mu) {
    if (mu >= 0.0f) return false;
    const float disc = r * r * (mu * mu - 1.0f) + C::kPlanetRadius * C::kPlanetRadius;
    return disc >= 0.0f;
}

// Effective (band-averaged) coefficients of the spectral model for one turbidity (cached: the CPU calls
// this in loops with a handful of distinct turbidities).
const spectral::EffectiveCoefficients& coefficients(float turbidity) {
    thread_local float cachedTurbidity = -1.0f;
    thread_local spectral::EffectiveCoefficients cached;
    if (turbidity != cachedTurbidity) {
        cached = spectral::effectiveCoefficients(turbidity);
        cachedTurbidity = turbidity;
    }
    return cached;
}

float ozoneProfile(float altitude) { return std::max(0.0f, 1.0f - std::abs(altitude - C::kOzoneCenter) / C::kOzoneHalfWidth); }

glm::vec3 extinctionAt(float altitude, float turbidity) {
    const spectral::EffectiveCoefficients& c = coefficients(turbidity);
    const float rayleigh = std::exp(-altitude / C::kRayleighScaleHeight);
    const float mie = std::exp(-altitude / C::kMieScaleHeight);
    return c.rayleigh * rayleigh + (c.mieScattering + c.mieAbsorption) * mie + c.ozone * ozoneProfile(altitude);
}

} // namespace

// Spectral: the density integrals of molecules, aerosols and ozone along the path (128 steps), then
// the transmittance for 48 wavelengths integrated into the colour of the transmitted sunlight (the
// GPU's transmittance LUT does exactly this: shaders/atmo_transmittance.comp).
glm::vec3 transmittanceToSpace(float altitude, float mu, float turbidity) {
    const float r = C::kPlanetRadius + std::max(altitude, 0.0f);
    if (rayHitsPlanet(r, mu)) return glm::vec3(0.0f);
    const float length = rayToSphere(r, mu, C::kAtmosphereTop);
    if (length <= 0.0f) return glm::vec3(1.0f);
    constexpr int kSteps = 128;
    const float dt = length / kSteps;
    double molecules = 0.0, aerosols = 0.0, ozone = 0.0;
    for (int i = 0; i < kSteps; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) * dt;
        const float h = std::max(std::sqrt(r * r + t * t + 2.0f * r * mu * t) - C::kPlanetRadius, 0.0f);
        molecules += std::exp(-h / C::kRayleighScaleHeight) * dt;
        aerosols += std::exp(-h / C::kMieScaleHeight) * dt;
        ozone += ozoneProfile(h) * dt;
    }
    std::array<float, spectral::kCount> T{};
    for (int k = 0; k < spectral::kCount; ++k) {
        const double tau = spectral::rayleighBeta(k) * molecules +
                           (spectral::aerosolScattering(k, turbidity) + spectral::aerosolAbsorption(k, turbidity)) * aerosols +
                           spectral::ozonePeakAbsorption(k) * ozone;
        T[k] = static_cast<float>(std::exp(-std::min(tau, 80.0)));
    }
    return spectral::sunlightColour(T);
}

glm::vec3 opticalDepthToSpace(float altitude, float mu, float turbidity) {
    const glm::vec3 T = transmittanceToSpace(altitude, mu, turbidity);
    return -glm::log(glm::max(T, glm::vec3(1e-30f)));
}

glm::vec3 sunIrradianceAt(float altitude, float sunElevationDeg, float turbidity, float intensity) {
    // Integrate over the sun's disc (radius 0.27 deg) in 5 bands so the sun fades smoothly as it
    // sets instead of switching off at the horizon.
    constexpr float kRadius = 0.27f;
    glm::vec3 sum(0.0f);
    for (int i = 0; i < 5; ++i) {
        const float offset = (static_cast<float>(i) - 2.0f) / 2.0f * kRadius;
        const float mu = std::sin((sunElevationDeg + offset) * kPi / 180.0f);
        sum += transmittanceToSpace(altitude, mu, turbidity);
    }
    return sum / 5.0f * C::solarTint() * (C::kSolarIrradiance * intensity);
}

glm::vec3 skyIrradianceHorizontal(float sunElevationDeg, float turbidity, float intensity, float altitude) {
    // Single scattering with Rayleigh + Mie phase functions, coarse quadrature: 6 elevations x 8
    // azimuths, 12 steps per view ray, sun transmittance from the numeric optical depth. Plus a
    // multiple scattering term (~ 40 % of single scattering, bluish), as on the GPU.
    const glm::vec3 sunDir = sunDirectionFromAngles(sunElevationDeg, 0.0f);
    const glm::vec3 rayleigh = coefficients(turbidity).rayleigh;
    const glm::vec3 mie = coefficients(turbidity).mieScattering;
    const float g = 0.8f;
    glm::vec3 irradiance(0.0f);
    constexpr int kElev = 6, kAz = 8, kSteps = 12;
    const float r0 = C::kPlanetRadius + std::max(altitude, 1.0f);
    for (int e = 0; e < kElev; ++e) {
        const float cosTheta = (static_cast<float>(e) + 0.5f) / kElev; // cos of zenith angle, uniform in cos
        const float sinTheta = std::sqrt(1.0f - cosTheta * cosTheta);
        for (int a = 0; a < kAz; ++a) {
            const float phi = (static_cast<float>(a) + 0.5f) / kAz * 2.0f * kPi;
            const glm::vec3 dir(sinTheta * std::sin(phi), cosTheta, sinTheta * std::cos(phi));
            const float nu = glm::dot(dir, sunDir);
            const float phaseR = 3.0f / (16.0f * kPi) * (1.0f + nu * nu);
            const float phaseM = (1.0f - g * g) / (4.0f * kPi * std::pow(1.0f + g * g - 2.0f * g * nu, 1.5f));
            const float length = std::min(rayToSphere(r0, cosTheta, C::kAtmosphereTop), 120e3f);
            const float dt = length / kSteps;
            glm::vec3 viewDepth(0.0f), radiance(0.0f);
            for (int s = 0; s < kSteps; ++s) {
                const float t = (static_cast<float>(s) + 0.5f) * dt;
                const glm::vec3 p = glm::vec3(0.0f, r0, 0.0f) + dir * t;
                const float rp = glm::length(p);
                const float h = rp - C::kPlanetRadius;
                const glm::vec3 up = p / rp;
                const float muS = glm::dot(up, sunDir);
                const glm::vec3 ext = extinctionAt(h, turbidity);
                viewDepth += ext * (dt * 0.5f);
                const glm::vec3 sunT = transmittanceToSpace(h, muS, turbidity);
                const glm::vec3 scatterR = rayleigh * std::exp(-h / C::kRayleighScaleHeight);
                const glm::vec3 scatterM = mie * std::exp(-h / C::kMieScaleHeight);
                const glm::vec3 single = (scatterR * phaseR + scatterM * phaseM) * sunT;
                // Multiple scattering follows the sunlight that reaches the sample (smooth through
                // twilight; the earlier clamp(4 mu + 0.3) switched it on abruptly at -4.3 deg).
                const glm::vec3 multiple = (scatterR + scatterM) * (0.4f / (4.0f * kPi)) * sunT;
                radiance += glm::exp(-viewDepth) * (single + multiple) * dt;
                viewDepth += ext * (dt * 0.5f);
            }
            // E = integral L cos(theta) dOmega; uniform in cos(theta): dOmega weight 2pi / N.
            irradiance += radiance * cosTheta * (2.0f * kPi / (kElev * kAz));
        }
    }
    return irradiance * C::solarTint() * (C::kSolarIrradiance * intensity);
}

glm::vec3 skyRadiance(const glm::vec3& direction, float sunElevationDeg, float turbidity, float intensity) {
    const glm::vec3 sunDir = sunDirectionFromAngles(sunElevationDeg, 0.0f);
    const glm::vec3 dir = glm::normalize(direction);
    const glm::vec3 rayleigh = coefficients(turbidity).rayleigh;
    const glm::vec3 mie = coefficients(turbidity).mieScattering;
    const float g = 0.8f;
    const float nu = glm::dot(dir, sunDir);
    const float phaseR = 3.0f / (16.0f * kPi) * (1.0f + nu * nu);
    const float phaseM = (1.0f - g * g) / (4.0f * kPi * std::pow(1.0f + g * g - 2.0f * g * nu, 1.5f));
    const float r0 = C::kPlanetRadius + 1.0f;
    const float length = std::min(rayToSphere(r0, std::max(dir.y, 0.01f), C::kAtmosphereTop), 120e3f);
    constexpr int kSteps = 24;
    const float dt = length / kSteps;
    glm::vec3 viewDepth(0.0f), radiance(0.0f);
    for (int s = 0; s < kSteps; ++s) {
        const float t = (static_cast<float>(s) + 0.5f) * dt;
        const glm::vec3 p = glm::vec3(0.0f, r0, 0.0f) + dir * t;
        const float rp = glm::length(p);
        const float h = rp - C::kPlanetRadius;
        const float muS = glm::dot(p / rp, sunDir);
        const glm::vec3 ext = extinctionAt(h, turbidity);
        viewDepth += ext * (dt * 0.5f);
        const glm::vec3 sunT = transmittanceToSpace(h, muS, turbidity);
        const glm::vec3 scatterR = rayleigh * std::exp(-h / C::kRayleighScaleHeight);
        const glm::vec3 scatterM = mie * std::exp(-h / C::kMieScaleHeight);
        const glm::vec3 single = (scatterR * phaseR + scatterM * phaseM) * sunT;
        const glm::vec3 multiple = (scatterR + scatterM) * (0.4f / (4.0f * kPi)) * sunT;
        radiance += glm::exp(-viewDepth) * (single + multiple) * dt;
        viewDepth += ext * (dt * 0.5f);
    }
    return radiance * C::solarTint() * (C::kSolarIrradiance * intensity);
}

float rainExtinction(float mmPerHour) {
    if (mmPerHour <= 0.0f) return 0.0f;
    const float lambda = 4.1f * std::pow(mmPerHour, -0.21f); // 1/mm
    constexpr float kN0 = 8000.0f;                            // 1/(m^3 mm)
    return kPi * kN0 / (lambda * lambda * lambda) * 1e-6f;    // mm^2/m^3 -> 1/m
}

float snowExtinction(float snowIntensity) {
    if (snowIntensity <= 0.0f) return 0.0f;
    const float S = 2.0f * snowIntensity;                     // mm/h water equivalent
    const float n0 = 3800.0f * std::pow(S, -0.87f);
    const float lambda = 2.55f * std::pow(S, -0.48f);
    constexpr float kAggregateArea = 4.6f;
    return kPi * n0 / (lambda * lambda * lambda) * 1e-6f * kAggregateArea;
}

glm::vec2 solarPosition(float hours, float latitudeDeg) {
    const float lat = latitudeDeg * kPi / 180.0f;
    const float hourAngle = (hours - 12.0f) * 15.0f * kPi / 180.0f;
    const float sinElevation = std::cos(lat) * std::cos(hourAngle); // declination 0
    const float elevation = std::asin(std::clamp(sinElevation, -1.0f, 1.0f));
    // Azimuth clockwise from north: east in the morning, south at noon (northern hemisphere).
    const float az = std::atan2(-std::sin(hourAngle), -std::sin(lat) * std::cos(hourAngle));
    float azimuth = az * 180.0f / kPi;
    azimuth = std::fmod(azimuth + 360.0f, 360.0f);
    return {elevation * 180.0f / kPi, azimuth};
}

glm::vec3 sunDirectionFromAngles(float elevationDeg, float azimuthDeg) {
    const float e = elevationDeg * kPi / 180.0f;
    const float a = azimuthDeg * kPi / 180.0f;
    // North = +Z, east = -X: the one scene <-> geographic mapping (astronomy.h "world").
    return glm::normalize(glm::vec3(-std::cos(e) * std::sin(a), std::sin(e), std::cos(e) * std::cos(a)));
}

} // namespace weather
