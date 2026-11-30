// CPU side of the physically based atmosphere (shaders/atmosphere.glsl uses the same constants).
//
// The atmosphere is a spherical shell (planet radius 6360 km, top at 6460 km) with three
// constituents:
//   Rayleigh  air molecules: scattering ~ 1/lambda^4, exponential density, 8 km scale height
//   Mie       aerosols: grey scattering + some absorption, 1.2 km scale height, scaled by turbidity
//   ozone     absorption only, a tent-shaped layer around 25 km (keeps twilight skies blue)
// Values are those of Bruneton & Neyret / Hillaire ("A Scalable and Production Ready Sky and
// Atmosphere Rendering Technique", 2020) for the wavelengths 680, 550 and 440 nm.
//
// The CPU uses it for the sun's colour and strength at the camera (sunlight that reached the
// ground through the air: golden at sunset because blue is scattered out of the beam) and for an
// illuminance estimate that drives auto exposure. The GPU computes the same transmittance into
// a lookup table and evaluates the scattering per pixel.
#pragma once

#include <glm/glm.hpp>

namespace weather {

struct AtmosphereConstants {
    static constexpr float kPlanetRadius = 6360e3f;       // m
    static constexpr float kAtmosphereTop = 6460e3f;      // m (radius)
    static constexpr float kRayleighScaleHeight = 8000.0f;
    static constexpr float kMieScaleHeight = 1200.0f;
    static constexpr float kOzoneCenter = 25000.0f;
    static constexpr float kOzoneHalfWidth = 15000.0f;
    // Top-of-atmosphere solar irradiance in renderer units (the HDR environments of the bundled
    // scenes deliver ~10-25 units of sun irradiance at midday; this keeps the same exposure range).
    static constexpr float kSolarIrradiance = 24.0f;
    static glm::vec3 rayleighScattering() { return {5.802e-6f, 13.558e-6f, 33.1e-6f}; }
    static glm::vec3 mieScatteringBase() { return glm::vec3(3.996e-6f); }  // at turbidity 1
    static glm::vec3 mieAbsorptionBase() { return glm::vec3(0.444e-6f); }
    static glm::vec3 ozoneAbsorption() { return {0.650e-6f, 1.881e-6f, 0.085e-6f}; }
    // Solar spectrum tint at the top of the atmosphere (white point of the renderer ~ D65 sun).
    static glm::vec3 solarTint() { return {1.0f, 0.98f, 0.96f}; }
};

// Optical depth integrated numerically (128 steps) along a ray from altitude 'altitude' (m above
// the planet surface) with cosine 'mu' to the zenith, to the top of the atmosphere. Returns the
// extinction optical depth per channel; infinity-like (1e9) if the ray hits the planet.
glm::vec3 opticalDepthToSpace(float altitude, float mu, float turbidity);
glm::vec3 transmittanceToSpace(float altitude, float mu, float turbidity);

// Sun irradiance at normal incidence at 'altitude' for a sun at 'sunElevationDeg' above the
// horizon (attenuated by the air; 0 well below the horizon, smooth across the sun's disc).
glm::vec3 sunIrradianceAt(float altitude, float sunElevationDeg, float turbidity, float intensity = 1.0f);

// Rough illuminance on a horizontal surface from the clear sky (single + approximate multiple
// scattering, integrated over the hemisphere with a coarse quadrature) at 'altitude' metres
// (light from above only: at a cloud top this is the sky light falling onto the deck).
glm::vec3 skyIrradianceHorizontal(float sunElevationDeg, float turbidity, float intensity = 1.0f, float altitude = 1.0f);

// --- precipitation ----------------------------------------------------------------------------
// Falling rain and snow are part of the air's extinction (shaders: airAt() in weather_common.glsl,
// the same coefficients): one shared medium for the sky, the aerial perspective of geometry and the
// sun's path, so precipitation is never added a second time as "grey fog".
//
// Rain: drops are much larger than the wavelength, so their extinction efficiency is 2 (geometric
// optics incl. diffraction). Integrated over the Marshall-Palmer drop size distribution
// N(D) = N0 exp(-Lambda D), N0 = 8000 /m^3/mm, Lambda = 4.1 R^-0.21 /mm (R in mm/h):
//   sigma = 2 * (pi / 4) * integral D^2 N(D) dD = pi N0 / Lambda^3   ~ 3.65e-4 R^0.63 /m
// e.g. 2.1 /km at 16 mm/h (visibility 3.9 / sigma ~ 1.9 km), 3.4 /km at 35 mm/h.
float rainExtinction(float mmPerHour);
// Snow: Gunn-Marshall distribution of melted diameters (N0 = 3800 S^-0.87, Lambda = 2.55 S^-0.48,
// S = water-equivalent rate, 2 mm/h at snowIntensity 1), with the cross sections of aggregate flakes
// (bulk density ~0.1 g/cm^3: diameter x 2.15, area x 4.6). ~4 /km at intensity 0.7 (~1 km visibility).
float snowExtinction(float snowIntensity);
// Asymmetry parameters of the scattering (large particles scatter mostly forwards); single-scattering
// albedo ~1 for both (water and ice barely absorb visible light).
constexpr float kRainAsymmetry = 0.86f;
constexpr float kSnowAsymmetry = 0.78f;

// Clear-sky radiance in one direction (unit vector, +Y up) seen from the ground, same model as
// skyIrradianceHorizontal (single scattering + approximate multiple scattering).
glm::vec3 skyRadiance(const glm::vec3& direction, float sunElevationDeg, float turbidity, float intensity = 1.0f);

// Sun position: elevation / azimuth (degrees, azimuth clockwise from north) for a solar time of
// day at a latitude, at the equinox (declination 0) - a simple, predictable sun path.
glm::vec2 solarPosition(float hours, float latitudeDeg);
// Unit vector towards the sun in the engine's frame (+Y up, azimuth 0 = north = +Z, 90 = east = -X;
// astronomy.h "world" - the same mapping as the astronomical Sun, Moon and stars).
glm::vec3 sunDirectionFromAngles(float elevationDeg, float azimuthDeg);

} // namespace weather
