// Spectral model of the clear atmosphere (2026-12-02), shared by the CPU estimates (atmosphere_model.cpp)
// and the uniforms of the GPU passes (WeatherRenderer). The GPU's transmittance LUTs integrate exactly the
// same tables (shaders/atmo_transmittance.comp); keep both in step.
//
//   48 wavelengths 360..830 nm (10 nm)
//   solar spectrum at the top of the atmosphere (ASTM E-490 as tabulated by Bruneton 2017, W m^-2 nm^-1)
//   ozone absorption cross-section (Chappuis band, 293 K; Bruneton 2017 table, m^2 per molecule)
//   Rayleigh scattering 1.24062e-6 / lambda[um]^4 per metre at sea level
//   aerosols: turbidity x (3.996e-6 scattering + 0.444e-6 absorption) per metre at 550 nm, Angstrom law
//   CIE 1931 2-degree observer (multi-lobe Gaussian fit of Wyman, Sloan & Shirley 2013) -> linear sRGB
#pragma once

#include <glm/glm.hpp>

#include <array>

namespace weather::spectral {

constexpr int kCount = 48;
constexpr float kFirstNm = 360.0f;
constexpr float kStepNm = 10.0f;
constexpr float kAngstromExponent = 1.3f; // continental aerosol (Angstrom 1929; Hillaire / Bruneton use 0)
constexpr float kOzoneDobson = 300.0f;    // column (DU), mid-latitude mean

float wavelength(int i);
float solarIrradiance(int i);
float ozoneCrossSection(int i); // m^2
float rayleighBeta(int i);      // 1/m at sea level
float aerosolScattering(int i, float turbidity);
float aerosolAbsorption(int i, float turbidity);
float ozonePeakAbsorption(int i); // 1/m at the peak of the tent profile (kOzoneDobson)
glm::vec3 srgbMatching(int i);    // sRGB colour matching function value at wavelength i

// Band integral of a spectral transmittance with the solar spectrum, normalised so T = 1 -> (1, 1, 1):
// the colour of sunlight that went through it, relative to the sun's own white. Negative channels (beyond
// the sRGB gamut) are clipped to 0.
glm::vec3 sunlightColour(const std::array<float, kCount>& transmittance);

// Effective per-channel coefficients (band averages weighted by the sun's spectrum and the positive part
// of each channel's matching function): what the GPU's ray marches use per RGB channel.
struct EffectiveCoefficients {
    glm::vec3 rayleigh{0.0f};
    glm::vec3 mieScattering{0.0f};
    glm::vec3 mieAbsorption{0.0f};
    glm::vec3 ozone{0.0f}; // at the peak density
};
EffectiveCoefficients effectiveCoefficients(float turbidity);

} // namespace weather::spectral
