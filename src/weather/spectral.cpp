#include "weather/spectral.h"

#include <algorithm>
#include <cmath>

namespace weather::spectral {

namespace {

constexpr float kSolar[kCount] = {
    1.11776f, 1.14259f, 1.01249f, 1.14716f, 1.72765f, 1.73054f, 1.6887f,  1.61253f, 1.91198f, 2.03474f, 2.02042f, 2.02212f,
    1.93377f, 1.95809f, 1.91686f, 1.8298f,  1.8685f,  1.8931f,  1.85149f, 1.8504f,  1.8341f,  1.8345f,  1.8147f,  1.78158f,
    1.7533f,  1.6965f,  1.68194f, 1.64654f, 1.6048f,  1.52143f, 1.55622f, 1.5113f,  1.474f,   1.4482f,  1.41018f, 1.36775f,
    1.34188f, 1.31429f, 1.28303f, 1.26758f, 1.2367f,  1.2082f,  1.18737f, 1.14683f, 1.12362f, 1.1058f,  1.07124f, 1.04992f};
constexpr float kOzone[kCount] = {
    1.18e-27f,  2.182e-28f, 2.818e-28f, 6.636e-28f, 1.527e-27f, 2.763e-27f, 5.52e-27f,  8.451e-27f, 1.582e-26f, 2.316e-26f,
    3.669e-26f, 4.924e-26f, 7.752e-26f, 9.016e-26f, 1.48e-25f,  1.602e-25f, 2.139e-25f, 2.755e-25f, 3.091e-25f, 3.5e-25f,
    4.266e-25f, 4.672e-25f, 4.398e-25f, 4.701e-25f, 5.019e-25f, 4.305e-25f, 3.74e-25f,  3.215e-25f, 2.662e-25f, 2.238e-25f,
    1.852e-25f, 1.473e-25f, 1.209e-25f, 9.423e-26f, 7.455e-26f, 6.566e-26f, 5.105e-26f, 4.15e-26f,  4.228e-26f, 3.237e-26f,
    2.451e-26f, 2.801e-26f, 2.534e-26f, 1.624e-26f, 1.465e-26f, 2.078e-26f, 1.383e-26f, 7.105e-27f};

float lobe(float x, float mu, float s1, float s2) {
    const float t = (x - mu) / (x < mu ? s1 : s2);
    return std::exp(-0.5f * t * t);
}

} // namespace

float wavelength(int i) { return kFirstNm + kStepNm * static_cast<float>(i); }
float solarIrradiance(int i) { return kSolar[i]; }
float ozoneCrossSection(int i) { return kOzone[i]; }
float rayleighBeta(int i) {
    const float um = wavelength(i) * 1e-3f;
    return 1.24062e-6f / (um * um * um * um);
}
float aerosolScattering(int i, float turbidity) { return turbidity * 3.996e-6f * std::pow(wavelength(i) / 550.0f, -kAngstromExponent); }
float aerosolAbsorption(int i, float turbidity) { return turbidity * 0.444e-6f * std::pow(wavelength(i) / 550.0f, -kAngstromExponent); }
float ozonePeakAbsorption(int i) { return kOzone[i] * (kOzoneDobson * 2.687e20f / 15000.0f); }

glm::vec3 srgbMatching(int i) {
    const float l = wavelength(i);
    const float x = 1.056f * lobe(l, 599.8f, 37.9f, 31.0f) + 0.362f * lobe(l, 442.0f, 16.0f, 26.7f) - 0.065f * lobe(l, 501.1f, 20.4f, 26.2f);
    const float y = 0.821f * lobe(l, 568.8f, 46.9f, 40.5f) + 0.286f * lobe(l, 530.9f, 16.3f, 31.1f);
    const float z = 1.217f * lobe(l, 437.0f, 11.8f, 36.0f) + 0.681f * lobe(l, 459.0f, 26.0f, 13.8f);
    return {3.2406f * x - 1.5372f * y - 0.4986f * z, -0.9689f * x + 1.8758f * y + 0.0415f * z, 0.0557f * x - 0.2040f * y + 1.0570f * z};
}

glm::vec3 sunlightColour(const std::array<float, kCount>& transmittance) {
    glm::vec3 sum(0.0f), white(0.0f);
    for (int i = 0; i < kCount; ++i) {
        const glm::vec3 w = srgbMatching(i) * kSolar[i];
        sum += w * transmittance[i];
        white += w;
    }
    return glm::max(sum / white, glm::vec3(0.0f));
}

EffectiveCoefficients effectiveCoefficients(float turbidity) {
    EffectiveCoefficients c;
    glm::vec3 weight(0.0f);
    for (int i = 0; i < kCount; ++i) {
        const glm::vec3 w = glm::max(srgbMatching(i), glm::vec3(0.0f)) * kSolar[i];
        c.rayleigh += w * rayleighBeta(i);
        c.mieScattering += w * aerosolScattering(i, turbidity);
        c.mieAbsorption += w * aerosolAbsorption(i, turbidity);
        c.ozone += w * ozonePeakAbsorption(i);
        weight += w;
    }
    c.rayleigh /= weight;
    c.mieScattering /= weight;
    c.mieAbsorption /= weight;
    c.ozone /= weight;
    return c;
}

} // namespace weather::spectral
