#include "fire/fire_blackbody.h"

#include "weather/astronomy.h"

#include <algorithm>
#include <cmath>

namespace fire {

namespace {

// CIE 1931 2-degree tristimulus values of a black body in cd/m^2 (Y = luminance).
glm::dvec3 blackbodyXyz(double kelvin) {
    constexpr double kC1L = 1.191042972e-16; // 2 h c^2 (W m^2 / sr)
    constexpr double kC2 = 1.438776877e-2;   // h c / k (m K)
    constexpr double kMaxEfficacy = 683.002; // lm/W at 555 nm
    constexpr double kStepNm = 1.0;
    const auto lobe = [](double x, double mean, double below, double above) {
        const double t = (x - mean) / (x < mean ? below : above);
        return std::exp(-0.5 * t * t);
    };
    glm::dvec3 xyz(0.0);
    for (double nm = 360.0; nm <= 830.0; nm += kStepNm) {
        const double m = nm * 1e-9;
        const double radiance = kC1L / (m * m * m * m * m * std::expm1(kC2 / (m * kelvin))); // W / (m^2 sr m)
        // Multi-lobe fit of the colour matching functions (Wyman, Sloan & Shirley 2013).
        xyz += radiance * glm::dvec3(1.056 * lobe(nm, 599.8, 37.9, 31.0) + 0.362 * lobe(nm, 442.0, 16.0, 26.7) -
                                         0.065 * lobe(nm, 501.1, 20.4, 26.2),
                                     0.821 * lobe(nm, 568.8, 46.9, 40.5) + 0.286 * lobe(nm, 530.9, 16.3, 31.1),
                                     1.217 * lobe(nm, 437.0, 11.8, 36.0) + 0.681 * lobe(nm, 459.0, 26.0, 13.8));
    }
    return xyz * (kMaxEfficacy * kStepNm * 1e-9);
}

} // namespace

double blackbodyLuminance(double kelvin) { return kelvin > 1.0 ? blackbodyXyz(kelvin).y : 0.0; }

glm::dvec3 blackbodyRadiance(double kelvin) {
    if (!(kelvin > 1.0)) return glm::dvec3(0.0);
    const glm::dvec3 xyz = blackbodyXyz(kelvin);
    glm::dvec3 rgb(3.2406 * xyz.x - 1.5372 * xyz.y - 0.4986 * xyz.z, -0.9689 * xyz.x + 1.8758 * xyz.y + 0.0415 * xyz.z,
                   0.0557 * xyz.x - 0.2040 * xyz.y + 1.0570 * xyz.z);
    rgb = glm::max(rgb, glm::dvec3(0.0));
    const double luminance = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
    if (!(luminance > 0.0)) return glm::dvec3(0.0);
    return rgb * (xyz.y / luminance / astro::kLuxPerUnit);
}

std::vector<glm::vec4> buildBlackbodyLut() {
    std::vector<glm::vec4> lut(kBlackbodyLutSize);
    for (uint32_t i = 0; i < kBlackbodyLutSize; ++i) {
        const double t = (static_cast<double>(i)) / (kBlackbodyLutSize - 1);
        const glm::dvec3 rgb = blackbodyRadiance(kBlackbodyMinKelvin + t * (kBlackbodyMaxKelvin - kBlackbodyMinKelvin));
        // 2^-60 stands for "no radiance": far below anything visible, finite in the logarithm.
        lut[i] = glm::vec4(glm::vec3(glm::log2(glm::max(rgb, glm::dvec3(8.7e-19)))), 1.0f);
    }
    return lut;
}

} // namespace fire
