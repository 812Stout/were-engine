// Thermal emission of the fire: Planck's law integrated against the CIE 1931 observer, in the
// renderer's absolute units. Not normalised: the luminance is the real one (a black body at the
// freezing point of platinum, 2041.4 K, has 6.0e5 cd/m^2 - the old definition of the candela - and
// fire_test.cpp checks that), so a flame's brightness relative to the sun, the lamps and the
// exposure follows from its temperature alone.
#pragma once

#include <glm/glm.hpp>

#include <vector>

namespace fire {

// Temperature range of the lookup table the shaders sample (FIRE_LUT_* in shaders/fire_common.glsl).
constexpr float kBlackbodyMinKelvin = 500.0f;
constexpr float kBlackbodyMaxKelvin = 4500.0f;
constexpr uint32_t kBlackbodyLutSize = 512;

// Luminance of a black body (cd/m^2).
double blackbodyLuminance(double kelvin);
// Radiance of a black body as linear sRGB in renderer units (1 unit = 5333 cd/m^2). Channels outside
// the sRGB gamut (deep reds have negative blue) are clipped with the luminance preserved.
glm::dvec3 blackbodyRadiance(double kelvin);

// RGBA32F texels, temperature increasing linearly from kBlackbodyMinKelvin to kBlackbodyMaxKelvin at
// the texel centres. rgb = log2 of the radiance: it spans 12 decades over the table, so linear
// filtering of the logarithm is exact to a fraction of a percent where filtering radiance is not.
std::vector<glm::vec4> buildBlackbodyLut();

} // namespace fire
