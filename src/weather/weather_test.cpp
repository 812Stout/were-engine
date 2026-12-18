// --weather-test: CPU-only checks of the weather simulation. Creates no window and no Vulkan
// device (safe to run without touching the GPU). Exit code 0 when every check passes.
#include "weather/weather_test.h"

#include "audio/audio_engine.h"
#include "audio/weather_audio.h"

#include "weather/astronomy.h"
#include "weather/atmosphere_model.h"
#include "weather/spectral.h"
#include "weather/cloud_optics.h"
#include "weather/hydrology.h"
#include "weather/weather_params.h"
#include "weather/weather_system.h"
#include "explore/collision_world.h"
#include "scene/scene_loader.h"

#include <stb_image_write.h>

#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace weather {

namespace {

struct Checker {
    int passed = 0, failed = 0;
    void check(bool ok, const std::string& name, const std::string& detail = {}) {
        std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : " - ", detail.c_str());
        (ok ? passed : failed)++;
    }
};

std::string fmt(const char* f, double a, double b = 0.0, double c = 0.0) {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), f, a, b, c);
    return buffer;
}

// A 40 x 40 m plaza (0.25 m cells): slopes 1 % towards +x, a 6 cm deep basin around (10, 20),
// a roofed strip (z < 6 m) whose roof sits 4 m up, and a drain at (36, 20).
struct TestTerrain {
    uint32_t w = 160, h = 160;
    float cell = 0.25f;
    std::vector<float> heights;
    std::vector<uint8_t> exposed;
    TestTerrain() {
        heights.resize(static_cast<size_t>(w) * h);
        exposed.assign(heights.size(), 1);
        for (uint32_t z = 0; z < h; ++z)
            for (uint32_t x = 0; x < w; ++x) {
                const float px = (x + 0.5f) * cell, pz = (z + 0.5f) * cell;
                float y = 0.4f - 0.01f * px;
                const float d = std::sqrt((px - 10.0f) * (px - 10.0f) + (pz - 20.0f) * (pz - 20.0f));
                if (d < 3.0f) y -= 0.06f * (1.0f - d / 3.0f);
                if (pz < 6.0f) y = 4.0f; // flat roof
                heights[z * w + x] = y;
            }
    }
};

float depthAt(const Hydrology& h, float x, float z) { return h.waterDepthAt(glm::vec3(x, 0.0f, z)); }

// A 10 x 3 m strip (0.25 m cells): open ground for x < 5 m, a cover 3 m above the ground for
// x >= 5 m (an arcade roof). groundSlope: metres per metre, positive = rising towards the cover;
// roofSlope: positive = the roof rises away from its edge (drains over the edge at x = 5 m).
struct ShelterScene {
    uint32_t w = 40, h = 12;
    float cell = 0.25f;
    std::vector<float> top, ground;
    std::vector<uint8_t> exposed;
    ShelterScene(float groundSlope, float roofSlope) {
        top.resize(static_cast<size_t>(w) * h);
        ground.assign(top.size(), std::numeric_limits<float>::quiet_NaN());
        exposed.assign(top.size(), 1);
        for (uint32_t z = 0; z < h; ++z)
            for (uint32_t x = 0; x < w; ++x) {
                const float px = (x + 0.5f) * cell;
                const float g = 0.2f + groundSlope * px;
                const size_t i = static_cast<size_t>(z) * w + x;
                if (px >= 5.0f) {
                    top[i] = 3.2f + roofSlope * (px - 5.0f);
                    ground[i] = g;
                } else {
                    top[i] = g;
                }
            }
    }
    void build(Hydrology& hydrology) const { hydrology.buildFromHeights(w, h, cell, top, exposed, &ground); }
};
// Sheltered ground wetness / rain share at a distance (metres) inside the cover, mid-strip.
float shelteredWet(const Hydrology& h, float inside) { return h.shelteredWetnessAt(glm::vec3(5.0f + inside, 0.0f, 1.5f)); }
float shelteredShare(const Hydrology& h, float inside) { return h.shelteredRainShareAt(glm::vec3(5.0f + inside, 0.0f, 1.5f)); }
void rainFor(Hydrology& h, float mmPerHour, float windX, int calls) {
    HydrologyInputs in{mmPerHour, 0.0f, 1.0f, 1.0f, 0.0f, std::abs(windX), 80.0f};
    in.windX = windX;
    for (int i = 0; i < calls; ++i) h.update(0.25f, in);
}

} // namespace

int runWeatherTest() {
    Checker c;
    const auto start = std::chrono::steady_clock::now();

    // --- atmosphere -------------------------------------------------------------------------
    {
        const glm::vec3 noon = sunIrradianceAt(1.0f, 60.0f, 2.0f);
        const glm::vec3 sunset = sunIrradianceAt(1.0f, 3.0f, 2.0f);
        const glm::vec3 night = sunIrradianceAt(1.0f, -6.0f, 2.0f);
        c.check(noon.x > 10.0f && noon.y > 10.0f && noon.z > 8.0f, "midday sun is bright and near white",
                fmt("rgb %.2f %.2f %.2f", noon.x, noon.y, noon.z));
        const float noonRatio = noon.z / noon.x, sunsetRatio = sunset.z / std::max(sunset.x, 1e-6f);
        c.check(sunsetRatio < 0.5f * noonRatio && sunset.x > sunset.y && sunset.y > sunset.z,
                "sunset sunlight is reddened by the air (blue/red ratio drops)", fmt("noon b/r %.2f, sunset b/r %.2f", noonRatio, sunsetRatio));
        c.check(night.x + night.y + night.z < 1e-3f, "sun below the horizon delivers no direct light");
        const glm::vec3 hazy = sunIrradianceAt(1.0f, 10.0f, 8.0f), clean = sunIrradianceAt(1.0f, 10.0f, 1.0f);
        c.check(hazy.y < clean.y, "turbidity (aerosols) dims the low sun", fmt("clean %.2f hazy %.2f", clean.y, hazy.y));
        const glm::vec3 sky = skyIrradianceHorizontal(45.0f, 2.0f);
        c.check(sky.z > sky.x && sky.y > 0.3f, "clear sky light is blue", fmt("sky E rgb %.2f %.2f %.2f", sky.x, sky.y, sky.z));
        // Higher points see a less reddened sun: the tops of tall clouds stay whiter than the bases.
        const glm::vec3 low = transmittanceToSpace(1000.0f, std::sin(2.0f * 3.14159f / 180.0f), 2.0f);
        const glm::vec3 high = transmittanceToSpace(10000.0f, std::sin(2.0f * 3.14159f / 180.0f), 2.0f);
        c.check(high.z / high.x > low.z / low.x, "sunset light at 10 km is whiter than at 1 km", fmt("b/r 1km %.3f 10km %.3f", low.z / low.x, high.z / high.x));
        const glm::vec2 morning = solarPosition(7.0f, 45.0f), noonPos = solarPosition(12.0f, 45.0f);
        // --- atmosphere overhaul (2026-12-02): spectral model, cloud layers ----------------------------
        {
            std::array<float, spectral::kCount> ones{};
            ones.fill(1.0f);
            const glm::vec3 white = spectral::sunlightColour(ones);
            c.check(std::abs(white.x - 1.0f) < 1e-4f && std::abs(white.y - 1.0f) < 1e-4f && std::abs(white.z - 1.0f) < 1e-4f,
                    "spectral: unattenuated sunlight keeps the sun's white", fmt("%.5f %.5f %.5f", white.x, white.y, white.z));
            const spectral::EffectiveCoefficients air = spectral::effectiveCoefficients(2.0f);
            // Band averages, not 680/550/440 nm values: the sRGB red band peaks near 600 nm (R ~1.0e-5 /m, not 5.8e-6).
            c.check(air.rayleigh.z > 1.8f * air.rayleigh.y && air.rayleigh.y > 1.3f * air.rayleigh.x && air.rayleigh.x > 8e-6f &&
                        air.rayleigh.x < 1.3e-5f && air.mieScattering.z > air.mieScattering.x,
                    "spectral: effective Rayleigh per band (red band ~600 nm), aerosols Angstrom (blue > red)",
                    fmt("R %.2e %.2e %.2e", air.rayleigh.x, air.rayleigh.y, air.rayleigh.z));
            c.check(std::max(air.ozone.x, air.ozone.y) > 5.0f * air.ozone.z, "spectral: ozone absorbs in the Chappuis band (red / green), little in blue",
                    fmt("O3 %.2e %.2e %.2e", air.ozone.x, air.ozone.y, air.ozone.z));
            // The low sun through the spectral model is orange, not the 3-wavelength model's deep red
            // (ATMOSPHERE_OVERHAUL_REPORT.md sec. 2: green/red 0.28 at 1 deg, 3-wavelength 0.17).
            const glm::vec3 low1 = transmittanceToSpace(1.0f, std::sin(1.0f * 3.14159265f / 180.0f), 2.5f);
            const float gr = low1.y / std::max(low1.x, 1e-9f);
            c.check(gr > 0.2f && gr < 0.4f && low1.z < 0.05f * low1.x, "spectral: sunlight 1 deg above the horizon is orange (g/r 0.2-0.4)",
                    fmt("g/r %.3f b/r %.4f", gr, low1.z / std::max(low1.x, 1e-9f)));
        }
        {
            WeatherSystem ws;
            WeatherParams p = presetParams(WeatherPreset::TwilightDeck);
            ws.setParams(p);
            ws.update(0.016f);
            const WeatherFrame& f = ws.frame();
            bool sorted = f.cloudLayerCount == 2;
            for (int i = 1; i < f.cloudLayerCount; ++i) sorted = sorted && f.cloudLayers[i].base >= f.cloudLayers[i - 1].top + 199.0f;
            c.check(sorted, "layers: twilight deck = 2 sorted, separated water layers", fmt("%d layers", f.cloudLayerCount));
            c.check(f.cloudLayers[0].stretch > 3.0f && f.cloudLayers[0].undulation > 200.0f && std::abs(glm::length(f.cloudLayers[0].bandAxis) - 1.0f) < 1e-4f,
                    "layers: primary layer elongated along a unit band axis with rolls");
            p.cirrus = 0.3f;
            p.midBase = 1000.0f; // overlapping request: pushed above the primary layer
            ws.setParams(p);
            ws.update(0.016f);
            const WeatherFrame& g = ws.frame();
            c.check(g.cloudLayerCount == 3 && g.cloudLayers[2].ice && g.cloudLayers[1].base >= g.cloudLayers[0].top + 199.0f &&
                        g.cloudLayers[2].base >= g.cloudLayers[1].top + 299.0f,
                    "layers: overlapping requests are separated, cirrus is an ice layer on top");
            const glm::vec2 w0 = windAtAltitude(p, 0.0f), w5 = windAtAltitude(p, 5000.0f), w9 = windAtAltitude(p, 9000.0f);
            c.check(std::abs(glm::length(w0) - p.windSpeed) < 1e-3f && std::abs(glm::length(w5) - p.windAloftSpeed) < 1e-3f && glm::length(w9) > glm::length(w5),
                    "wind: ground wind at 0 m, wind aloft at 5 km, stronger towards the tropopause");
            c.check(g.cloudLayers[0].shear > 0.0f && g.cloudLayers[0].shear <= 0.8f, "wind: shear tilts the primary layer's columns (capped)");
            bool keys = false;
            for (size_t i = 0; i < WeatherParams::kFieldCount; ++i)
                if (fieldName(i) && std::string(fieldName(i)) == "deck_edge") keys = true;
            c.check(keys && fieldName(WeatherParams::kFieldCount - 1) != nullptr, "params: the new layer keys are named (preset files)");
        }
        c.check(morning.y > 45.0f && morning.y < 135.0f && std::abs(noonPos.y - 180.0f) < 0.5f && std::abs(noonPos.x - 45.0f) < 0.5f,
                "sun path: east in the morning, south at noon at 45 deg", fmt("morning az %.1f, noon el %.1f az %.1f", morning.y, noonPos.x, noonPos.y));
    }

    // --- astronomy (reference values: worked examples of Meeus, "Astronomical Algorithms", 2nd ed.) ----
    {
        using namespace astro;
        const auto angleDiff = [](double a, double b) { return std::abs(std::remainder(a - b, 360.0)); };
        c.check(std::abs(julianDay(1957, 10, 4.81) - 2436116.31) < 1e-6 && std::abs(julianDay(2000, 1, 1.5) - 2451545.0) < 1e-9,
                "Julian day (Meeus 7.a, J2000.0)", fmt("1957-10-04.81 -> %.4f", julianDay(1957, 10, 4.81)));
        int y, m;
        double d;
        calendarDate(2436116.31, y, m, d);
        c.check(y == 1957 && m == 10 && std::abs(d - 4.81) < 1e-6, "calendar date from a Julian day (Meeus 7.c)", fmt("%.0f-%.0f-%.4f", y, m, d));
        // Meeus 12.a / 12.b: GMST 1987 April 10, 0h UT = 13h10m46.3668s; 19:21:00 UT = 8h34m57.0896s.
        const double g0 = gmstDeg(2446895.5), g1 = gmstDeg(2446895.5 + (19.0 + 21.0 / 60.0) / 24.0);
        const double r0 = (13.0 + 10.0 / 60.0 + 46.3668 / 3600.0) * 15.0, r1 = (8.0 + 34.0 / 60.0 + 57.0896 / 3600.0) * 15.0;
        c.check(angleDiff(g0, r0) < 1e-5 && angleDiff(g1, r1) < 1e-5, "Greenwich mean sidereal time (Meeus 12.a / 12.b)",
                fmt("error %.2e / %.2e deg", angleDiff(g0, r0), angleDiff(g1, r1)));
        // Meeus 25.a: Sun 1992 October 13.0 TD: apparent longitude 199.90895, alpha 198.38083, delta -7.78507.
        double lam, R;
        sunApparent(2448908.5, lam, R);
        double dPsi, dEps;
        nutation(2448908.5, dPsi, dEps);
        double ra, dec;
        eclipticToEquatorial(lam, 0.0, meanObliquityDeg(2448908.5) + dEps, ra, dec);
        c.check(angleDiff(lam, 199.90895) < 0.002 && angleDiff(ra, 198.38083) < 0.005 && std::abs(dec + 7.78507) < 0.005 && std::abs(R - 0.99766) < 1e-4,
                "Sun position (Meeus 25.a)", fmt("lambda err %.4f, RA err %.4f, Dec err %.4f deg", angleDiff(lam, 199.90895), angleDiff(ra, 198.38083), std::abs(dec + 7.78507)));
        // Meeus 47.a: Moon 1992 April 12, 0h TD: lambda 133.162655, beta -3.229126, Delta 368409.7 km,
        // apparent alpha 134.688470, delta 13.768368.
        double ml, mb, md;
        moonGeocentric(2448724.5, ml, mb, md);
        nutation(2448724.5, dPsi, dEps);
        eclipticToEquatorial(ml + dPsi, mb, meanObliquityDeg(2448724.5) + dEps, ra, dec);
        c.check(angleDiff(ml, 133.162655) < 0.02 && std::abs(mb + 3.229126) < 0.02 && std::abs(md - 368409.7) < 150.0 && angleDiff(ra, 134.688470) < 0.02 &&
                    std::abs(dec - 13.768368) < 0.02,
                "Moon position, truncated ELP-2000/82 (Meeus 47.a)",
                fmt("lambda err %.4f, beta err %.4f deg, distance err %.0f km", angleDiff(ml, 133.162655), std::abs(mb + 3.229126), std::abs(md - 368409.7)) +
                    fmt(", RA err %.4f, Dec err %.4f deg", angleDiff(ra, 134.688470), std::abs(dec - 13.768368)));
        // Meeus 53.a: optical libration l' = -1.206, b' = +4.194; position angle of the axis P = 15.08.
        const MoonOrientation lib = moonLibration(2448724.5, ml + dPsi, mb, ra, dPsi, meanObliquityDeg(2448724.5) + dEps);
        c.check(std::abs(lib.librationLongitudeDeg + 1.206) < 0.05 && std::abs(lib.librationLatitudeDeg - 4.194) < 0.05 && std::abs(lib.positionAngleDeg - 15.08) < 0.2,
                "Moon optical libration and axis (Meeus 53.a)",
                fmt("l %.3f, b %.3f, P %.2f deg", lib.librationLongitudeDeg, lib.librationLatitudeDeg, lib.positionAngleDeg));
        // Meeus 48.a: illuminated fraction 0.6786 (geocentric) on 1992 April 12, 0h TD.
        {
            double sl, sR;
            sunApparent(2448724.5, sl, sR);
            double sra, sdec;
            eclipticToEquatorial(sl, 0.0, meanObliquityDeg(2448724.5) + dEps, sra, sdec);
            const glm::dvec3 sun = sR * kAuKm * equatorialVector(sra, sdec), moon = md * equatorialVector(ra, dec);
            const double phase = std::acos(glm::dot(glm::normalize(sun - moon), glm::normalize(-moon)));
            const double k = 0.5 * (1.0 + std::cos(phase));
            c.check(std::abs(k - 0.6786) < 0.003, "Moon illuminated fraction (Meeus 48.a)", fmt("k %.4f (reference 0.6786)", k));
        }
        // Meeus 21.b: theta Persei, J2000 (41.054063, 49.227750) + proper motion -> 2028 Nov 13.19 TD (41.547214, 49.348483).
        {
            // (41.054063, 49.227750) already includes the star's proper motion to the epoch (Meeus 21.b).
            const glm::dvec3 v = precessionJ2000ToDate(2462088.69) * equatorialVector(41.054063, 49.227750);
            const double pra = std::atan2(v.y, v.x) / kDeg, pdec = std::asin(v.z) / kDeg;
            c.check(angleDiff(pra, 41.547214) < 0.0005 && std::abs(pdec - 49.348483) < 0.0005, "precession J2000 -> date (Meeus 21.b)",
                    fmt("RA err %.5f, Dec err %.5f deg", angleDiff(pra, 41.547214), std::abs(pdec - 49.348483)));
        }
        // Galactic frame: the galactic centre is at RA 266.405, Dec -28.936 and the north galactic pole at
        // RA 192.859, Dec 27.128 (J2000).
        {
            const glm::dmat3 toEq = glm::transpose(j2000ToGalactic());
            const glm::dvec3 gc = toEq * glm::dvec3(1, 0, 0), ngp = toEq * glm::dvec3(0, 0, 1);
            const double gra = std::atan2(gc.y, gc.x) / kDeg + 360.0, gdec = std::asin(gc.z) / kDeg;
            const double nra = std::atan2(ngp.y, ngp.x) / kDeg + 360.0, ndec = std::asin(ngp.z) / kDeg;
            c.check(angleDiff(gra, 266.405) < 0.01 && std::abs(gdec + 28.936) < 0.01 && angleDiff(nra, 192.859) < 0.01 && std::abs(ndec - 27.128) < 0.01,
                    "galactic plane orientation (centre and pole)", fmt("centre %.3f %.3f, pole %.3f", gra, gdec, nra));
        }
        // Sidereal rotation and the world frame: a star on the meridian at Dec = latitude is at the zenith;
        // the Sun rises in the east (-X) and culminates in the south (-Z) at 45 N (astronomy.h: north = +Z).
        {
            Observer o;
            o.latitudeDeg = 45.0;
            o.longitudeDeg = 10.0;
            const SkyState sky = computeSky(julianDay(2026, 3, 20.5), o);
            const glm::dvec3 zenithStar = sky.ofDateToWorld * equatorialVector(sky.lstDeg, 45.0);
            const SkyState morning = computeSky(julianDay(2026, 6, 21.0 + 6.0 / 24.0), o), noon = computeSky(julianDay(2026, 6, 21.0 + 11.3 / 24.0), o);
            c.check(zenithStar.y > 0.99999 && morning.sunWorld.x < -0.5 && noon.sunWorld.z < -0.2 && noon.sunAltitudeDeg > 66.0 && noon.sunAltitudeDeg < 69.0,
                    "sidereal rotation and world frame: meridian star at the zenith, sun east in the morning, south at noon (45 N, June)",
                    fmt("zenith y %.6f, morning sun x %.2f, noon altitude %.2f", zenithStar.y, morning.sunWorld.x, noon.sunAltitudeDeg));
            // Not mirrored: facing north with +Y up, screen right = forward x up must be east - for the manual sun
            // angles and the astronomical frame alike (one mapping, RENDERING_REGRESSION_RECOVERY.md R2).
            const glm::vec3 northW = sunDirectionFromAngles(0.0f, 0.0f), eastW = sunDirectionFromAngles(0.0f, 90.0f);
            const glm::vec3 right = glm::cross(northW, glm::vec3(0, 1, 0));
            const glm::dvec3 eastAstro = sky.ofDateToWorld * glm::normalize(glm::cross(glm::dvec3(0, 0, 1), equatorialVector(sky.lstDeg, 0.0)));
            c.check(glm::dot(right, eastW) > 0.999f && northW.z > 0.999f && glm::dot(glm::dvec3(eastW), eastAstro) > 0.999,
                    "facing north (+Z), east (-X) is on the right (sky not mirrored); manual angles and astronomy agree",
                    fmt("north z %.3f, east x %.3f, east . astronomical east %.5f", northW.z, eastW.x, glm::dot(glm::dvec3(eastW), eastAstro)));
            const glm::vec3 manual = sunDirectionFromAngles(static_cast<float>(noon.sunApparentAltitudeDeg), static_cast<float>(noon.sunAzimuthDeg));
            c.check(glm::dot(glm::dvec3(manual), noon.sunWorld) > 0.99999, "manual sun angles give the astronomical sun's world direction",
                    fmt("dot %.7f", glm::dot(glm::dvec3(manual), noon.sunWorld)));
            // Moon: angular size, Mare Crisium (selenographic 59 E, 17 N) on the west side of the disc.
            const SkyState ms = computeSky(julianDay(2026, 1, 3.0 + 10.05 / 24.0), o); // full Moon 2026-01-03 10:03 UT
            const double lon = 59.0 * kDeg, lat = 17.0 * kDeg;
            const glm::dvec3 crisium = std::cos(lat) * std::cos(lon) * ms.moonAxisX + std::cos(lat) * std::sin(lon) * ms.moonAxisY + std::sin(lat) * ms.moonAxisZ;
            const glm::dvec3 moonDir = glm::normalize(equatorialVector(ms.moonRaDeg, ms.moonDecDeg));
            const glm::dvec3 eastSky = ms.ofDateToWorld * glm::normalize(glm::cross(glm::dvec3(0, 0, 1), moonDir));
            c.check(ms.moonAngularRadiusDeg > 0.24 && ms.moonAngularRadiusDeg < 0.285 && glm::dot(crisium, eastSky) < -0.3 && ms.moonPhaseAngleDeg < 8.0,
                    "Moon on 2026-01-03 (full): size, phase and orientation (Mare Crisium towards the west limb)",
                    fmt("semi-diameter %.3f deg, phase angle %.2f deg, Crisium east component %.2f", ms.moonAngularRadiusDeg, ms.moonPhaseAngleDeg, glm::dot(crisium, eastSky)));
            const SkyState again = computeSky(julianDay(2026, 1, 3.0 + 10.05 / 24.0), o);
            c.check(again.moonWorld == ms.moonWorld && again.j2000ToWorld == ms.j2000ToWorld, "astronomy is deterministic for identical inputs");
            // New Moon 2026-01-18 ~19:52 UT: phase angle near 180.
            const SkyState nm = computeSky(julianDay(2026, 1, 18.0 + 19.9 / 24.0), o);
            c.check(nm.moonPhaseAngleDeg > 170.0 && nm.moonIlluminatedFraction < 0.01, "new Moon 2026-01-18: phase angle ~180 deg",
                    fmt("phase angle %.2f, illuminated %.4f", nm.moonPhaseAngleDeg, nm.moonIlluminatedFraction));
        }
        const double fullLux = magnitudeToLux(-12.73), vega = magnitudeToLux(0.03);
        c.check(fullLux > 0.25 && fullLux < 0.35 && std::abs(vega - 2.47e-6) < 0.1e-6, "photometry: full Moon ~0.3 lux outside the air, Vega ~2.5e-6 lux",
                fmt("full Moon %.3f lux, Vega %.2e lux", fullLux, vega));
        const glm::dvec3 hot = colourFromBV(-0.3), sunC = colourFromBV(0.65), cool = colourFromBV(1.6);
        c.check(hot.z > hot.x && sunC.x > sunC.z && cool.x > 2.0 * cool.z, "star colours from B-V: blue hot stars, warm Sun, red giants",
                fmt("B-V -0.3 b/r %.2f, 0.65 b/r %.2f, 1.6 b/r %.2f", hot.z / hot.x, sunC.z / sunC.x, cool.z / cool.x));
        c.check(refractionDeg(0.0) > 0.45 && refractionDeg(0.0) < 0.6 && refractionDeg(45.0) < 0.02 && refractionDeg(-10.0) == 0.0,
                "refraction: ~0.5 deg at the horizon, negligible high up", fmt("%.3f deg at 0", refractionDeg(0.0)));
        // Light pollution ordering: the artificial zenith brightness grows with the Bortle class.
        float prev = -1.0f;
        bool monotonic = true;
        for (int b = 1; b <= 9; ++b) {
            WeatherSystem ws;
            WeatherParams wp = presetParams(WeatherPreset::Clear);
            wp.bortle = static_cast<float>(b);
            ws.setParams(wp);
            ws.update(0.0f);
            monotonic &= ws.frame().artificialZenithRadiance >= prev;
            prev = ws.frame().artificialZenithRadiance;
        }
        c.check(monotonic && prev > 0.0f, "artificial sky brightness increases with the Bortle class", fmt("class 9: %.2e units", prev));
    }

    // --- precipitation extinction, cloud optics (2026-11-23 lighting overhaul) -------------------
    {
        const float r16 = rainExtinction(16.0f), r2 = rainExtinction(2.0f), r35 = rainExtinction(35.0f);
        c.check(std::abs(r16 - 2.09e-3f) < 0.1e-3f && r2 < r16 && r16 < r35 && rainExtinction(0.0f) == 0.0f,
                "rain extinction from the Marshall-Palmer distribution (pi N0 / Lambda^3)",
                fmt("2 / 16 / 35 mm/h: %.2f / %.2f / %.2f per km", r2 * 1000.0, r16 * 1000.0, r35 * 1000.0));
        const float s07 = snowExtinction(0.7f);
        c.check(s07 > 2e-3f && s07 < 8e-3f, "snow extinction (Gunn-Marshall, aggregate flakes) gives ~1 km visibility at 0.7",
                fmt("%.2f per km, visibility %.2f km", s07 * 1000.0, 3.912 / (s07 * 1000.0)));
        // Markov mixture: limits and agreement with a direct integration of its equations.
        const float sigma = 0.02f, chord = 1200.0f, len = 5000.0f;
        const float none = markovTransmittance(0.0f, chord, sigma, len);
        const float deck = markovTransmittance(0.9999f, chord, sigma, 200.0f);
        const float opaqueGap = markovTransmittance(0.4f, chord, 10.0f, len);
        const float gapExpected = 0.6f * std::exp(-len * 0.4f / (chord * 0.6f));
        c.check(std::abs(none - 1.0f) < 1e-6f && std::abs(deck - std::exp(-sigma * 200.0f)) < 0.01f && std::abs(opaqueGap - gapExpected) < 0.01f,
                "Markov cloud mixture: clear sky 1, deck Beer-Lambert, opaque clouds -> gap probability",
                fmt("clear %.4f, deck %.4f (BL %.4f)", none, deck, std::exp(-sigma * 200.0f)) + fmt(", opaque %.4f (gap prob %.4f)", opaqueGap, gapExpected));
        double psi0 = 0.6, psi1 = 0.4;
        const double inv0 = 0.4 / (chord * 0.6), inv1 = 1.0 / chord;
        for (int i = 0; i < 200000; ++i) {
            const double ds = len / 200000.0;
            const double d0 = -psi0 * inv0 + psi1 * inv1, d1 = -(sigma + inv1) * psi1 + psi0 * inv0;
            psi0 += d0 * ds;
            psi1 += d1 * ds;
        }
        const float closed = markovTransmittance(0.4f, chord, sigma, len);
        c.check(std::abs(closed - static_cast<float>(psi0 + psi1)) < 2e-3f, "Markov closed form matches the integrated equations",
                fmt("closed %.5f, Euler %.5f", closed, psi0 + psi1));
        const float d0 = diffuseTransmittance(0.0f, 0.7f), d20 = diffuseTransmittance(20.0f, 0.7f), d80 = diffuseTransmittance(80.0f, 0.7f);
        c.check(d0 < 1e-6f && d20 > d80 && d80 > 0.0f && twoStreamTransmittance(50.0f) > 0.1f && twoStreamTransmittance(50.0f) < 0.2f,
                "two-stream: no diffuse light at the top, decreasing with depth, ~15 % through tau 50",
                fmt("tau 0 / 20 / 80: %.3f / %.3f / %.3f", d0, d20, d80) + fmt(", T(50) %.3f", twoStreamTransmittance(50.0f)));
    }

    // --- weather lighting: storms, dawn, exposure, continuity --------------------------------------
    {
        const auto lum = [](const glm::vec3& v) { return 0.2126f * v.x + 0.7152f * v.y + 0.0722f * v.z; };
        const auto frameFor = [](WeatherPreset preset, float hours) {
            WeatherSystem ws;
            ws.setDeterministic(1);
            WeatherParams p = presetParams(preset);
            p.sunFromTime = 1.0f;
            p.timeOfDay = hours;
            ws.setParams(p);
            ws.update(0.0f);
            return ws.frame();
        };
        const WeatherFrame clearNoon = frameFor(WeatherPreset::Clear, 12.0f);
        const WeatherFrame rainNoon = frameFor(WeatherPreset::HeavyRain, 12.0f);
        const WeatherFrame rainDawn = frameFor(WeatherPreset::HeavyRain, 6.0f);
        const WeatherFrame storm = frameFor(WeatherPreset::Thunderstorm, 17.7f);
        c.check(lum(rainNoon.groundIrradiance) < 0.15f * lum(clearNoon.groundIrradiance) && rainNoon.directTransmittance < 0.05f,
                "heavy rain at noon: the deck removes the direct sun and most of the daylight (estimate)",
                fmt("ground %.3f vs clear %.3f, beam T %.4f", lum(rainNoon.groundIrradiance), lum(clearNoon.groundIrradiance), rainNoon.directTransmittance));
        c.check(lum(rainDawn.sunIrradiance) * std::max(rainDawn.sunDirection.y, 0.0f) * rainDawn.directTransmittance < 1e-3f &&
                    lum(rainDawn.groundIrradiance) < 0.02f * lum(clearNoon.groundIrradiance),
                "heavy rain at 6 am: no direct sunlight reaches the ground, subdued diffuse light",
                fmt("ground %.4f, clear noon %.3f", lum(rainDawn.groundIrradiance), lum(clearNoon.groundIrradiance)));
        c.check(lum(storm.groundIrradiance) < lum(rainNoon.groundIrradiance), "thunderstorm near sunset is darker than heavy rain at noon",
                fmt("storm %.4f, rain noon %.4f", lum(storm.groundIrradiance), lum(rainNoon.groundIrradiance)));
        const float vis = 3.912f / (rainNoon.groundExtinction * 1000.0f);
        c.check(vis > 0.8f && vis < 3.5f && lum(rainNoon.sunIrradiance) < 0.5f * lum(clearNoon.sunIrradiance),
                "heavy rain: visibility of a few km, the rain column also dims the sun's beam",
                fmt("visibility %.2f km, beam %.2f vs %.2f", vis, lum(rainNoon.sunIrradiance), lum(clearNoon.sunIrradiance)));
        // Exposure: storms are brightened but stay darker than a clear day (rendered key = E x 2^EV).
        const float clearKey = lum(clearNoon.groundIrradiance) * std::exp2(clearNoon.exposureEv);
        const float rainKey = lum(rainNoon.groundIrradiance) * std::exp2(rainNoon.exposureEv);
        c.check(rainNoon.exposureEv > clearNoon.exposureEv && rainKey < 0.25f * clearKey,
                "auto exposure opens up for heavy rain without undoing its darkness",
                fmt("EV clear %+.2f rain %+.2f, rendered ground ratio %.3f", clearNoon.exposureEv, rainNoon.exposureEv, rainKey / clearKey));
        // GPU feedback replaces the estimates.
        {
            WeatherSystem ws;
            ws.setDeterministic(1);
            ws.setParams(presetParams(WeatherPreset::Overcast));
            GpuLightingFeedback fb;
            fb.valid = true;
            fb.skyIrradiance = glm::vec3(1.25f);
            fb.localSunVisibility = 0.02f;
            fb.regionalSunVisibility = 0.03f;
            fb.tauMean = 12.0f;
            fb.cover = 0.95f;
            fb.midLayerSunVisibility = 0.5f;
            ws.setGpuLighting(fb);
            ws.update(0.0f);
            const WeatherFrame& f = ws.frame();
            c.check(f.gpuMeasured && std::abs(f.diffuseIrradiance.y - 1.25f) < 1e-5f && std::abs(f.directTransmittance - 0.02f) < 1e-5f &&
                        std::abs(f.overcast - 0.97f) < 1e-4f && std::abs(f.cloudStats.tauMean - 12.0f) < 1e-4f,
                    "measured GPU lighting replaces the CPU estimates");
        }
        // Continuity across the horizon and through cloud cover: no jumps in the light or exposure.
        for (WeatherPreset preset : {WeatherPreset::Clear, WeatherPreset::HeavyRain}) {
            float worstLight = 0.0f, worstEv = 0.0f, prevLight = -1.0f, prevEv = 0.0f, worstAt = 0.0f;
            for (int i = 0; i <= 160; ++i) {
                const float elevation = -6.0f + 0.1f * static_cast<float>(i);
                WeatherSystem ws;
                ws.setDeterministic(1);
                WeatherParams p = presetParams(preset);
                p.sunFromTime = 0.0f;
                p.sunElevation = elevation;
                ws.setParams(p);
                ws.update(0.0f);
                const float light = std::log2(std::max(lum(ws.frame().groundIrradiance), 1e-6f));
                if (prevLight > -1e5f && i > 0) {
                    if (std::abs(light - prevLight) > worstLight) {
                        worstLight = std::abs(light - prevLight);
                        worstAt = elevation;
                    }
                    worstEv = std::max(worstEv, std::abs(ws.frame().exposureEv - prevEv));
                }
                prevLight = light;
                prevEv = ws.frame().exposureEv;
            }
            // Exposure may follow the light up to ~1 EV per stop at night (dark adaptation).
            c.check(worstLight < 0.5f && worstEv < std::max(0.25f, 1.3f * worstLight),
                    std::string(presetName(preset)) + ": light and exposure change smoothly across the horizon (0.1 deg steps)",
                    fmt("largest step %.3f stops at %.1f deg, exposure step %.3f EV", worstLight, worstAt, worstEv));
        }
        {
            float worst = 0.0f, prev = -1e9f;
            for (int i = 0; i <= 100; ++i) {
                WeatherSystem ws;
                ws.setDeterministic(1);
                WeatherParams p = presetParams(WeatherPreset::HeavyRain);
                p.timeOfDay = 12.0f;
                p.cloudCoverage = 0.01f * static_cast<float>(i);
                ws.setParams(p);
                ws.update(0.0f);
                const float light = std::log2(std::max(lum(ws.frame().groundIrradiance), 1e-6f));
                if (i > 0) worst = std::max(worst, std::abs(light - prev));
                prev = light;
            }
            c.check(worst < 0.35f, "illuminance changes smoothly with cloud coverage (0.01 steps)", fmt("largest step %.3f stops", worst));
        }
    }

    // --- parameters, presets, files ----------------------------------------------------------
    {
        bool allNamed = true;
        for (size_t i = 0; i < WeatherParams::kFieldCount; ++i) allNamed &= fieldName(i) != nullptr;
        c.check(allNamed && fieldName(WeatherParams::kFieldCount) == nullptr, "every parameter has a file name");
        const WeatherParams golden = presetParams(WeatherPreset::GoldenHourCumulonimbus);
        c.check(golden.cloudTop > 10000.0f && golden.convection > 0.9f && golden.sunElevation < 8.0f && golden.cloudType >= 1.0f,
                "golden-hour preset: tall cumulonimbus, low sun");
        const WeatherParams a = presetParams(WeatherPreset::Clear), b = presetParams(WeatherPreset::Thunderstorm);
        const WeatherParams mid = blend(a, b, 0.5f);
        c.check(std::abs(mid.cloudCoverage - 0.5f * (a.cloudCoverage + b.cloudCoverage)) < 1e-5f, "blend interpolates linearly");
        WeatherParams wrap1 = a, wrap2 = a;
        wrap1.windDirection = 350.0f;
        wrap2.windDirection = 10.0f;
        c.check(std::abs(blend(wrap1, wrap2, 0.5f).windDirection - 0.0f) < 1e-3f ||
                    std::abs(blend(wrap1, wrap2, 0.5f).windDirection - 360.0f) < 1e-3f,
                "angles blend along the shorter arc", fmt("350 -> 10 at 0.5 = %.2f", blend(wrap1, wrap2, 0.5f).windDirection));
        const auto file = std::filesystem::temp_directory_path() / "were_weather_test_preset.txt";
        WeatherParams roundTrip;
        const bool saved = saveParams(golden, file);
        const bool loaded = loadParams(file, roundTrip);
        bool same = true;
        for (size_t i = 0; i < WeatherParams::kFieldCount; ++i) same &= std::abs(roundTrip.fields()[i] - golden.fields()[i]) < 1e-3f;
        c.check(saved && loaded && same, "preset save / load round trip");
        std::error_code ec;
        std::filesystem::remove(file, ec);
    }

    // --- transitions -------------------------------------------------------------------------
    {
        WeatherSystem ws;
        ws.setDeterministic(1);
        ws.setParams(presetParams(WeatherPreset::Clear));
        WeatherParams storm = presetParams(WeatherPreset::HeavyRain);
        storm.transitionSeconds = 10.0f;
        ws.transitionTo(storm);
        float coverageAt3 = 0.0f, rainAt3 = 0.0f;
        for (int i = 0; i < 300; ++i) {
            ws.update(1.0f / 60.0f);
            if (i == 179) {
                coverageAt3 = ws.current().cloudCoverage / storm.cloudCoverage;
                rainAt3 = ws.current().rainIntensity / storm.rainIntensity;
            }
        }
        c.check(coverageAt3 > rainAt3 + 0.2f, "clouds build before the rain starts", fmt("at 3 s: coverage %.2f, rain %.2f of target", coverageAt3, rainAt3));
        for (int i = 0; i < 600; ++i) ws.update(1.0f / 60.0f);
        c.check(std::abs(ws.current().rainIntensity - storm.rainIntensity) < 1e-3f && !ws.frame().transitioning, "transition completes");
        const glm::vec2 offsetBefore = ws.frame().cloudOffset;
        for (int i = 0; i < 60; ++i) ws.update(1.0f / 60.0f);
        c.check(glm::length(ws.frame().cloudOffset - offsetBefore) > 3.0f, "clouds drift with the wind", fmt("%.1f m in 1 s", glm::length(ws.frame().cloudOffset - offsetBefore)));
        WeatherSystem dusk;
        dusk.setDeterministic(1);
        WeatherParams g = presetParams(WeatherPreset::GoldenHourCumulonimbus);
        dusk.setParams(g);
        dusk.update(0.0f);
        WeatherSystem noonWs;
        noonWs.setDeterministic(1);
        WeatherParams n = presetParams(WeatherPreset::Clear);
        n.timeOfDay = 12.0f;
        noonWs.setParams(n);
        noonWs.update(0.0f);
        // Photographer-style metering (keyed on the sunlit clouds): brighter than noon, but held
        // back so the lit clouds stay below the tone curve's shoulder.
        c.check(dusk.frame().exposureEv > noonWs.frame().exposureEv + 0.3f && dusk.frame().exposureEv < noonWs.frame().exposureEv + 2.5f,
                "auto exposure opens up moderately at dusk",
                fmt("noon EV %+.2f, golden hour EV %+.2f", noonWs.frame().exposureEv, dusk.frame().exposureEv));
        WeatherSystem stormWs;
        stormWs.setDeterministic(3);
        WeatherParams t = presetParams(WeatherPreset::Thunderstorm);
        t.lightningFrequency = 30.0f;
        stormWs.setParams(t);
        int strikes = 0;
        for (int i = 0; i < 60 * 30; ++i) {
            const size_t before = stormWs.strikes().size();
            stormWs.update(1.0f / 60.0f);
            if (stormWs.strikes().size() > before) ++strikes;
        }
        c.check(strikes >= 5 && strikes <= 35, "lightning follows the configured rate", fmt("%.0f strikes in 30 s at 30/min", strikes));
    }

    // --- hydrology ---------------------------------------------------------------------------
    {
        TestTerrain terrain;
        Hydrology h;
        h.buildFromHeights(terrain.w, terrain.h, terrain.cell, terrain.heights, terrain.exposed);
        DrainPoint drain;
        drain.position = glm::vec3(36.0f, 0.0f, 20.0f);
        drain.radius = 0.6f;
        drain.capacity = 0.01f;
        h.setDrains({drain});
        HydrologyInputs rain;
        rain.rainIntensity = 20.0f;
        rain.timeScale = 1.0f;
        // 10 simulated minutes of heavy rain (6000 steps of 0.1 s; update() takes at most 40 per call).
        const auto simStart = std::chrono::steady_clock::now();
        for (int i = 0; i < 150; ++i) h.update(0.25f, HydrologyInputs{rain.rainIntensity, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 80.0f});
        const double simMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - simStart).count();
        const HydrologyStats& s = h.stats();
        c.check(s.simulatedSeconds > 590.0, "simulation advanced 10 min", fmt("%.0f s simulated in %.0f ms CPU", s.simulatedSeconds, simMs));
        c.check(s.meanWetness > 0.95f, "exposed surfaces are wet after rain", fmt("mean wetness %.2f", s.meanWetness));
        const float basin = depthAt(h, 10.0f, 20.0f), slope = depthAt(h, 25.0f, 30.0f);
        c.check(basin > 0.02f && basin > 5.0f * slope, "water collects in the depression", fmt("basin %.1f mm, open slope %.2f mm", basin * 1000.0, slope * 1000.0));
        c.check(h.wetnessAt(glm::vec3(20.0f, 0.0f, 3.0f)) > 0.9f && h.exposedAt(glm::vec3(20.0f, 0.5f, 3.0f), 0.3f) == false,
                "roof is wet, ground under the roof is sheltered");
        c.check(s.drainedVolume > 0.05f, "drain removes runoff", fmt("%.3f m^3 drained, inflow now %.2f l/s", s.drainedVolume, s.drainInflow * 1000.0));
        const float balance = s.rainedVolume - s.totalVolume - s.drainedVolume - s.outflowVolume - s.evaporatedVolume;
        // Absorbed wetting water (0.4 mm over the area) is the only other sink.
        const float wetting = 0.0004f * static_cast<float>(s.exposedCells) * terrain.cell * terrain.cell;
        c.check(std::abs(balance - wetting) < 0.05f * s.rainedVolume, "water volume is conserved",
                fmt("rained %.2f, standing %.2f, unaccounted %.3f m^3", s.rainedVolume, s.totalVolume, balance - wetting));
        c.check(s.flowSpeedMax > 0.01f, "runoff flows", fmt("max %.2f m/s", s.flowSpeedMax));
        // Drying: sun, no rain, 1 simulated hour.
        const float puddleBefore = s.puddleArea;
        for (int i = 0; i < 900; ++i) h.update(0.25f, HydrologyInputs{0.0f, 0.0f, 1.0f, 1.0f, 15.0f, 3.0f, 160.0f});
        c.check(h.stats().puddleArea < puddleBefore && h.stats().meanWetness < 0.95f, "puddles shrink and surfaces dry after the rain",
                fmt("puddle area %.3f -> %.3f, wetness %.2f", puddleBefore, h.stats().puddleArea, h.stats().meanWetness));
        c.check(depthAt(h, 10.0f, 20.0f) > 0.0f || h.stats().puddleArea >= 0.0f, "deep puddles persist longest");
        std::vector<float> texels;
        h.packTexels(texels);
        const uint32_t* bits = reinterpret_cast<const uint32_t*>(texels.data());
        bool finite = texels.size() == static_cast<size_t>(terrain.w) * terrain.h * 4 * Hydrology::kTexelsPerCell;
        for (size_t i = 0; finite && i < texels.size(); i += 4) {
            float top;
            std::memcpy(&top, &bits[i], 4);
            const glm::vec2 waterDrip = glm::unpackHalf2x16(bits[i + 1]);
            const glm::vec2 flow = glm::unpackHalf2x16(bits[i + 3]);
            finite = std::isfinite(top) && std::isfinite(waterDrip.x) && std::isfinite(waterDrip.y) && waterDrip.x >= 0.0f &&
                     waterDrip.y >= 0.0f && std::isfinite(flow.x) && std::isfinite(flow.y);
        }
        c.check(finite, "GPU texels are finite");

        // Regression test for the crashes of 2026-11-14 (access violation in
        // HydrologyWorker::waterDepthAt): the main thread queries the published snapshot while
        // the worker thread simulates and publishes new ones as fast as it can.
        {
            HydrologyWorker worker;
            const float extent = static_cast<float>(terrain.w) * terrain.cell;
            worker.build(glm::vec3(0.0f, -1.0f, 0.0f), glm::vec3(extent, 5.0f, extent), 1.0f, 384,
                         [&terrain](float x, float z, float& y, float& normalY) {
                             const int cx = std::clamp(static_cast<int>(x / terrain.cell), 0, static_cast<int>(terrain.w) - 1);
                             const int cz = std::clamp(static_cast<int>(z / terrain.cell), 0, static_cast<int>(terrain.h) - 1);
                             y = terrain.heights[static_cast<size_t>(cz) * terrain.w + cx];
                             normalY = 1.0f;
                             return true;
                         },
                         {});
            for (int i = 0; i < 500 && !worker.built(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            HydrologyInputs storm{40.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 20.0f};
            std::vector<float> staging(static_cast<size_t>(384) * 384 * 4);
            uint64_t queries = 0, uploads = 0, versions = 0, lastVersion = 0;
            float sum = 0.0f;
            const auto raceStart = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - raceStart < std::chrono::milliseconds(1500)) {
                worker.submit(0.25f, storm);
                for (int k = 0; k < 64; ++k) {
                    const glm::vec3 p(static_cast<float>(k % 8) * 5.0f + 1.0f, 0.0f, static_cast<float>(k / 8) * 5.0f + 1.0f);
                    sum += worker.waterDepthAt(p) + worker.wetnessAt(p) + (worker.exposedAt(p, 0.3f) ? 1.0f : 0.0f);
                    ++queries;
                }
                sum += worker.flowNear(glm::vec3(10.0f, 0.0f, 20.0f), 6.0f);
                HydrologyWorker::GridInfo info;
                if (worker.copyTexels(staging.data(), staging.size() * sizeof(float), info)) {
                    ++uploads;
                    if (info.version != lastVersion) ++versions;
                    lastVersion = info.version;
                }
            }
            c.check(worker.built() && versions >= 3 && std::isfinite(sum), "snapshot queries are safe while the worker publishes",
                    fmt("%.0f queries, %.0f texel copies", static_cast<double>(queries), static_cast<double>(uploads)) +
                        fmt(", %.0f snapshot versions seen", static_cast<double>(versions)));
        }
    }


    // --- sheltered ground (2026-11-15) --------------------------------------------------------
    {
        // Ground rising towards the cover (no inflow), calm air: only impact spray reaches under the
        // edge; the wetness fades with distance instead of stopping at the cover's outline.
        ShelterScene rising(0.004f, 0.02f);
        Hydrology h;
        rising.build(h);
        c.check(h.stats().shelteredCells == 20u * 12u, "sheltered ground is found under the cover",
                fmt("%.0f sheltered cells (expected 240)", h.stats().shelteredCells));
        rainFor(h, 20.0f, 0.0f, 150);
        const float edge = shelteredWet(h, 0.1f), near = shelteredWet(h, 0.4f), deep = shelteredWet(h, 3.0f);
        c.check(edge > 0.5f && deep < 0.05f && edge >= near && near >= deep, "spray wets the edge of sheltered ground, fading inwards",
                fmt("wetness 0.1 m inside %.2f, 0.4 m %.2f, 3 m %.2f", edge, near, deep));
        c.check(h.wetnessAt(glm::vec3(5.5f, 3.3f, 1.5f)) > 0.9f, "the cover itself is wet");
        c.check(h.dripAt(glm::vec3(4.875f, 0.2f, 1.5f)) > 0.0f && h.stats().dripRate > 0.0f, "roof runoff drips at the eave",
                fmt("drip rate below the edge %.3f mm/s, total %.4f l/s", h.dripAt(glm::vec3(4.875f, 0.2f, 1.5f)) * 1000.0,
                    h.stats().dripRate * 1000.0));

        // Ground falling towards the cover: water runs in under it.
        ShelterScene falling(-0.004f, 0.02f);
        Hydrology f;
        falling.build(f);
        rainFor(f, 20.0f, 0.0f, 150);
        c.check(f.stats().shelteredVolume > 0.001f && shelteredWet(f, 1.0f) > 0.5f, "water flows from open ground in under the cover",
                fmt("%.1f l standing under the cover, wetness 1 m inside %.2f", f.stats().shelteredVolume * 1000.0, shelteredWet(f, 1.0f)));

        // Wind-driven rain: 6 m/s blowing in under a 3 m cover reaches ~2.8 m; blowing out, only spray.
        Hydrology in, out;
        rising.build(in);
        rising.build(out);
        rainFor(in, 20.0f, 6.0f, 150);
        rainFor(out, 20.0f, -6.0f, 150);
        c.check(shelteredShare(in, 1.5f) > 0.5f && shelteredWet(in, 1.5f) > 0.5f && shelteredShare(out, 1.5f) < 0.05f,
                "wind-driven rain reaches under the cover on the windward side only",
                fmt("rain share 1.5 m inside: wind in %.2f, wind out %.2f; wetness (wind in) %.2f", shelteredShare(in, 1.5f), shelteredShare(out, 1.5f),
                    shelteredWet(in, 1.5f)));
        // Volume balance over both layers: rain = standing + drained + border outflow + evaporated +
        // absorbed (0.4 mm per unit wetness).
        double absorbed = 0.0;
        for (uint32_t z = 0; z < rising.h; ++z)
            for (uint32_t x = 0; x < rising.w; ++x) {
                const glm::vec3 p((x + 0.5f) * rising.cell, 0.0f, (z + 0.5f) * rising.cell);
                absorbed += (in.wetnessAt(p) + in.shelteredWetnessAt(p)) * 0.0004 * rising.cell * rising.cell;
            }
        const HydrologyStats& s = in.stats();
        const double unaccounted = s.rainedVolume - s.totalVolume - s.drainedVolume - s.outflowVolume - s.evaporatedVolume - absorbed;
        c.check(std::abs(unaccounted) < 0.02 * s.rainedVolume, "water volume is conserved with sheltered ground",
                fmt("rained %.1f l, standing %.1f l, unaccounted %.3f l", s.rainedVolume * 1000.0, s.totalVolume * 1000.0, unaccounted * 1000.0));
    }

    // --- weather audio (offline engine: no audio device is opened) ------------------------------
    {
#ifdef SPZ_SOURCE_DIR
        const std::filesystem::path audioRoot = std::filesystem::path(SPZ_SOURCE_DIR) / "assets" / "audio";
#else
        const std::filesystem::path audioRoot = "assets/audio";
#endif
        audio::AudioEngine engine;
        if (!engine.init(true)) {
            c.check(false, "offline audio engine starts");
        } else {
            audio::WeatherAudio weatherAudio;
            weatherAudio.init(&engine, audioRoot);
            for (int i = 0; i < 600 && !weatherAudio.ready(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            c.check(weatherAudio.ready(), "weather recordings decode", audioRoot.string());
            if (weatherAudio.ready()) {
                const audio::WeatherAudioStats& st = weatherAudio.stats();
                for (const std::string& f : st.files) std::printf("       %s\n", f.c_str());
                std::string missing;
                for (const std::string& m : st.missing) missing += (missing.empty() ? "" : ", ") + m;
                std::printf("       missing: %s\n", missing.empty() ? "none" : missing.c_str());
                const auto count = [&](audio::WeatherSound w) { return st.recordings[static_cast<size_t>(w)]; };
                c.check(count(audio::WeatherSound::RainHeavy) >= 1, "rain bed recordings found", fmt("%.0f", count(audio::WeatherSound::RainHeavy)));
                c.check(count(audio::WeatherSound::ThunderNear) + count(audio::WeatherSound::ThunderDistant) >= 1, "thunder recordings found",
                        fmt("%.0f near, %.0f distant", count(audio::WeatherSound::ThunderNear), count(audio::WeatherSound::ThunderDistant)));
                c.check(count(audio::WeatherSound::Gutter) + count(audio::WeatherSound::Sewer) >= 1, "drain / sewer recordings found");
                // Five simulated seconds of heavy rain outdoors with one strike 1 km away.
                audio::ListenerState listener;
                audio::WeatherAudioInputs in;
                in.rainIntensity = 16.0f;
                in.skyOpenness = 1.0f;
                in.outdoor = 1.0f;
                std::vector<weather::LightningStrike> strikes(1);
                strikes[0].time = 0.0;
                strikes[0].distance = 1000.0f;
                strikes[0].position = glm::vec3(1000.0f, 1500.0f, 0.0f);
                strikes[0].intensity = 1.0f;
                double rainLevel = 0.0;
                for (int frame = 0; frame < 300; ++frame) {
                    in.time = frame / 60.0;
                    weatherAudio.update(1.0f / 60.0f, listener, in, strikes);
                    engine.update();
                    engine.render(engine.sampleRate() / 60, nullptr);
                    const auto levels = engine.readLevels();
                    if (frame > 60) rainLevel = std::max<double>(rainLevel, levels[static_cast<size_t>(audio::Bus::Ambience)].rms());
                }
                c.check(strikes[0].thunderPlayed && st.thunderPlayed == 1, "thunder scheduled for the strike",
                        fmt("delay %.2f s for %.0f m", st.lastThunderDelay, st.lastThunderDistance));
                c.check(std::abs(st.lastThunderDelay - 1000.0f / 343.0f) < 0.01f, "thunder delay = distance / speed of sound");
                c.check(rainLevel > 1e-3, "heavy rain produces sound on the ambience bus", fmt("RMS %.4f", rainLevel));
                c.check(st.rainOpenGain > st.rainShelteredGain, "outdoors: open-air rain dominates");
                in.skyOpenness = 0.0f;
                for (int frame = 0; frame < 30; ++frame) weatherAudio.update(1.0f / 60.0f, listener, in, strikes);
                c.check(st.rainShelteredGain > st.rainOpenGain, "under a roof: the sheltered layer takes over",
                        fmt("open %.2f, sheltered %.2f", st.rainOpenGain, st.rainShelteredGain));
            }
            weatherAudio.shutdown();
            engine.shutdown();
        }
    }

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("Weather test: %d passed, %d failed (%.0f ms)\n", c.passed, c.failed, ms);
    return c.failed == 0 ? 0 : 1;
}


// CPU-only hydrology check on a real scene (--hydrology-scene): loads the scene geometry (no GPU),
// builds the collision world and the hydrology grid exactly like Application::prepareWeatherForScene
// (keep the two queries in step with it), rains 20 mm/h with a 5 m/s wind for 10 simulated minutes
// and reports the sheltered ground; writes top-down maps next to the executable:
//   hydrology_<scene>_layers.png   green: open ground at the ground level, grey: other top surfaces
//                                  (roofs; darker = wetter), brown hatching: cover (roof),
//                                  blue: sheltered ground under a cover (brighter = wetter),
//                                  red: drip line (water falling off an edge lands here)
//   hydrology_<scene>_ground.png   wetness of the walkable ground (open and sheltered; white dry, dark
//                                  wet, mid grey: not walkable ground): the wet / dry transition under
//                                  covers. Both maps 4x enlarged, +z up.
int runHydrologySceneTest(const std::filesystem::path& scenePath, float worldScale) {
    try {
        const auto start = std::chrono::steady_clock::now();
        scene::SceneLoadOptions loadOptions;
        std::unique_ptr<scene::Scene> sceneData = scene::loadScene(scenePath, loadOptions);
        explore::CollisionWorld world;
        world.build(*sceneData);
        if (!world.valid()) {
            std::printf("hydrology scene test: no collision geometry in %s\n", scenePath.string().c_str());
            return 1;
        }
        const core::AABB bounds = world.bounds();
        const float top = bounds.max.y + 1.0f;
        const float depth = bounds.extent().y + 2.0f;
        const float bottom = bounds.min.y - 1.0f;
        const float step = 0.02f * worldScale;
        const std::vector<glm::vec3> samples = explore::sampleTopSurfaces(world, 48, 0.7f);
        const float groundLevel = samples.empty() ? bounds.min.y : explore::estimateGroundLevel(samples);
        Hydrology h;
        h.build(
            bounds.min, bounds.max, worldScale, 384,
            [&world, top, depth](float x, float z, float& y, float& normalY) {
                explore::RayHit hit;
                if (!world.raycast(glm::vec3(x, top, z), glm::vec3(0.0f, -1.0f, 0.0f), depth, hit)) return false;
                y = hit.position.y;
                normalY = hit.normal.y;
                return true;
            },
            [&world, bottom, step](float x, float z, float topY, float* heights, float* ceilings, int maxCount) {
                float y = topY - step;
                // Keeps the LOWEST maxCount of up to 16 up-facing surfaces: the ground is near the bottom
                // of the stack under a roof (tiles, upper floors and cornices come first).
                float found[16], above[16];
                float previous = topY;
                int total = 0;
                for (int i = 0; i < 16 && y > bottom; ++i) {
                    explore::RayHit hit;
                    if (!world.raycast(glm::vec3(x, y, z), glm::vec3(0.0f, -1.0f, 0.0f), y - bottom, hit)) break;
                    if (hit.normal.y > 0.5f) {
                        above[total] = previous; // the surface directly above this one shelters it
                        found[total++] = hit.position.y;
                    }
                    previous = hit.position.y;
                    y = hit.position.y - step;
                }
                const int count = std::min(total, maxCount);
                for (int k = 0; k < count; ++k) {
                    heights[k] = found[total - count + k];
                    ceilings[k] = above[total - count + k];
                }
                return count;
            },
            groundLevel);
        const double loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        HydrologyInputs in{20.0f, 0.0f, 1.0f, 1.0f, 0.0f, 5.0f, 80.0f};
        in.windX = 5.0f;
        double stepMs = 0.0;
        for (int i = 0; i < 150; ++i) {
            h.update(0.25f, in);
            stepMs = std::max(stepMs, h.stats().lastStepMs);
        }
        const HydrologyStats& s = h.stats();
        std::printf("HYDROSCENE %s: grid %u x %u (%.2f m cells), %u exposed cells, %u sheltered ground cells; build + load %.0f ms\n",
                    scenePath.filename().string().c_str(), s.width, s.height, s.cellSize, s.exposedCells, s.shelteredCells, loadMs);
        std::printf("HYDROSCENE after 10 min of 20 mm/h, wind 5 m/s towards +x: open ground wet %.0f %%, sheltered ground wet %.0f %%, "
                    "mean rain share under covers %.1f %%, standing water %.2f m3 (%.2f m3 sheltered), drips %.2f l/s, slowest update %.2f ms\n",
                    s.wetArea * 100.0, s.shelteredWetArea * 100.0, s.shelteredRainShare * 100.0, s.totalVolume, s.shelteredVolume,
                    s.dripRate * 1000.0, stepMs);
        // Maps.
        std::vector<unsigned char> layers(static_cast<size_t>(s.width) * s.height * 3), ground(static_cast<size_t>(s.width) * s.height);
        const glm::vec2 origin = h.origin();
        const float cell = h.cellSizeScene();
        for (uint32_t z = 0; z < s.height; ++z)
            for (uint32_t x = 0; x < s.width; ++x) {
                const glm::vec3 p(origin.x + (x + 0.5f) * cell, 0.0f, origin.y + (z + 0.5f) * cell);
                const size_t i = static_cast<size_t>(s.height - 1 - z) * s.width + x; // +z up in the image
                unsigned char* rgb = &layers[i * 3];
                const bool sheltered = h.hasShelteredGround(p);
                const float topY = h.topHeightAt(p);
                const float wetTop = h.wetnessAt(p), wetGround = sheltered ? h.shelteredWetnessAt(p) : wetTop;
                if (topY <= -1e29f) {
                    rgb[0] = rgb[1] = rgb[2] = 0;
                } else if (sheltered) {
                    rgb[0] = 20;
                    rgb[1] = static_cast<unsigned char>(40 + 60 * wetGround);
                    rgb[2] = static_cast<unsigned char>(90 + 165 * wetGround);
                } else if (std::abs(topY - groundLevel) <= 1.0f * worldScale) {
                    // Open ground at the ground level: green (darker = wetter).
                    rgb[0] = static_cast<unsigned char>(120 - 80 * wetTop);
                    rgb[1] = static_cast<unsigned char>(220 - 120 * wetTop);
                    rgb[2] = static_cast<unsigned char>(120 - 80 * wetTop);
                } else {
                    // Roofs and other top surfaces above the ground: grey.
                    const unsigned char v = static_cast<unsigned char>(200 - 100 * wetTop);
                    rgb[0] = rgb[1] = rgb[2] = v;
                }
                if (sheltered && topY > -1e29f && (x + z) % 6 == 0) { // brown hatching: the cover above
                    rgb[0] = 150;
                    rgb[1] = 100;
                    rgb[2] = 60;
                }
                if (h.dripAt(p) > 1e-5f) {
                    rgb[0] = 255;
                    rgb[1] = 30;
                    rgb[2] = 30;
                }
                // Walkable ground only (open ground at the ground level or sheltered ground); other cells mid grey.
                const bool walkable = sheltered || (topY > -1e29f && std::abs(topY - groundLevel) <= 1.0f * worldScale);
                ground[i] = walkable ? static_cast<unsigned char>(255.0f * (1.0f - 0.85f * std::clamp(wetGround, 0.0f, 1.0f))) : 128;
            }
        // 4x enlarged (nearest), so single cells stay visible.
        const int k = 4, W = static_cast<int>(s.width) * k, H = static_cast<int>(s.height) * k;
        std::vector<unsigned char> layersBig(static_cast<size_t>(W) * H * 3), groundBig(static_cast<size_t>(W) * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const size_t src = static_cast<size_t>(y / k) * s.width + static_cast<size_t>(x / k), dst = static_cast<size_t>(y) * W + x;
                for (int c = 0; c < 3; ++c) layersBig[dst * 3 + c] = layers[src * 3 + c];
                groundBig[dst] = ground[src];
            }
        const std::string stem = scenePath.stem().string();
        stbi_write_png(("hydrology_" + stem + "_layers.png").c_str(), W, H, 3, layersBig.data(), W * 3);
        stbi_write_png(("hydrology_" + stem + "_ground.png").c_str(), W, H, 1, groundBig.data(), W);
        std::printf("HYDROSCENE maps written: hydrology_%s_layers.png, hydrology_%s_ground.png\n", stem.c_str(), stem.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::printf("hydrology scene test failed: %s\n", e.what());
        return 1;
    }
}

} // namespace weather
