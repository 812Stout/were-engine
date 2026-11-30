// Astronomy for the Were weather / sky system: absolute time, the Sun, the Moon (position, distance,
// phase, orientation / libration, brightness) and the transforms between celestial and world frames.
// CPU only, double precision; the GPU receives the resulting directions and matrices.
//
// Algorithms: J. Meeus, "Astronomical Algorithms", 2nd ed. (1998):
//   ch. 7   Julian day (Gregorian calendar)          ch. 12  sidereal time (IAU 1982 GMST)
//   ch. 21  precession (IAU 1976, J2000 -> of date)  ch. 22  nutation (main terms) and obliquity
//   ch. 25  Sun, low accuracy (~0.01 deg)            ch. 40  topocentric correction (observer on the geoid)
//   ch. 47  Moon, ELP-2000/82 truncated to the 32 largest longitude / distance and 28 latitude terms
//           (residual ~0.01 deg, ~100 km)            ch. 48  phase angle      ch. 53  optical libration, axis
// Delta T: Espenak & Meeus polynomial for 2005-2050. Refraction: Saemundsson (standard atmosphere).
// Lunar brightness: Allen's phase law V(alpha) = -12.73 + 0.026|alpha| + 4e-9 alpha^4 at mean distance.
//
// Frames and conventions (all right-handed):
//   equatorial  x towards the vernal equinox (RA 0), z towards the celestial north pole; "J2000" (ICRS-
//               aligned, the catalogue frame) or "of date" (precessed, the frame the Sun / Moon / sidereal
//               time are computed in)
//   ENU         east, north, up at the observer
//   world       Were: +Y up, NORTH = +Z, EAST = -X. This is the explicit scene <-> geographic mapping, and the
//               only one: astronomy (Sun, Moon, stars, Milky Way) and the manual sun angles
//               (atmosphere_model.h sunDirectionFromAngles) both use it. North = +Z is the engine's
//               documented convention from before the night sky ("azimuth 0 = +Z"); east = -X makes it a
//               proper rotation of ENU (the camera is right-handed: screen right = forward x up, so
//               facing north, east is on the right, as in reality). The pre-night-sky engine put east at
//               +X, a mirror image no real sky can follow, so sun paths keep their north-south placement
//               but lean the other way east-west. The first night-sky version (2026-11-23) used
//               north = -Z instead, which moved every preset's sun to the opposite side of the scene
//               (RENDERING_REGRESSION_RECOVERY.md, R2). An azimuth A (from north towards east) and
//               altitude h give world = (-cos h sin A, sin h, cos h cos A). WeatherParams::sunAzimuthOffset
//               rotates the whole sky about +Y (aligning a scene's "north").
// Angles: radians internally, degrees at the API boundary where named ...Deg.
#pragma once

#include <glm/glm.hpp>

#include <cmath>

namespace astro {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180.0;
constexpr double kAuKm = 149597870.7;
constexpr double kEarthRadiusKm = 6378.14;
constexpr double kMoonRadiusKm = 1737.4;
constexpr double kMoonMeanDistanceKm = 384400.0;

// Julian day of a Gregorian calendar date; 'day' may carry the fraction of the day (UT).
double julianDay(int year, int month, double day);
// Calendar date of a Julian day (inverse of julianDay).
void calendarDate(double jd, int& year, int& month, double& day);
// TT - UT in seconds.
double deltaTSeconds(double year);

struct Observer {
    double latitudeDeg = 45.0;
    double longitudeDeg = 0.0;  // east positive
    double elevationM = 0.0;
};

struct MoonOrientation {
    double librationLongitudeDeg = 0.0; // optical libration l (selenographic longitude of the sub-Earth point)
    double librationLatitudeDeg = 0.0;  // b
    double positionAngleDeg = 0.0;      // P, position angle of the Moon's axis (from celestial north towards east)
};

struct SkyState {
    double jdUt = 0.0, jde = 0.0;
    double gmstDeg = 0.0, gastDeg = 0.0, lstDeg = 0.0;   // sidereal times (apparent LST = GAST + longitude)
    double obliquityDeg = 0.0, nutationLongitudeDeg = 0.0;
    // Apparent geocentric positions, equinox of date.
    double sunRaDeg = 0.0, sunDecDeg = 0.0, sunDistanceAu = 1.0, sunLongitudeDeg = 0.0;
    double moonRaDeg = 0.0, moonDecDeg = 0.0, moonDistanceKm = kMoonMeanDistanceKm; // geocentric
    double moonLongitudeDeg = 0.0, moonLatitudeDeg = 0.0;
    // Topocentric Moon (as seen by the observer).
    double moonTopoRaDeg = 0.0, moonTopoDecDeg = 0.0, moonTopoDistanceKm = kMoonMeanDistanceKm;
    // Horizontal coordinates (true, i.e. without refraction) and apparent altitude (with refraction).
    double sunAltitudeDeg = 0.0, sunAzimuthDeg = 0.0, sunApparentAltitudeDeg = 0.0;
    double moonAltitudeDeg = 0.0, moonAzimuthDeg = 0.0, moonApparentAltitudeDeg = 0.0;
    double moonPhaseAngleDeg = 0.0;      // Sun - Moon - observer angle (0 = full)
    double moonIlluminatedFraction = 1.0;
    double moonElongationDeg = 0.0;      // Sun - observer - Moon angle
    bool moonWaxing = true;
    double moonAngularRadiusDeg = 0.259;  // topocentric semi-diameter
    double moonMagnitude = -12.7;        // apparent V (Allen's phase law, distances applied)
    MoonOrientation moonOrientation;
    // Directions and frames in WORLD coordinates (see header comment; sky rotation applied).
    glm::dvec3 sunWorld{0.0, 1.0, 0.0};   // apparent (refracted)
    glm::dvec3 moonWorld{0.0, 1.0, 0.0};  // apparent topocentric (refracted)
    glm::dvec3 sunFromMoonWorld{0.0, 1.0, 0.0}; // direction from the Moon to the Sun
    glm::dvec3 moonAxisX{1, 0, 0}, moonAxisY{0, 1, 0}, moonAxisZ{0, 0, 1}; // lunar body frame (X: 0 deg lon, Z: north pole)
    glm::dmat3 j2000ToWorld{1.0};         // catalogue directions (J2000 equatorial) -> world
    glm::dmat3 ofDateToWorld{1.0};
};

// Everything for one instant (UT as a Julian day) and observer. skyRotationDeg rotates the sky about
// world +Y (WeatherParams::sunAzimuthOffset). Deterministic: identical inputs give identical outputs.
SkyState computeSky(double jdUt, const Observer& observer, double skyRotationDeg = 0.0);

// --- building blocks (exposed for tests) --------------------------------------------------------------
// Low-accuracy apparent Sun: ecliptic longitude (deg), distance (AU); equinox of date.
void sunApparent(double jde, double& longitudeDeg, double& distanceAu);
// Moon (Meeus 47): geocentric ecliptic longitude / latitude of date (deg, nutation in longitude NOT
// applied) and distance (km).
void moonGeocentric(double jde, double& longitudeDeg, double& latitudeDeg, double& distanceKm);
void nutation(double jde, double& dPsiDeg, double& dEpsDeg);
double meanObliquityDeg(double jde);
double gmstDeg(double jdUt);
glm::dmat3 precessionJ2000ToDate(double jde);
// Equatorial (RA, Dec in degrees) of ecliptic coordinates with obliquity eps.
void eclipticToEquatorial(double lambdaDeg, double betaDeg, double epsDeg, double& raDeg, double& decDeg);
// Refraction (deg) to add to a true altitude (Saemundsson); fades out smoothly below -2 deg.
double refractionDeg(double trueAltitudeDeg);
MoonOrientation moonLibration(double jde, double moonLongitudeApparentDeg, double moonLatitudeDeg, double moonRaDeg,
                              double nutationLongitudeDeg, double trueObliquityDeg);
// Unit vector of RA / Dec (deg) in an equatorial frame.
glm::dvec3 equatorialVector(double raDeg, double decDeg);
// Rotation from an equatorial frame of date to world for local apparent sidereal time / latitude.
glm::dmat3 equatorialToWorld(double lstDeg, double latitudeDeg, double skyRotationDeg);

// Galactic <-> J2000 equatorial (IAU 1958 definition as used by Hipparcos): rows = galactic axes.
glm::dmat3 j2000ToGalactic();

// --- photometry ---------------------------------------------------------------------------------------
constexpr double kLuxPerUnit = 128000.0 / 24.0; // Were renderer units: top-of-atmosphere sun 24 units ~ 128 klux
constexpr double kLuxMagnitudeZero = 2.54e-6;   // illuminance of a V = 0 source outside the atmosphere (lux)
inline double magnitudeToLux(double v) { return kLuxMagnitudeZero * std::pow(10.0, -0.4 * v); }
// Linear-sRGB colour (luminance 1) of a star of colour index B-V (Ballesteros 2012 temperature, Planck
// spectrum integrated against CIE 1931 colour matching functions, D65 white).
glm::dvec3 colourFromBV(double bv);
// Linear-sRGB colour (luminance 1) of a blackbody at 'kelvin' (same integration).
glm::dvec3 colourFromTemperature(double kelvin);
// Surface brightness: mag / arcsec^2 -> cd/m^2 (L = 10.8e4 x 10^(-0.4 m)).
inline double magArcsec2ToCdm2(double m) { return 10.8e4 * std::pow(10.0, -0.4 * m); }

} // namespace astro
