#include "weather/astronomy.h"

#include <algorithm>
#include <cmath>

namespace astro {

namespace {

double norm360(double a) {
    a = std::fmod(a, 360.0);
    return a < 0.0 ? a + 360.0 : a;
}
double sind(double a) { return std::sin(a * kDeg); }
double cosd(double a) { return std::cos(a * kDeg); }
double centuries(double jd) { return (jd - 2451545.0) / 36525.0; }

// Meeus table 47.A: multiples of D, M, M', F; coefficients of sin (longitude, 1e-6 deg) and cos (distance, 1e-3 km).
struct LrTerm {
    int d, m, mp, f;
    double l, r;
};
constexpr LrTerm kLr[] = {
    {0, 0, 1, 0, 6288774, -20905355}, {2, 0, -1, 0, 1274027, -3699111}, {2, 0, 0, 0, 658314, -2955968}, {0, 0, 2, 0, 213618, -569925},
    {0, 1, 0, 0, -185116, 48888},     {0, 0, 0, 2, -114332, -3149},     {2, 0, -2, 0, 58793, 246158},   {2, -1, -1, 0, 57066, -152138},
    {2, 0, 1, 0, 53322, -170733},     {2, -1, 0, 0, 45758, -204586},    {0, 1, -1, 0, -40923, -129620}, {1, 0, 0, 0, -34720, 108743},
    {0, 1, 1, 0, -30383, 104755},     {2, 0, 0, -2, 15327, 10321},      {0, 0, 1, 2, -12528, 0},        {0, 0, 1, -2, 10980, 79661},
    {4, 0, -1, 0, 10675, -34782},     {0, 0, 3, 0, 10034, -23210},      {4, 0, -2, 0, 8548, -21636},    {2, 1, -1, 0, -7888, 24208},
    {2, 1, 0, 0, -6766, 30824},       {1, 0, -1, 0, -5163, -8379},      {1, 1, 0, 0, 4987, -16675},     {2, -1, 1, 0, 4036, -12831},
    {2, 0, 2, 0, 3994, -10445},       {4, 0, 0, 0, 3861, -11650},       {2, 0, -3, 0, 3665, 14403},     {0, 1, -2, 0, -2689, -7003},
    {2, 0, -1, 2, -2602, 0},          {2, -1, -2, 0, 2390, 10056},      {1, 0, 1, 0, -2348, 6322},      {2, -2, 0, 0, 2236, -9884},
};
// Meeus table 47.B: latitude (sin, 1e-6 deg).
struct BTerm {
    int d, m, mp, f;
    double b;
};
constexpr BTerm kB[] = {
    {0, 0, 0, 1, 5128122}, {0, 0, 1, 1, 280602}, {0, 0, 1, -1, 277693}, {2, 0, 0, -1, 173237}, {2, 0, -1, 1, 55413},
    {2, 0, -1, -1, 46271}, {2, 0, 0, 1, 32573},  {0, 0, 2, 1, 17198},   {2, 0, 1, -1, 9266},   {0, 0, 2, -1, 8822},
    {2, -1, 0, -1, 8216},  {2, 0, -2, -1, 4324}, {2, 0, 1, 1, 4200},    {2, 1, 0, -1, -3359},  {2, -1, -1, 1, 2463},
    {2, -1, 0, 1, 2211},   {2, -1, -1, -1, 2065},{0, 1, -1, -1, -1870}, {4, 0, -1, -1, 1828},  {0, 1, 0, 1, -1794},
    {0, 0, 0, 3, -1749},   {0, 1, -1, 1, -1565}, {1, 0, 0, 1, -1491},   {0, 1, 1, 1, -1475},   {0, 1, 1, -1, -1410},
    {0, 1, 0, -1, -1344},  {1, 0, 0, -1, -1335}, {0, 0, 3, 1, 1107},
};

void moonArguments(double T, double& Lp, double& D, double& M, double& Mp, double& F) {
    const double T2 = T * T, T3 = T2 * T, T4 = T3 * T;
    Lp = norm360(218.3164477 + 481267.88123421 * T - 0.0015786 * T2 + T3 / 538841.0 - T4 / 65194000.0);
    D = norm360(297.8501921 + 445267.1114034 * T - 0.0018819 * T2 + T3 / 545868.0 - T4 / 113065000.0);
    M = norm360(357.5291092 + 35999.0502909 * T - 0.0001536 * T2 + T3 / 24490000.0);
    Mp = norm360(134.9633964 + 477198.8675055 * T + 0.0087414 * T2 + T3 / 69699.0 - T4 / 14712000.0);
    F = norm360(93.2720950 + 483202.0175233 * T - 0.0036539 * T2 - T3 / 3526000.0 + T4 / 863310000.0);
}

glm::dvec3 safeNormalize(const glm::dvec3& v, const glm::dvec3& fallback) {
    const double l = glm::length(v);
    return l > 1e-12 ? v / l : fallback;
}

} // namespace

double julianDay(int year, int month, double day) {
    if (month <= 2) {
        year -= 1;
        month += 12;
    }
    const double A = std::floor(year / 100.0);
    const double B = 2.0 - A + std::floor(A / 4.0);
    return std::floor(365.25 * (year + 4716)) + std::floor(30.6001 * (month + 1)) + day + B - 1524.5;
}

void calendarDate(double jd, int& year, int& month, double& day) {
    jd += 0.5;
    const double Z = std::floor(jd), F = jd - Z;
    double A = Z;
    if (Z >= 2299161.0) {
        const double alpha = std::floor((Z - 1867216.25) / 36524.25);
        A = Z + 1.0 + alpha - std::floor(alpha / 4.0);
    }
    const double B = A + 1524.0;
    const double C = std::floor((B - 122.1) / 365.25);
    const double D = std::floor(365.25 * C);
    const double E = std::floor((B - D) / 30.6001);
    day = B - D - std::floor(30.6001 * E) + F;
    month = static_cast<int>(E < 14.0 ? E - 1.0 : E - 13.0);
    year = static_cast<int>(month > 2 ? C - 4716.0 : C - 4715.0);
}

double deltaTSeconds(double year) {
    if (year >= 2005.0 && year <= 2050.0) {
        const double t = year - 2000.0;
        return 62.92 + 0.32217 * t + 0.005589 * t * t;
    }
    const double u = (year - 1820.0) / 100.0;
    return -20.0 + 32.0 * u * u;
}

double gmstDeg(double jdUt) {
    const double T = centuries(jdUt);
    return norm360(280.46061837 + 360.98564736629 * (jdUt - 2451545.0) + 0.000387933 * T * T - T * T * T / 38710000.0);
}

void nutation(double jde, double& dPsiDeg, double& dEpsDeg) {
    const double T = centuries(jde);
    const double omega = 125.04452 - 1934.136261 * T;
    const double L = 280.4665 + 36000.7698 * T, Lp = 218.3165 + 481267.8813 * T;
    dPsiDeg = (-17.20 * sind(omega) - 1.32 * sind(2 * L) - 0.23 * sind(2 * Lp) + 0.21 * sind(2 * omega)) / 3600.0;
    dEpsDeg = (9.20 * cosd(omega) + 0.57 * cosd(2 * L) + 0.10 * cosd(2 * Lp) - 0.09 * cosd(2 * omega)) / 3600.0;
}

double meanObliquityDeg(double jde) {
    const double T = centuries(jde);
    return 23.0 + 26.0 / 60.0 + 21.448 / 3600.0 - (46.8150 * T + 0.00059 * T * T - 0.001813 * T * T * T) / 3600.0;
}

void sunApparent(double jde, double& longitudeDeg, double& distanceAu) {
    const double T = centuries(jde);
    const double L0 = norm360(280.46646 + 36000.76983 * T + 0.0003032 * T * T);
    const double M = norm360(357.52911 + 35999.05029 * T - 0.0001537 * T * T);
    const double e = 0.016708634 - 0.000042037 * T - 0.0000001267 * T * T;
    const double C = (1.914602 - 0.004817 * T - 0.000014 * T * T) * sind(M) + (0.019993 - 0.000101 * T) * sind(2 * M) + 0.000289 * sind(3 * M);
    const double trueLongitude = L0 + C, nu = M + C;
    distanceAu = 1.000001018 * (1.0 - e * e) / (1.0 + e * cosd(nu));
    const double omega = 125.04 - 1934.136 * T;
    longitudeDeg = norm360(trueLongitude - 0.00569 - 0.00478 * sind(omega));
}

void moonGeocentric(double jde, double& longitudeDeg, double& latitudeDeg, double& distanceKm) {
    const double T = centuries(jde);
    double Lp, D, M, Mp, F;
    moonArguments(T, Lp, D, M, Mp, F);
    const double E = 1.0 - 0.002516 * T - 0.0000074 * T * T;
    double sl = 0.0, sr = 0.0, sb = 0.0;
    for (const LrTerm& t : kLr) {
        const double arg = t.d * D + t.m * M + t.mp * Mp + t.f * F;
        const double e = std::abs(t.m) == 1 ? E : std::abs(t.m) == 2 ? E * E : 1.0;
        sl += t.l * e * sind(arg);
        sr += t.r * e * cosd(arg);
    }
    for (const BTerm& t : kB) {
        const double arg = t.d * D + t.m * M + t.mp * Mp + t.f * F;
        const double e = std::abs(t.m) == 1 ? E : std::abs(t.m) == 2 ? E * E : 1.0;
        sb += t.b * e * sind(arg);
    }
    const double A1 = 119.75 + 131.849 * T, A2 = 53.09 + 479264.290 * T, A3 = 313.45 + 481266.484 * T;
    sl += 3958.0 * sind(A1) + 1962.0 * sind(Lp - F) + 318.0 * sind(A2);
    sb += -2235.0 * sind(Lp) + 382.0 * sind(A3) + 175.0 * sind(A1 - F) + 175.0 * sind(A1 + F) + 127.0 * sind(Lp - Mp) - 115.0 * sind(Lp + Mp);
    longitudeDeg = norm360(Lp + sl / 1e6);
    latitudeDeg = sb / 1e6;
    distanceKm = 385000.56 + sr / 1000.0;
}

glm::dmat3 precessionJ2000ToDate(double jde) {
    const double t = centuries(jde);
    const double zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) / 3600.0 * kDeg;
    const double z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) / 3600.0 * kDeg;
    const double theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) / 3600.0 * kDeg;
    const double cz = std::cos(zeta), sz = std::sin(zeta), cZ = std::cos(z), sZ = std::sin(z), ct = std::cos(theta), st = std::sin(theta);
    // Rows of P (v_date = P v_J2000); glm is column-major, so build the transpose.
    const glm::dvec3 r0(cz * ct * cZ - sz * sZ, -sz * ct * cZ - cz * sZ, -st * cZ);
    const glm::dvec3 r1(cz * ct * sZ + sz * cZ, -sz * ct * sZ + cz * cZ, -st * sZ);
    const glm::dvec3 r2(cz * st, -sz * st, ct);
    return glm::transpose(glm::dmat3(r0, r1, r2));
}

void eclipticToEquatorial(double lambdaDeg, double betaDeg, double epsDeg, double& raDeg, double& decDeg) {
    raDeg = norm360(std::atan2(sind(lambdaDeg) * cosd(epsDeg) - std::tan(betaDeg * kDeg) * sind(epsDeg), cosd(lambdaDeg)) / kDeg);
    decDeg = std::asin(sind(betaDeg) * cosd(epsDeg) + cosd(betaDeg) * sind(epsDeg) * sind(lambdaDeg)) / kDeg;
}

double refractionDeg(double trueAltitudeDeg) {
    const double h = std::max(trueAltitudeDeg, -2.0);
    const double arcmin = 1.02 / std::tan((h + 10.3 / (h + 5.11)) * kDeg);
    const double fade = std::clamp((trueAltitudeDeg + 6.0) / 4.0, 0.0, 1.0);
    return arcmin / 60.0 * fade * fade * (3.0 - 2.0 * fade);
}

glm::dvec3 equatorialVector(double raDeg, double decDeg) {
    return glm::dvec3(cosd(decDeg) * cosd(raDeg), cosd(decDeg) * sind(raDeg), sind(decDeg));
}

glm::dmat3 equatorialToWorld(double lstDeg, double latitudeDeg, double skyRotationDeg) {
    const double cl = cosd(lstDeg), sl = sind(lstDeg), cp = cosd(latitudeDeg), sp = sind(latitudeDeg);
    const glm::dvec3 up(cp * cl, cp * sl, sp), north(-sp * cl, -sp * sl, cp), east(-sl, cl, 0.0);
    const double co = cosd(skyRotationDeg), so = sind(skyRotationDeg);
    // world = (-E, U, N) rotated about +Y by the sky rotation (azimuth + offset); astronomy.h "world".
    const glm::dvec3 rowX = -(co * east + so * north), rowY = up, rowZ = co * north - so * east;
    return glm::transpose(glm::dmat3(rowX, rowY, rowZ));
}

glm::dmat3 j2000ToGalactic() {
    const glm::dvec3 r0(-0.0548755604, -0.8734370902, -0.4838350155);
    const glm::dvec3 r1(0.4941094279, -0.4448296300, 0.7469822445);
    const glm::dvec3 r2(-0.8676661490, -0.1980763734, 0.4559837762);
    return glm::transpose(glm::dmat3(r0, r1, r2));
}

MoonOrientation moonLibration(double jde, double moonLongitudeApparentDeg, double moonLatitudeDeg, double moonRaDeg, double nutationLongitudeDeg,
                              double trueObliquityDeg) {
    const double T = centuries(jde);
    double Lp, D, M, Mp, F;
    moonArguments(T, Lp, D, M, Mp, F);
    const double omega = norm360(125.0445479 - 1934.1362891 * T + 0.0020754 * T * T + T * T * T / 467441.0 - T * T * T * T / 60616000.0);
    const double I = 1.54242;
    const double W = moonLongitudeApparentDeg - nutationLongitudeDeg - omega;
    const double beta = moonLatitudeDeg;
    const double A = std::atan2(sind(W) * cosd(beta) * cosd(I) - sind(beta) * sind(I), cosd(W) * cosd(beta)) / kDeg;
    MoonOrientation o;
    double l = norm360(A - F);
    if (l > 180.0) l -= 360.0;
    o.librationLongitudeDeg = l;
    o.librationLatitudeDeg = std::asin(-sind(W) * cosd(beta) * sind(I) - sind(beta) * cosd(I)) / kDeg;
    const double V = omega + nutationLongitudeDeg;
    const double X = sind(I) * sind(V);
    const double Y = sind(I) * cosd(V) * cosd(trueObliquityDeg) - cosd(I) * sind(trueObliquityDeg);
    const double w = std::atan2(X, Y) / kDeg;
    const double s = std::sqrt(X * X + Y * Y) * cosd(moonRaDeg - w) / cosd(o.librationLatitudeDeg);
    o.positionAngleDeg = std::asin(std::clamp(s, -1.0, 1.0)) / kDeg;
    return o;
}

glm::dvec3 colourFromBV(double bv) {
    bv = std::clamp(bv, -0.4, 2.0);
    return colourFromTemperature(4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62)));
}

glm::dvec3 colourFromTemperature(double T) {
    T = std::clamp(T, 1000.0, 40000.0);
    auto g = [](double x, double mu, double s1, double s2) {
        const double t = (x - mu) / (x < mu ? s1 : s2);
        return std::exp(-0.5 * t * t);
    };
    double X = 0, Y = 0, Z = 0;
    for (double lambda = 380.0; lambda <= 780.0; lambda += 5.0) {
        const double l = lambda * 1e-9;
        const double planck = 1.0 / (l * l * l * l * l * (std::exp(1.4387769e-2 / (l * T)) - 1.0));
        X += planck * (1.056 * g(lambda, 599.8, 37.9, 31.0) + 0.362 * g(lambda, 442.0, 16.0, 26.7) - 0.065 * g(lambda, 501.1, 20.4, 26.2));
        Y += planck * (0.821 * g(lambda, 568.8, 46.9, 40.5) + 0.286 * g(lambda, 530.9, 16.3, 31.1));
        Z += planck * (1.217 * g(lambda, 437.0, 11.8, 36.0) + 0.681 * g(lambda, 459.0, 26.0, 13.8));
    }
    glm::dvec3 rgb(3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.2040 * Y + 1.0570 * Z);
    rgb = glm::max(rgb, glm::dvec3(0.0));
    const double lum = 0.2126 * rgb.x + 0.7152 * rgb.y + 0.0722 * rgb.z;
    return lum > 0.0 ? rgb / lum : glm::dvec3(1.0);
}

SkyState computeSky(double jdUt, const Observer& observer, double skyRotationDeg) {
    SkyState s;
    s.jdUt = jdUt;
    int year, month;
    double day;
    calendarDate(jdUt, year, month, day);
    s.jde = jdUt + deltaTSeconds(year + (month - 0.5) / 12.0) / 86400.0;
    double dPsi, dEps;
    nutation(s.jde, dPsi, dEps);
    s.nutationLongitudeDeg = dPsi;
    s.obliquityDeg = meanObliquityDeg(s.jde) + dEps;
    s.gmstDeg = gmstDeg(jdUt);
    s.gastDeg = norm360(s.gmstDeg + dPsi * cosd(s.obliquityDeg));
    s.lstDeg = norm360(s.gastDeg + observer.longitudeDeg);

    sunApparent(s.jde, s.sunLongitudeDeg, s.sunDistanceAu);
    eclipticToEquatorial(s.sunLongitudeDeg, 0.0, s.obliquityDeg, s.sunRaDeg, s.sunDecDeg);
    double moonLambda0;
    moonGeocentric(s.jde, moonLambda0, s.moonLatitudeDeg, s.moonDistanceKm);
    s.moonLongitudeDeg = norm360(moonLambda0 + dPsi);
    eclipticToEquatorial(s.moonLongitudeDeg, s.moonLatitudeDeg, s.obliquityDeg, s.moonRaDeg, s.moonDecDeg);

    // Topocentric Moon (Meeus 11 / 40, as vectors): subtract the observer's geocentric position.
    const double u = std::atan(0.99664719 * std::tan(observer.latitudeDeg * kDeg));
    const double rhoSin = 0.99664719 * std::sin(u) + observer.elevationM / 6378140.0 * sind(observer.latitudeDeg);
    const double rhoCos = std::cos(u) + observer.elevationM / 6378140.0 * cosd(observer.latitudeDeg);
    const glm::dvec3 obs = kEarthRadiusKm * glm::dvec3(rhoCos * cosd(s.lstDeg), rhoCos * sind(s.lstDeg), rhoSin);
    const glm::dvec3 moonGeo = s.moonDistanceKm * equatorialVector(s.moonRaDeg, s.moonDecDeg);
    const glm::dvec3 sunGeo = s.sunDistanceAu * kAuKm * equatorialVector(s.sunRaDeg, s.sunDecDeg);
    const glm::dvec3 moonTopo = moonGeo - obs;
    s.moonTopoDistanceKm = glm::length(moonTopo);
    const glm::dvec3 mt = moonTopo / s.moonTopoDistanceKm;
    s.moonTopoRaDeg = norm360(std::atan2(mt.y, mt.x) / kDeg);
    s.moonTopoDecDeg = std::asin(std::clamp(mt.z, -1.0, 1.0)) / kDeg;
    s.moonAngularRadiusDeg = std::asin(kMoonRadiusKm / s.moonTopoDistanceKm) / kDeg;

    // Phase.
    const glm::dvec3 toSun = glm::normalize(sunGeo - moonGeo), toObserver = glm::normalize(obs - moonGeo);
    s.moonPhaseAngleDeg = std::acos(std::clamp(glm::dot(toSun, toObserver), -1.0, 1.0)) / kDeg;
    s.moonIlluminatedFraction = 0.5 * (1.0 + cosd(s.moonPhaseAngleDeg));
    s.moonElongationDeg = std::acos(std::clamp(glm::dot(glm::normalize(sunGeo - obs), mt), -1.0, 1.0)) / kDeg;
    s.moonWaxing = norm360(s.moonLongitudeDeg - s.sunLongitudeDeg) < 180.0;
    const double alpha = s.moonPhaseAngleDeg;
    s.moonMagnitude = -12.73 + 0.026 * alpha + 4e-9 * alpha * alpha * alpha * alpha +
                      5.0 * std::log10((s.moonTopoDistanceKm / kMoonMeanDistanceKm) * s.sunDistanceAu);

    // Frames.
    s.ofDateToWorld = equatorialToWorld(s.lstDeg, observer.latitudeDeg, skyRotationDeg);
    s.j2000ToWorld = s.ofDateToWorld * precessionJ2000ToDate(s.jde);
    const glm::dmat3 enu = equatorialToWorld(s.lstDeg, observer.latitudeDeg, 0.0);
    auto horizontal = [&](const glm::dvec3& eq, double& alt, double& az) {
        const glm::dvec3 w = enu * eq;
        alt = std::asin(std::clamp(w.y, -1.0, 1.0)) / kDeg;
        az = norm360(std::atan2(-w.x, w.z) / kDeg);
    };
    horizontal(equatorialVector(s.sunRaDeg, s.sunDecDeg), s.sunAltitudeDeg, s.sunAzimuthDeg);
    horizontal(mt, s.moonAltitudeDeg, s.moonAzimuthDeg);
    s.sunApparentAltitudeDeg = s.sunAltitudeDeg + refractionDeg(s.sunAltitudeDeg);
    s.moonApparentAltitudeDeg = s.moonAltitudeDeg + refractionDeg(s.moonAltitudeDeg);
    auto worldDir = [&](double altDeg, double azDeg) {
        const double a = (azDeg + skyRotationDeg) * kDeg, h = altDeg * kDeg;
        return glm::dvec3(-std::cos(h) * std::sin(a), std::sin(h), std::cos(h) * std::cos(a));
    };
    s.sunWorld = worldDir(s.sunApparentAltitudeDeg, s.sunAzimuthDeg);
    s.moonWorld = worldDir(s.moonApparentAltitudeDeg, s.moonAzimuthDeg);
    s.sunFromMoonWorld = glm::normalize(s.ofDateToWorld * toSun);

    // Lunar body frame from the optical libration (geocentric) and the axis' position angle.
    s.moonOrientation = moonLibration(s.jde, s.moonLongitudeDeg, s.moonLatitudeDeg, s.moonRaDeg, dPsi, s.obliquityDeg);
    const glm::dvec3 m = glm::normalize(moonGeo);
    const glm::dvec3 eastSky = safeNormalize(glm::cross(glm::dvec3(0, 0, 1), m), glm::dvec3(0, 1, 0));
    const glm::dvec3 northSky = glm::cross(m, eastSky);
    const double P = s.moonOrientation.positionAngleDeg, b = s.moonOrientation.librationLatitudeDeg, l = s.moonOrientation.librationLongitudeDeg;
    const glm::dvec3 poleSky = cosd(P) * northSky + sind(P) * eastSky;
    const glm::dvec3 Z = glm::normalize(cosd(b) * poleSky + sind(b) * (-m));
    const glm::dvec3 S = -m;
    const glm::dvec3 sPerp = safeNormalize(S - glm::dot(S, Z) * Z, glm::dvec3(1, 0, 0));
    const glm::dvec3 eDir = glm::cross(Z, sPerp);
    const glm::dvec3 X = cosd(l) * sPerp - sind(l) * eDir;
    const glm::dvec3 Y = sind(l) * sPerp + cosd(l) * eDir;
    s.moonAxisX = s.ofDateToWorld * X;
    s.moonAxisY = s.ofDateToWorld * Y;
    s.moonAxisZ = s.ofDateToWorld * Z;
    return s;
}

} // namespace astro
