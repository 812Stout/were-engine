// weather_preview: CPU reference renderer of the weather sky (no GPU, no Vulkan).
//
// A function-by-function C++ port of shaders/weather_common.glsl, clouds.glsl, sky_common.glsl,
// weather_noise.comp, weather_map.comp, weather_lut.comp and cloud_shadow.comp, fed with the same
// uniforms WeatherRenderer::fillUniforms derives from a weather preset. Renders the camera view of
// the sky (no scene geometry) with the engine's ACES tone curve and the weather's auto exposure to
// a PNG. Purpose: inspect and tune the cloud / atmosphere look while the GPU must not be used, and
// as a regression reference for the GPU path later (the port must be kept in step with the shaders).
//
// Usage: weather_preview [--preset id] [--width px] [--height px] [--yaw deg] [--pitch deg]
//                        [--fov deg] [--steps n] [--evolution t] [--out file.png] [--time h]
//                        [--reconstruct frames]   (emulates the GPU's quarter-rate sky view + temporal
//                                                  resolve before / after the 2026-11-15 fix and
//                                                  reports the residual pattern)

#include "weather/atmosphere_model.h"
#include "weather/cloud_optics.h"
#include "weather/weather_params.h"
#include "weather/weather_system.h"

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using glm::ivec2;
using glm::ivec3;
using glm::uvec3;
using glm::vec2;
using glm::vec3;
using glm::vec4;

namespace {

// ---------------------------------------------------------------------------------------------
// Parallel helper
// ---------------------------------------------------------------------------------------------
template <typename Fn>
void parallelRows(int rows, Fn&& fn) {
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (int r = next++; r < rows; r = next++) fn(r);
        });
    for (auto& t : pool) t.join();
}

// WEATHER_V1=1 reproduces the sky integration and cloud shadow map before the 2026-11-15
// revision (for before / after measurements); by default the current shaders are mirrored.
const bool kV1 = std::getenv("WEATHER_V1") != nullptr;

// ---------------------------------------------------------------------------------------------
// GLSL-like helpers
// ---------------------------------------------------------------------------------------------
constexpr float W_PI = 3.14159265358979f;
constexpr float kPlanetRadius = 6360e3f;
constexpr float kAtmosphereTop = 6460e3f;
constexpr float kRayleighScaleHeight = 8000.0f;
constexpr float kMieScaleHeight = 1200.0f;

float saturate(float x) { return std::clamp(x, 0.0f, 1.0f); }
float remap(float v, float lo, float hi, float a, float b) { return a + (v - lo) / std::max(hi - lo, 1e-5f) * (b - a); }
float smoothstepf(float e0, float e1, float x) {
    const float t = saturate((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
float fractf(float x) { return x - std::floor(x); }

// ---------------------------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------------------------
struct Tex2D {
    int w = 1, h = 1;
    std::vector<vec4> data{vec4(0.0f)};
    vec4 fetch(int x, int y) const { return data[static_cast<size_t>(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1)]; }
    vec4 sample(vec2 uv) const { // bilinear, clamp to edge
        const float x = uv.x * w - 0.5f, y = uv.y * h - 0.5f;
        const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
        const float fx = x - x0, fy = y - y0;
        return glm::mix(glm::mix(fetch(x0, y0), fetch(x0 + 1, y0), fx), glm::mix(fetch(x0, y0 + 1), fetch(x0 + 1, y0 + 1), fx), fy);
    }
};

struct Tex3D {
    int n = 1;
    std::vector<glm::u8vec4> data;
    vec4 fetch(int x, int y, int z) const {
        x = ((x % n) + n) % n;
        y = ((y % n) + n) % n;
        z = ((z % n) + n) % n;
        const glm::u8vec4 v = data[(static_cast<size_t>(z) * n + y) * n + x];
        return vec4(v) / 255.0f;
    }
    vec4 sample(vec3 p) const { // trilinear, repeat
        const float x = p.x * n - 0.5f, y = p.y * n - 0.5f, z = p.z * n - 0.5f;
        const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y)), z0 = static_cast<int>(std::floor(z));
        const float fx = x - x0, fy = y - y0, fz = z - z0;
        const vec4 a = glm::mix(glm::mix(fetch(x0, y0, z0), fetch(x0 + 1, y0, z0), fx), glm::mix(fetch(x0, y0 + 1, z0), fetch(x0 + 1, y0 + 1, z0), fx), fy);
        const vec4 b = glm::mix(glm::mix(fetch(x0, y0, z0 + 1), fetch(x0 + 1, y0, z0 + 1), fx),
                                glm::mix(fetch(x0, y0 + 1, z0 + 1), fetch(x0 + 1, y0 + 1, z0 + 1), fx), fy);
        return glm::mix(a, b, fz);
    }
};

// ---------------------------------------------------------------------------------------------
// Uniforms (mirror of WeatherData)
// ---------------------------------------------------------------------------------------------
struct Weather {
    vec4 cameraPosition{0.0f, 1.7f, 0.0f, 1.0f};
    vec4 sunDirection;
    vec4 solarIrradiance;
    vec4 rayleighScattering;
    vec4 mieAbsorption;
    vec4 ozoneAbsorption;
    vec4 cloudLayer;
    vec4 cloudShape;
    vec4 cloudMotion;
    vec4 cloudQuality;
    vec4 cloudMisc;
    vec4 wind;
    vec4 fog;
    vec4 lightning;
    vec4 shadowMap;
    vec4 groundIrradiance;
    vec4 skyAmbient;
    vec4 skyZenith;
    vec4 precipitation2;
    vec4 skyAboveClouds;
    vec4 sunAboveClouds;
    uint32_t flags = 0;
} W;
constexpr uint32_t kFlagCloudStats = 256u;
constexpr uint32_t kFlagSkyLight = 512u;
constexpr int kCloudProfileBins = 32;

// Mirror of SkyLighting (sky_lighting.comp output).
struct SkyLightingData {
    vec4 sh[9];
    vec4 irradianceUp{0.0f};
    vec4 averageRadiance{0.0f};
    vec4 feedback{0.0f};
} skyLight;

Tex2D transmittanceLut, weatherMap, weatherMap2, cloudShadowMap, cloudLayerProfile;
Tex3D shapeNoise, detailNoise;

// ---------------------------------------------------------------------------------------------
// weather_common.glsl
// ---------------------------------------------------------------------------------------------
vec2 raySphere(vec3 o, vec3 d, float R) {
    const float b = glm::dot(o, d);
    const float c = glm::dot(o, o) - R * R;
    const float disc = b * b - c;
    if (disc < 0.0f) return vec2(-1.0f);
    const float s = std::sqrt(disc);
    return vec2(-b - s, -b + s);
}

vec3 planetCamera() { return vec3(0.0f, kPlanetRadius + std::max(W.solarIrradiance.w, 1.0f), 0.0f); }

vec2 transmittanceUv(float r, float mu) {
    const float H = std::sqrt(kAtmosphereTop * kAtmosphereTop - kPlanetRadius * kPlanetRadius);
    const float rho = std::sqrt(std::max(r * r - kPlanetRadius * kPlanetRadius, 0.0f));
    const float discriminant = r * r * (mu * mu - 1.0f) + kAtmosphereTop * kAtmosphereTop;
    const float d = std::max(-r * mu + std::sqrt(std::max(discriminant, 0.0f)), 0.0f);
    const float dMin = kAtmosphereTop - r;
    const float dMax = rho + H;
    return vec2((d - dMin) / std::max(dMax - dMin, 1e-3f), rho / H);
}

vec3 transmittanceToSpace(float r, float mu) {
    const float muHorizon = -std::sqrt(std::max(1.0f - (kPlanetRadius / r) * (kPlanetRadius / r), 0.0f));
    const float visible = smoothstepf(muHorizon - 0.004f, muHorizon + 0.004f, mu);
    if (visible <= 0.0f) return vec3(0.0f);
    const vec2 uv = transmittanceUv(r, std::max(mu, muHorizon + 0.001f));
    return vec3(transmittanceLut.sample(uv)) * visible;
}

float phaseRayleigh(float nu) { return 3.0f / (16.0f * W_PI) * (1.0f + nu * nu); }
float phaseHg(float nu, float g) {
    const float g2 = g * g;
    return (1.0f - g2) / (4.0f * W_PI * std::pow(std::max(1.0f + g2 - 2.0f * g * nu, 1e-4f), 1.5f));
}
float phaseMie(float nu, float g) {
    const float g2 = g * g;
    const float k = 3.0f / (8.0f * W_PI) * (1.0f - g2) / (2.0f + g2);
    return k * (1.0f + nu * nu) / std::pow(std::max(1.0f + g2 - 2.0f * g * nu, 1e-4f), 1.5f);
}

struct AirSample {
    vec3 extinction;
    vec3 rayleigh;
    float mie;
    float fog;
    float precip;
};

AirSample airAt(float altitude) {
    AirSample a;
    const float h = std::max(altitude, 0.0f);
    const float rd = std::exp(-h / kRayleighScaleHeight);
    const float md = std::exp(-h / kMieScaleHeight);
    const float ozone = std::max(0.0f, 1.0f - std::abs(h - 25000.0f) / 15000.0f);
    a.rayleigh = vec3(W.rayleighScattering) * rd;
    a.mie = W.rayleighScattering.w * md;
    a.fog = W.fog.x * std::exp(-h / std::max(W.fog.y, 1.0f));
    const float precipTop = W.cloudLayer.x;
    a.precip = (W.precipitation2.x + W.precipitation2.y) * (1.0f - smoothstepf(precipTop - 150.0f, precipTop, h));
    a.extinction = a.rayleigh + vec3(a.mie + W.mieAbsorption.x * md + a.fog + a.precip) + vec3(W.ozoneAbsorption) * ozone;
    return a;
}

vec3 sunlightAt(vec3 p) {
    const float r = glm::length(p);
    const float mu = glm::dot(p / r, vec3(W.sunDirection));
    return vec3(W.solarIrradiance) * transmittanceToSpace(r, mu);
}

vec3 airInscatter(const AirSample& a, vec3 sun, float sunVisibility, float nu, vec3 ambient) {
    const float g = W.mieAbsorption.y;
    const vec3 single = (a.rayleigh * phaseRayleigh(nu) +
                         vec3(a.mie * phaseMie(nu, g) + a.fog * phaseHg(nu, 0.6f) + a.precip * phaseHg(nu, W.precipitation2.z))) *
                        sun * sunVisibility;
    const vec3 multiple = (a.rayleigh + vec3(a.mie + a.fog + a.precip)) * ambient;
    return single + multiple;
}

// --- cloud layer statistics / sky light (weather_common.glsl) ---------------------------------
bool cloudStatsValid() { return (W.flags & kFlagCloudStats) != 0u; }
float cloudProfileU(float h) {
    const float x = (h - W.cloudLayer.x) / std::max(W.cloudLayer.y - W.cloudLayer.x, 1.0f);
    const float n = static_cast<float>(kCloudProfileBins);
    return std::clamp(x, 0.5f / n, 1.0f - 0.5f / n);
}
vec4 cloudLayerStats(float h) {
    if (!cloudStatsValid()) return vec4(0.0f, 1500.0f, 0.0f, 0.0f);
    return cloudLayerProfile.sample(vec2(cloudProfileU(h), 0.25f));
}
vec3 cloudFarField(float h) {
    if (!cloudStatsValid()) return vec3(1.0f, 0.0f, 0.0f);
    return vec3(cloudLayerProfile.sample(vec2(cloudProfileU(h), 0.75f)));
}
float cloudFarSunTransmittance(float h) {
    if (h >= W.cloudLayer.y) return 1.0f;
    return cloudFarField(std::max(h, W.cloudLayer.x)).x;
}
float regionalSunVisibility() {
    if (cloudStatsValid()) return cloudFarSunTransmittance(W.cloudLayer.x);
    return std::clamp(1.0f - W.groundIrradiance.w, 0.0f, 1.0f);
}
bool skyLightValid() { return (W.flags & kFlagSkyLight) != 0u; }
vec3 skyAverageRadiance() { return skyLightValid() ? vec3(skyLight.averageRadiance) : vec3(W.skyAmbient) * 0.6f; }
vec3 skyIrradianceDown() { return skyLightValid() ? vec3(skyLight.irradianceUp) : vec3(W.skyAmbient) * W_PI; }
vec3 groundIrradianceTotal() {
    return vec3(W.groundIrradiance) * (std::max(W.sunDirection.y, 0.0f) * regionalSunVisibility()) + skyIrradianceDown();
}

float wNoise(vec2 pixel, float frame) {
    const float n = fractf(52.9829189f * fractf(glm::dot(pixel, vec2(0.06711056f, 0.00583715f))));
    return fractf(n + frame * 0.61803399f);
}

// ---------------------------------------------------------------------------------------------
// clouds.glsl
// ---------------------------------------------------------------------------------------------
vec2 cloudSpace(vec3 p) {
    return vec2(p.x, p.z) + vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w - vec2(W.cloudMotion);
}
float cloudAltitude(vec3 p) { return glm::length(p) - kPlanetRadius; }
constexpr float kWeatherMapExtent = 160000.0f;

vec4 sampleWeatherMap(vec2 q) {
    const vec2 uv = (q - vec2(W.shadowMap)) / kWeatherMapExtent + 0.5f;
    vec4 w = weatherMap.sample(uv);
    const float edge = std::max(std::abs(uv.x - 0.5f), std::abs(uv.y - 0.5f)) * 2.0f;
    w.r *= 1.0f - smoothstepf(0.82f, 0.98f, edge);
    return w;
}

float cloudProfile(float hf, float cellTop, float cumulus) {
    const float x = hf / std::max(cellTop, 0.05f);
    const float cu = smoothstepf(0.0f, 0.06f, x) * (1.0f - smoothstepf(0.62f, 1.0f, x));
    const float xs = hf / 0.3f;
    const float st = smoothstepf(0.0f, 0.18f, xs) * (1.0f - smoothstepf(0.45f, 1.0f, xs));
    return glm::mix(st, cu, cumulus);
}

struct CloudSample {
    float density = 0.0f;
    float hf = 0.0f;
    float above = 0.0f;
    float below = 0.0f;
};

CloudSample cloudDensityV1(vec3 p, int lod) {
    CloudSample s;
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    const float h = cloudAltitude(p);
    const float hf = (h - base) / (top - base);
    if (hf <= 0.0f || hf >= 1.0f) return s;
    const vec2 q = cloudSpace(p);
    const vec4 wm = sampleWeatherMap(q);
    const float presence = wm.r;
    if (presence <= 0.002f) return s;
    const float type = W.cloudShape.x;
    const float cumulus = smoothstepf(0.12f, 0.45f, type);
    const float cellTop = glm::mix(0.3f, std::max(wm.g, 0.08f), cumulus);
    const float profile = cloudProfile(hf, cellTop, cumulus);
    const float anvil = W.cloudShape.w * wm.b * smoothstepf(0.78f, 0.95f, hf) * (1.0f - smoothstepf(0.97f, 1.0f, hf));
    const float fill = std::max(glm::mix(0.56f, 0.74f, smoothstepf(0.6f, 1.0f, type)), glm::mix(0.56f, 0.9f, smoothstepf(0.8f, 1.0f, W.cloudLayer.z)));
    const float coverage = std::max(presence * profile, anvil * 0.85f) * fill;
    if (coverage <= 0.002f) return s;
    const float dirRad = std::atan2(W.wind.x, W.wind.y);
    const vec2 shear = vec2(std::sin(dirRad), std::cos(dirRad)) * (hf * (top - base) * 0.12f);
    const float scale = std::max(W.cloudMotion.w, 0.2f);
    vec3 shapePos = vec3(q + shear, h) / (4200.0f * scale);
    shapePos += vec3(0.013f, 0.021f + 0.03f * W.cloudShape.y, -0.009f) * W.cloudMotion.z + wm.a * 0.37f;
    const vec4 n = shapeNoise.sample(shapePos);
    const float lowFbm = n.g * 0.625f + n.b * 0.25f + n.a * 0.125f;
    const float shape = saturate(n.r * 0.75f + lowFbm * 0.25f);
    float cloud = saturate(remap(shape, 1.0f - coverage, 1.0f, 0.0f, 1.0f)) * coverage;
    if (cloud <= 0.0f) return s;
    const float x = hf / std::max(cellTop, 0.05f);
    if (lod == 0) {
        vec3 detailPos = vec3(q + shear * 1.3f, h) / (520.0f * glm::mix(1.0f, scale, 0.5f));
        detailPos += vec3(0.11f, 0.17f + 0.2f * W.cloudShape.y, 0.05f) * W.cloudMotion.z * 3.0f;
        const vec3 d = vec3(detailNoise.sample(detailPos));
        const float detail = d.r * 0.625f + d.g * 0.25f + d.b * 0.125f;
        const float billow = glm::mix(detail, 1.0f - detail, saturate(x * 3.0f));
        const float erosion = glm::mix(0.12f, 0.5f, W.cloudShape.z) * glm::mix(0.6f, 1.0f, W.cloudShape.y);
        cloud = saturate(remap(cloud, billow * erosion, 1.0f, 0.0f, 1.0f));
    }
    const float gradient = glm::mix(0.45f, 1.0f, smoothstepf(0.0f, 0.3f, x));
    s.density = cloud * gradient * W.cloudLayer.w;
    s.hf = saturate(x);
    return s;
}

// clouds.glsl since 2026-11-15: per-column base / top / family from the two weather maps.
vec3 cloudFamilies(float localType) {
    const float st = 1.0f - smoothstepf(0.1f, 0.28f, localType);
    const float cu = smoothstepf(0.38f, 0.55f, localType);
    return vec3(st, std::max(1.0f - st - cu, 0.0f), cu);
}
float cloudProfileV2(float x, vec3 families) {
    const float cu = smoothstepf(0.0f, 0.06f, x) * (1.0f - smoothstepf(0.62f, 1.0f, x));
    const float sc = smoothstepf(0.0f, 0.08f, x) * (1.0f - smoothstepf(0.5f, 1.0f, x));
    const float st = smoothstepf(0.0f, 0.2f, x) * (1.0f - smoothstepf(0.45f, 1.0f, x));
    return families.x * st + families.y * sc + families.z * cu;
}
CloudSample cloudDensity(vec3 p, int lod) {
    if (kV1) return cloudDensityV1(p, lod);
    CloudSample s;
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    const float h = cloudAltitude(p);
    const float hf = (h - base) / (top - base);
    if (hf <= 0.0f || hf >= 1.0f) return s;
    const vec2 q = cloudSpace(p);
    const vec4 wm = sampleWeatherMap(q);
    const float presence = wm.r;
    if (presence <= 0.002f) return s;
    const vec4 wb = weatherMap2.sample((q - vec2(W.shadowMap)) / kWeatherMapExtent + 0.5f);
    const float columnBase = wb.r;
    const float columnTop = std::max(wm.g, columnBase + 0.03f);
    const float x = (hf - columnBase) / std::max(columnTop - columnBase, 0.02f);
    const float anvil = W.cloudShape.w * wm.b * smoothstepf(0.78f, 0.95f, hf) * (1.0f - smoothstepf(0.97f, 1.0f, hf));
    if ((x <= 0.0f || x >= 1.0f) && anvil <= 0.0f) return s;
    const vec3 families = cloudFamilies(wb.g);
    const float profile = x > 0.0f && x < 1.0f ? cloudProfileV2(x, families) : 0.0f;
    float fill = families.x * 0.8f + families.y * 0.7f + families.z * glm::mix(0.56f, 0.74f, smoothstepf(0.6f, 1.0f, wb.g));
    fill = std::max(fill, glm::mix(0.56f, 0.9f, smoothstepf(0.8f, 1.0f, W.cloudLayer.z)));
    const float coverage = std::max(presence * profile, anvil * 0.85f) * fill;
    if (coverage <= 0.002f) return s;
    const float dirRad = std::atan2(W.wind.x, W.wind.y);
    const vec2 shear = vec2(std::sin(dirRad), std::cos(dirRad)) * (hf * (top - base) * 0.12f);
    const float scale = std::max(W.cloudMotion.w, 0.2f);
    const float stretch = 1.0f + 0.6f * families.x + 0.3f * families.y;
    vec3 shapePos = vec3((q + shear) / stretch, h) / (4200.0f * scale);
    shapePos += vec3(0.013f, 0.021f + 0.03f * W.cloudShape.y, -0.009f) * W.cloudMotion.z + wm.a * 0.37f;
    const vec4 n = shapeNoise.sample(shapePos);
    const float lowFbm = n.g * 0.625f + n.b * 0.25f + n.a * 0.125f;
    const float shape = saturate(n.r * 0.75f + lowFbm * 0.25f);
    float cloud = saturate(remap(shape, 1.0f - coverage, 1.0f, 0.0f, 1.0f)) * coverage;
    if (cloud <= 0.0f) return s;
    const float xc = saturate(x);
    if (lod == 0) {
        vec3 detailPos = vec3(q + shear * 1.3f, h) / (520.0f * glm::mix(1.0f, scale, 0.5f));
        detailPos += vec3(0.11f, 0.17f + 0.2f * W.cloudShape.y, 0.05f) * W.cloudMotion.z * 3.0f;
        const vec3 d = vec3(detailNoise.sample(detailPos));
        const float detail = d.r * 0.625f + d.g * 0.25f + d.b * 0.125f;
        const float billow = glm::mix(detail, 1.0f - detail, saturate(xc * 3.0f));
        const float erosion = glm::mix(0.12f, 0.5f, W.cloudShape.z) * glm::mix(0.6f, 1.0f, W.cloudShape.y) * wb.a;
        cloud = saturate(remap(cloud, billow * erosion, 1.0f, 0.0f, 1.0f));
    }
    const float gradient = glm::mix(0.45f, 1.0f, smoothstepf(0.0f, 0.3f, xc));
    s.density = cloud * gradient * wb.b * W.cloudLayer.w;
    s.hf = xc;
    const float columnMetres = std::max(columnTop - columnBase, 0.02f) * (top - base);
    s.above = (1.0f - xc) * columnMetres;
    s.below = xc * columnMetres;
    return s;
}

float cloudLightDepth(vec3 p, int steps, float& farTransmittance) {
    const vec3 L = vec3(W.sunDirection);
    float depth = 0.0f, t = 0.0f, segment = 45.0f;
    for (int i = 0; i < steps; ++i) {
        const CloudSample c = cloudDensity(p + L * (t + segment * 0.5f), i < 2 ? 0 : 1);
        depth += c.density * segment;
        t += segment;
        segment *= 2.0f;
    }
    const float hEnd = cloudAltitude(p + L * t);
    farTransmittance = (hEnd < W.cloudLayer.x && L.y < 0.0f) ? 1.0f : cloudFarSunTransmittance(hEnd);
    return depth * W.cloudMisc.y;
}

float cloudPhase(float nu, float scale) { return glm::mix(phaseHg(nu, -0.2f * scale), phaseHg(nu, 0.82f * scale), 0.68f); }

vec3 cloudAmbient(float h, const CloudSample& c) {
    const vec4 stats = cloudLayerStats(h);
    const float sigma = std::max(c.density * W.cloudMisc.y, stats.z);
    const vec3 far = cloudFarField(h);
    const float tauAbove = std::max(far.y, sigma * c.above);
    const float tauBelow = std::max(far.z, sigma * c.below);
    const float escape = stats.y / (stats.y + c.above + c.below);
    const float mu0 = std::max(W.sunDirection.y, 0.0f);
    const float g = 0.85f;
    const float tDown = 1.0f / (1.0f + 0.75f * (1.0f - g) * tauAbove);
    const float tUp = 1.0f / (1.0f + 0.75f * (1.0f - g) * tauBelow);
    const float direct = std::exp(-std::min(tauAbove / std::max(mu0, 0.02f), 80.0f));
    const float sunDiffuse = std::max(std::max(direct, std::min(1.0f, (0.5f + 0.75f * mu0) * tDown)) - direct, 0.0f);
    const vec3 down = (vec3(W.skyAboveClouds) * tDown + vec3(W.sunAboveClouds) * (mu0 * sunDiffuse)) * escape;
    const vec3 up = W.mieAbsorption.w * groundIrradianceTotal() * tUp;
    return (down + up) * (0.5f / W_PI);
}

vec3 cloudScattering(vec3 p, const CloudSample& c, float nu, vec3 sunlight, int lightSteps) {
    float farT = 1.0f;
    const float lightDepth = sunlight.r + sunlight.g + sunlight.b > 1e-5f ? cloudLightDepth(p, lightSteps, farT) : 0.0f;
    float sunTerm = 0.0f, a = 1.0f, b = 1.0f, g = 1.0f;
    for (int i = 0; i < 4; ++i) {
        sunTerm += a * cloudPhase(nu, g) * std::exp(-lightDepth * b);
        a *= 0.6f;
        b *= 0.4f;
        g *= 0.5f;
    }
    const float powder = 1.0f - std::exp(-c.density * W.cloudMisc.y * 160.0f);
    sunTerm *= glm::mix(1.0f, powder, W.cloudMisc.w * 0.5f * (1.0f - saturate(nu)));
    return sunlight * (sunTerm * farT) + cloudAmbient(cloudAltitude(p), c);
}

// ---------------------------------------------------------------------------------------------
// sky_common.glsl
// ---------------------------------------------------------------------------------------------
float cloudShadowDepthAt(vec2 q) {
    const vec2 uv = (q - vec2(W.shadowMap)) / W.shadowMap.z + 0.5f;
    const float average = -std::log(std::max(regionalSunVisibility(), 1e-6f));
    const float edge = std::max(std::abs(uv.x - 0.5f), std::abs(uv.y - 0.5f)) * 2.0f;
    if (edge >= 1.0f) return average;
    return glm::mix(cloudShadowMap.sample(uv).r, average, smoothstepf(0.75f, 1.0f, edge));
}

float cloudSunVisibility(vec3 p) {
    static const bool noShafts = std::getenv("WEATHER_NOSHAFT") != nullptr;
    if (noShafts) return 1.0f;
    const float h = cloudAltitude(p);
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    if (h >= top) return 1.0f;
    const vec3 L = vec3(W.sunDirection);
    const float sunY = std::max(L.y, 0.03f);
    const float rise = kV1 ? std::max(base - h, 0.0f) : base - h; // V1: inside the layer, own column (vertical shafts)
    const vec2 q = cloudSpace(p) + vec2(L.x, L.z) / sunY * rise;
    float depth = cloudShadowDepthAt(q);
    if (h > base) depth *= saturate((top - h) / (top - base));
    return std::exp(-depth);
}

// sky_common.glsl integrateCloudFarField: the statistical cloud medium beyond the explicit march.
void integrateCloudFarField(vec3 o, vec3 d, float t0, float t1, float jitter, float nu, vec3 hazeAmbient, vec3& radiance,
                            vec3& transmittance, float& cloudT) {
    if (t1 <= t0 || !cloudStatsValid()) return;
    const int kSteps = 6;
    const float dt = (t1 - t0) / kSteps;
    float octaves = 0.0f, a = 1.0f, g = 1.0f;
    for (int i = 0; i < 4; ++i) {
        octaves += a * cloudPhase(nu, g);
        a *= 0.6f;
        g *= 0.5f;
    }
    for (int i = 0; i < kSteps; ++i) {
        const vec3 p = o + d * (t0 + (static_cast<float>(i) + jitter) * dt);
        const float h = cloudAltitude(p);
        const AirSample air = airAt(h);
        const vec4 stats = cloudLayerStats(h);
        const float sigma = stats.w;
        CloudSample c;
        c.density = stats.z / std::max(W.cloudMisc.y, 1e-6f);
        c.hf = 0.5f;
        const vec3 sun = sunlightAt(p);
        const vec3 cloudL = sun * (0.5f * octaves * cloudFarSunTransmittance(h)) + cloudAmbient(h, c);
        const vec3 S = sigma * 0.99f * cloudL + airInscatter(air, sun, 0.0f, nu, hazeAmbient);
        const vec3 extinction = air.extinction + vec3(sigma);
        const vec3 Tstep = glm::exp(-extinction * dt);
        radiance += transmittance * (S - S * Tstep) / glm::max(extinction, vec3(1e-9f));
        transmittance *= Tstep;
        cloudT *= std::exp(-sigma * dt);
    }
}

struct SkyResult {
    vec3 radiance{0.0f};
    float cloudTransmittance = 1.0f;
    vec3 transmittance{1.0f};
};

void integrateAir(vec3 o, vec3 d, float t0, float t1, int steps, float jitter, float nu, vec3 ambient, vec3& radiance, vec3& transmittance) {
    if (t1 <= t0) return;
    const float len = t1 - t0;
    float prev = t0;
    static const int airMode = std::getenv("WEATHER_AIRMAP") ? std::atoi(std::getenv("WEATHER_AIRMAP")) : 0;
    const float mu = glm::dot(glm::normalize(o + d * t0), d);
    const float L = 6000.0f / std::max(mu, 0.02f);
    const float span = 1.0f - std::exp(-len / L);
    for (int i = 0; i < steps; ++i) {
        const float f = (static_cast<float>(i) + jitter) / steps;
        const float f1 = (static_cast<float>(i) + 1.0f) / steps;
        float t, tEnd;
        if (airMode == 1) {
            t = t0 - L * std::log(1.0f - f * span);
            tEnd = i + 1 == steps ? t1 : t0 - L * std::log(1.0f - f1 * span);
        } else {
            t = t0 + len * f * f;
            tEnd = t0 + len * f1 * f1;
        }
        const float dt = tEnd - prev;
        prev = tEnd;
        const vec3 p = o + d * t;
        const AirSample a = airAt(glm::length(p) - kPlanetRadius);
        const vec3 S = airInscatter(a, sunlightAt(p), cloudSunVisibility(p), nu, ambient);
        const vec3 Tstep = glm::exp(-a.extinction * dt);
        radiance += transmittance * (S - S * Tstep) / glm::max(a.extinction, vec3(1e-9f));
        transmittance *= Tstep;
    }
}

SkyResult renderSky(vec3 d, int viewSteps, int lightSteps, int airSteps, float jitter) {
    SkyResult result;
    const vec3 o = planetCamera();
    const float camH = glm::length(o) - kPlanetRadius;
    const float nu = glm::dot(d, vec3(W.sunDirection));
    const vec3 hazeAmbient = skyAverageRadiance();
    const vec2 atmo = raySphere(o, d, kAtmosphereTop);
    float tEnd = std::max(atmo.y, 0.0f);
    const vec2 ground = raySphere(o, d, kPlanetRadius);
    const bool hitsGround = ground.x > 0.0f;
    if (hitsGround) tEnd = ground.x;
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    float tc0 = -1.0f, tc1 = -1.0f;
    if (W.cloudLayer.z > 0.001f || W.cloudShape.w > 0.001f) {
        const vec2 sb = raySphere(o, d, kPlanetRadius + base);
        const vec2 st = raySphere(o, d, kPlanetRadius + top);
        if (camH < base) {
            tc0 = sb.y;
            tc1 = st.y;
            if (hitsGround) tc0 = -1.0f;
        } else if (camH < top) {
            tc0 = 0.0f;
            tc1 = sb.x > 0.0f ? sb.x : st.y;
        } else {
            tc0 = st.x;
            tc1 = sb.x > 0.0f ? sb.x : st.y;
        }
    }
    const bool clouds = tc0 >= 0.0f && tc1 > tc0;
    const float tLayerEnd = tc1;
    if (clouds) {
        const float horizontal = glm::length(vec2(d.x, d.z));
        const float tWindow = horizontal > 1e-4f ? 0.8f * 0.5f * kWeatherMapExtent / horizontal : 1e9f;
        tc1 = std::min(tc1, std::min(tc0 + W.cloudMisc.z, std::max(tWindow, tc0)));
    }
    if (kV1) {
        if (!clouds) integrateAir(o, d, 0.0f, tEnd, airSteps * 2, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
        else integrateAir(o, d, 0.0f, tc0, airSteps, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    } else {
        const float tAir = clouds ? tc0 : tEnd;
        const float tNear = std::min(tAir, 25000.0f);
        integrateAir(o, d, 0.0f, tNear, airSteps + airSteps / 2, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
        integrateAir(o, d, tNear, tAir, clouds ? airSteps / 2 : airSteps, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    }
    if (clouds) {
        const float sigmaScale = W.cloudMisc.y;
        const float stepScale = 72.0f / static_cast<float>(std::max(viewSteps, 8));
        float t = tc0 + (40.0f * stepScale) * jitter;
        float cloudT = 1.0f;
        int emptyRun = 0;
        for (int i = 0; i < viewSteps * 4 && t < tc1; ++i) {
            const float fine = (40.0f + t * 0.0025f) * stepScale;
            const float ds = fine * (emptyRun > 2 ? 4.0f : 1.0f);
            const vec3 p = o + d * (t + ds * 0.5f);
            const CloudSample c = cloudDensity(p, emptyRun > 2 ? 1 : 0);
            const AirSample a = airAt(glm::length(p) - kPlanetRadius);
            const vec3 sun = sunlightAt(p);
            vec3 extinction = a.extinction;
            vec3 S(0.0f);
            if (c.density > 0.0f) {
                if (emptyRun > 2) {
                    t = std::max(tc0, t - ds);
                    emptyRun = -4;
                    continue;
                }
                emptyRun = std::min(emptyRun, 0);
                const float sigma = c.density * sigmaScale;
                extinction += vec3(sigma);
                S += sigma * 0.99f * cloudScattering(p, c, nu, sun, lightSteps);
                cloudT *= std::exp(-sigma * ds);
            } else {
                emptyRun++;
            }
            const float visibility = c.density > 0.0f ? 0.0f : cloudSunVisibility(p);
            S += airInscatter(a, sun, visibility, nu, hazeAmbient);
            const vec3 Tstep = glm::exp(-extinction * ds);
            result.radiance += result.transmittance * (S - S * Tstep) / glm::max(extinction, vec3(1e-9f));
            result.transmittance *= Tstep;
            t += ds;
            if (std::max(result.transmittance.r, std::max(result.transmittance.g, result.transmittance.b)) < 0.003f) break;
        }
        const bool marchedThrough = t >= tc1;
        if (marchedThrough)
            integrateCloudFarField(o, d, tc1, tLayerEnd, jitter, nu, hazeAmbient, result.radiance, result.transmittance, cloudT);
        result.cloudTransmittance = cloudT;
        if (std::max(result.transmittance.r, std::max(result.transmittance.g, result.transmittance.b)) >= 0.003f)
            integrateAir(o, d, marchedThrough ? tLayerEnd : tc1, tEnd, airSteps, jitter, nu, hazeAmbient, result.radiance, result.transmittance);
    }
    if (hitsGround) result.radiance += result.transmittance * (W.mieAbsorption.w / W_PI) * groundIrradianceTotal();
    return result;
}

// ---------------------------------------------------------------------------------------------
// weather_noise.comp
// ---------------------------------------------------------------------------------------------
vec3 hash33(ivec3 p) {
    uvec3 q = uvec3(static_cast<uint32_t>(p.x), static_cast<uint32_t>(p.y), static_cast<uint32_t>(p.z)) *
              uvec3(1597334673u, 3812015801u, 2798796415u);
    const uint32_t x = q.x ^ q.y ^ q.z;
    q = uvec3(x) * uvec3(1597334673u, 3812015801u, 2798796415u);
    return vec3(q) * (1.0f / 4294967295.0f);
}
ivec3 wrap(ivec3 c, int period) { return ((c % period) + period) % period; }
float worley(vec3 p, int period) {
    const vec3 x = p * static_cast<float>(period);
    const ivec3 cell = ivec3(glm::floor(x));
    const vec3 f = x - vec3(cell);
    float minDist = 1e9f;
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                const ivec3 o(i, j, k);
                const vec3 feature = vec3(o) + hash33(wrap(cell + o, period)) - f;
                minDist = std::min(minDist, glm::dot(feature, feature));
            }
    return 1.0f - std::clamp(std::sqrt(minDist), 0.0f, 1.0f);
}
float worleyFbm(vec3 p, int period) { return worley(p, period) * 0.625f + worley(p, period * 2) * 0.25f + worley(p, period * 4) * 0.125f; }
float gradientNoise(vec3 p, int period) {
    const vec3 x = p * static_cast<float>(period);
    const ivec3 cell = ivec3(glm::floor(x));
    const vec3 f = x - vec3(cell);
    const vec3 u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
    float n[8];
    for (int c = 0; c < 8; ++c) {
        const ivec3 o(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        const vec3 g = glm::normalize(hash33(wrap(cell + o, period)) * 2.0f - 1.0f + 1e-4f);
        n[c] = glm::dot(g, f - vec3(o));
    }
    const float x00 = glm::mix(n[0], n[1], u.x), x10 = glm::mix(n[2], n[3], u.x);
    const float x01 = glm::mix(n[4], n[5], u.x), x11 = glm::mix(n[6], n[7], u.x);
    return glm::mix(glm::mix(x00, x10, u.y), glm::mix(x01, x11, u.y), u.z) * 1.15f;
}
float perlinFbm(vec3 p, int period, int octaves) {
    float sum = 0.0f, amplitude = 1.0f, norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += gradientNoise(p, period) * amplitude;
        norm += amplitude;
        amplitude *= 0.5f;
        period *= 2;
    }
    return sum / norm;
}
float standardPerlin(float v) { return std::clamp(0.5f + v / 0.136f * 0.2f, 0.0f, 1.0f); }
float standardWorley(float v) { return std::clamp(0.5f + (v - 0.478f) / 0.12f * 0.2f, 0.0f, 1.0f); }
glm::u8vec4 toU8(vec4 v) { return glm::u8vec4(glm::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

void generateNoise() {
    shapeNoise.n = 128;
    shapeNoise.data.resize(128 * 128 * 128);
    parallelRows(128, [&](int z) {
        for (int y = 0; y < 128; ++y)
            for (int x = 0; x < 128; ++x) {
                const vec3 p = (vec3(x, y, z) + 0.5f) / 128.0f;
                const float perlin = standardPerlin(perlinFbm(p, 4, 6));
                const float worleyLow = standardWorley(worleyFbm(p, 4));
                const float pw = std::clamp(0.5f + (0.6f * worleyLow + 0.4f * perlin - 0.5f) / 0.144f * 0.2f, 0.0f, 1.0f);
                shapeNoise.data[(static_cast<size_t>(z) * 128 + y) * 128 + x] =
                    toU8(vec4(pw, worleyLow, standardWorley(worleyFbm(p, 8)), standardWorley(worleyFbm(p, 16))));
            }
    });
    detailNoise.n = 32;
    detailNoise.data.resize(32 * 32 * 32);
    parallelRows(32, [&](int z) {
        for (int y = 0; y < 32; ++y)
            for (int x = 0; x < 32; ++x) {
                const vec3 p = (vec3(x, y, z) + 0.5f) / 32.0f;
                detailNoise.data[(static_cast<size_t>(z) * 32 + y) * 32 + x] =
                    toU8(vec4(standardWorley(worleyFbm(p, 2)), standardWorley(worleyFbm(p, 4)), standardWorley(worleyFbm(p, 8)), 1.0f));
            }
    });
}

// ---------------------------------------------------------------------------------------------
// weather_map.comp
// ---------------------------------------------------------------------------------------------
float hash12(ivec2 p) {
    uint32_t h = static_cast<uint32_t>(p.x) * 374761393u + static_cast<uint32_t>(p.y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777215.0f;
}
vec2 hash22(ivec2 p) { return vec2(hash12(p), hash12(p + ivec2(1913, 7177))); }
float valueNoise(vec2 x) {
    const ivec2 i = ivec2(glm::floor(x));
    const vec2 f = glm::fract(x);
    const vec2 u = f * f * (3.0f - 2.0f * f);
    const float a = hash12(i), b = hash12(i + ivec2(1, 0)), c = hash12(i + ivec2(0, 1)), d = hash12(i + ivec2(1, 1));
    return glm::mix(glm::mix(a, b, u.x), glm::mix(c, d, u.x), u.y);
}
float fbm(vec2 x, int octaves) {
    float sum = 0.0f, amplitude = 0.5f, norm = 0.0f;
    const glm::mat2 rotate(0.8f, -0.6f, 0.6f, 0.8f);
    for (int i = 0; i < octaves; ++i) {
        sum += valueNoise(x) * amplitude;
        norm += amplitude;
        x = rotate * x * 2.03f + vec2(17.1f, 3.7f);
        amplitude *= 0.5f;
    }
    return sum / norm;
}
float convectiveCells(vec2 x, float& random, float radiusLo = 0.45f, float radiusHi = 0.85f) {
    const ivec2 cell = ivec2(glm::floor(x));
    const vec2 f = glm::fract(x);
    float field = 0.0f, weightSum = 1e-6f, randomSum = 0.0f;
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            const ivec2 id = cell + ivec2(i, j);
            const vec2 feature = vec2(i, j) + 0.15f + 0.7f * hash22(id) - f;
            const float r = hash12(id + ivec2(101, 37));
            const float radius = glm::mix(radiusLo, radiusHi, hash12(id + ivec2(-53, 211)));
            const float c = (1.0f - smoothstepf(0.0f, radius, glm::length(feature))) * glm::mix(0.55f, 1.0f, r);
            field = std::max(field, c);
            const float w = c * c * c * c + 1e-6f;
            weightSum += w;
            randomSum += w * r;
        }
    random = randomSum / weightSum;
    return field;
}

void generateWeatherMapV2(int size);
void generateWeatherMap(int size) {
    if (!kV1) {
        generateWeatherMapV2(size);
        return;
    }
    weatherMap.w = weatherMap.h = size;
    weatherMap.data.assign(static_cast<size_t>(size) * size, vec4(0.0f));
    parallelRows(size, [&](int y) {
        for (int x = 0; x < size; ++x) {
            const vec2 uv = (vec2(x, y) + 0.5f) / static_cast<float>(size);
            const vec2 q = vec2(W.shadowMap) + (uv - 0.5f) * 160000.0f;
            const float coverage = W.cloudLayer.z;
            const float type = W.cloudShape.x;
            const float convection = W.cloudShape.y;
            const float scale = std::max(W.cloudMotion.w, 0.2f);
            const float evolution = W.cloudMotion.z;
            const float cumulus = smoothstepf(0.12f, 0.45f, type);
            const float cb = smoothstepf(0.6f, 1.0f, type);
            const float cellSize = 3000.0f * scale;
            const vec2 warp = vec2(fbm(q / (cellSize * 3.0f) + evolution * 0.05f, 3), fbm(q / (cellSize * 3.0f) + 31.7f - evolution * 0.04f, 3)) - 0.5f;
            const vec2 cq = q / cellSize + warp * 1.2f;
            float cellRandom;
            const float cellField = convectiveCells(cq, cellRandom);
            const float detail = fbm(q / (cellSize * 0.45f) + vec2(evolution * 0.13f, -evolution * 0.07f), 4);
            const float cluster = fbm(q / (cellSize * 9.0f) + vec2(-evolution * 0.01f, 4.3f), 3);
            const float clusterBoost = (smoothstepf(0.35f, 0.75f, cluster) - 0.35f) * cb * 0.9f;
            const float convective = cellField * 0.75f + (detail - 0.5f) * 0.3f + clusterBoost * 0.5f + 0.1f;
            const float stratiform = fbm(q / (cellSize * 2.4f) + vec2(evolution * 0.02f, 0.0f), 5);
            const float field = glm::mix(stratiform, convective, cumulus);
            float presence = smoothstepf(1.0f - coverage - 0.05f, 1.0f - coverage + 0.15f, field);
            presence = coverage >= 0.999f ? std::max(presence, 0.85f) : presence;
            if (W.shadowMap.w > 0.0f) {
                const vec2 observer = vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w - vec2(W.cloudMotion);
                const vec2 rel = q - observer;
                float r = glm::length(rel);
                vec2 sunAz(W.sunDirection.x, W.sunDirection.z);
                const float sunLen = glm::length(sunAz);
                if (sunLen > 0.05f && !std::getenv("WEATHER_NO_CORRIDOR")) {
                    sunAz /= sunLen;
                    const float along = glm::dot(rel, sunAz);
                    r = std::min(r, W.shadowMap.w * 0.6f + std::max(-along, 0.0f));
                }
                presence *= smoothstepf(W.shadowMap.w * 0.6f, W.shadowMap.w * 1.2f, r);
            }
            const float core = cellField * presence;
            float towerTop = 0.2f + core * convection * glm::mix(0.35f, 0.75f, cellRandom) + std::max(clusterBoost, 0.0f) * convection * 1.4f;
            towerTop += (detail - 0.5f) * 0.12f;
            towerTop = std::clamp(glm::mix(0.3f, towerTop, cumulus), 0.08f, 1.0f);
            const float anvil = smoothstepf(0.8f, 0.98f, towerTop) * smoothstepf(0.1f, 0.5f, presence + std::max(clusterBoost, 0.0f)) * cb;
            weatherMap.data[static_cast<size_t>(y) * size + x] = vec4(presence, towerTop, anvil, cellRandom);
        }
    });
}

std::vector<vec4> g_fieldSamples;
// weather_map.comp since 2026-11-15 (both maps).
void generateWeatherMapV2(int size) {
    if (std::getenv("WEATHER_FIELDQ")) g_fieldSamples.assign(static_cast<size_t>(size) * size, vec4(0.0f));
    weatherMap.w = weatherMap.h = size;
    weatherMap.data.assign(static_cast<size_t>(size) * size, vec4(0.0f));
    weatherMap2.w = weatherMap2.h = size;
    weatherMap2.data.assign(static_cast<size_t>(size) * size, vec4(0.0f));
    parallelRows(size, [&](int y) {
        for (int x = 0; x < size; ++x) {
            const vec2 uv = (vec2(x, y) + 0.5f) / static_cast<float>(size);
            const vec2 q = vec2(W.shadowMap) + (uv - 0.5f) * 160000.0f;
            const float coverage = W.cloudLayer.z;
            const float type = W.cloudShape.x;
            const float convection = W.cloudShape.y;
            const float scale = std::max(W.cloudMotion.w, 0.2f);
            const float evolution = W.cloudMotion.z;
            const float thickness = std::max(W.cloudLayer.y - W.cloudLayer.x, 100.0f);
            const float cb = smoothstepf(0.6f, 1.0f, type);
            const float regCover = fbm(q / (36000.0f * scale) + vec2(evolution * 0.004f, 7.7f), 3);
            const float regType = fbm(q / (24000.0f * scale) + vec2(51.3f, -evolution * 0.003f), 3);
            const float regSize = fbm(q / (15000.0f * scale) + vec2(-9.1f, 3.3f), 3);
            const float regBase = fbm(q / (20000.0f * scale) + vec2(2.9f, 61.0f), 2);
            const float localCover = std::clamp(coverage + (regCover - 0.5f) * 2.4f * std::min(coverage, 1.0f - coverage), 0.0f, 1.0f);
            const float localType = std::clamp(type + (regType - 0.5f) * 1.4f, 0.0f, 1.0f);
            const float wSt = 1.0f - smoothstepf(0.1f, 0.28f, localType);
            const float wCu = smoothstepf(0.38f, 0.55f, localType);
            const float wSc = std::max(1.0f - wSt - wCu, 0.0f);
            const float cbLocal = smoothstepf(0.65f, 1.0f, localType);
            const float cellSize = 3000.0f * scale * glm::mix(0.75f, 1.5f, regSize);
            const vec2 warp = vec2(fbm(q / (cellSize * 3.0f) + evolution * 0.05f, 3), fbm(q / (cellSize * 3.0f) + 31.7f - evolution * 0.04f, 3)) - 0.5f;
            float randomLarge, randomSmall;
            const float large = convectiveCells(q / cellSize + warp * 1.2f, randomLarge, 0.3f, 0.95f);
            float small = convectiveCells(q / (cellSize * 0.4f) + warp * 0.8f + vec2(17.3f, -4.1f), randomSmall, 0.3f, 0.9f);
            const float smallShare = 1.0f - smoothstepf(0.3f, 0.7f, regSize);
            small *= glm::mix(0.5f, 0.95f, smallShare) * (1.0f - 0.6f * cbLocal);
            const float cellField = std::max(large, small);
            const float cellRandom = randomLarge;
            const float detail = fbm(q / (cellSize * 0.45f) + vec2(evolution * 0.13f, -evolution * 0.07f), 4);
            const float cluster = fbm(q / (cellSize * 9.0f) + vec2(-evolution * 0.01f, 4.3f), 3);
            const float clusterBoost = (smoothstepf(0.35f, 0.75f, cluster) - 0.35f) * cb * 0.9f;
            const float convective = cellField * 0.75f + (detail - 0.5f) * 0.3f + clusterBoost * 0.5f + 0.1f;
            float randomSc;
            const float scCells = convectiveCells(q / (1500.0f * scale) + warp * 0.6f + vec2(5.1f, 9.4f), randomSc, 0.55f, 0.95f);
            const float scField = scCells * 0.7f + (fbm(q / (5000.0f * scale) + 2.2f, 3) - 0.5f) * 0.4f + 0.2f;
            const float stratiform = fbm(q / (cellSize * 2.4f) + vec2(evolution * 0.02f, 0.0f), 5);
            const float stN = 0.05f + 0.9f * (stratiform - 0.26f) / 0.455f;
            const float scN = 0.05f + 0.9f * (scField - 0.17f) / 0.564f;
            const float cuN = 0.05f + 0.9f * (convective - 0.13f) / 0.55f;
            const float field = wSt * stN + wSc * scN + wCu * cuN;
            if (std::getenv("WEATHER_FIELDQ")) {
                g_fieldSamples[static_cast<size_t>(y) * size + x] = vec4(stratiform, scField, convective, field);
            }
            const float gain = wSt * 1.05f + wSc * 1.5f + wCu * glm::mix(2.0f, 0.72f, smoothstepf(0.35f, 0.95f, convection));
            const float c = std::min(localCover * gain, 1.0f);
            float presence = smoothstepf(1.0f - c - 0.18f, 1.0f - c + 0.18f, field) * smoothstepf(0.0f, 0.03f, coverage);
            presence = coverage >= 0.999f ? std::max(presence, 0.85f) : presence;
            if (W.shadowMap.w > 0.0f) {
                const vec2 observer = vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w - vec2(W.cloudMotion);
                const vec2 rel = q - observer;
                float r = glm::length(rel);
                vec2 sunAz(W.sunDirection.x, W.sunDirection.z);
                const float sunLen = glm::length(sunAz);
                if (sunLen > 0.05f && !std::getenv("WEATHER_NO_CORRIDOR")) {
                    sunAz /= sunLen;
                    const float along = glm::dot(rel, sunAz);
                    r = std::min(r, W.shadowMap.w * 0.6f + std::max(-along, 0.0f));
                }
                presence *= smoothstepf(W.shadowMap.w * 0.6f, W.shadowMap.w * 1.2f, r);
            }
            const float cuBase = std::clamp((regBase - 0.35f) * 600.0f + (cellRandom - 0.5f) * 80.0f, 0.0f, 250.0f);
            const float scBase = std::clamp((regBase - 0.35f) * 500.0f, 0.0f, 200.0f);
            const float stBase = std::clamp((regBase - 0.35f) * 250.0f, 0.0f, 100.0f);
            const float base = (wSt * stBase + wSc * scBase + wCu * cuBase) / thickness;
            const float growth = convection * glm::mix(1.6f, 0.8f, convection);
            const float towerLarge = large * presence * growth * glm::mix(0.3f, 1.2f, std::pow(randomLarge, 1.6f));
            const float towerSmall = small * presence * 0.45f * growth * glm::mix(0.3f, 1.2f, std::pow(randomSmall, 1.6f));
            const float minimumDepth = (150.0f + 350.0f * cellField * presence) / thickness;
            const float cuTop = cuBase / thickness + minimumDepth + std::max(towerLarge, towerSmall) + std::max(clusterBoost, 0.0f) * convection * 1.4f * cbLocal +
                                (detail - 0.5f) * 0.1f * presence;
            float scTop = (scBase + 300.0f + 450.0f * randomSc * scCells) / thickness;
            float stTop = (stBase + 200.0f + 300.0f * stratiform) / thickness;
            float cuTopDeck = cuTop;
            if (!std::getenv("WEATHER_NO_DECK")) {
                const float deck = smoothstepf(0.85f, 1.0f, localCover) * smoothstepf(0.75f, 1.0f, coverage);
                stTop = glm::mix(stTop, 1.0f, deck);
                scTop = glm::mix(scTop, 1.0f, deck);
                cuTopDeck = std::max(cuTop, glm::mix(cuTop, 0.5f, deck));
            }
            const float towerTop = std::clamp(wSt * stTop + wSc * scTop + wCu * cuTopDeck, base + 0.03f, 1.0f);
            const float anvil = smoothstepf(0.8f, 0.98f, towerTop) * smoothstepf(0.1f, 0.5f, presence + std::max(clusterBoost, 0.0f)) * cb;
            const float density = wSt * 1.0f + wSc * 0.9f + wCu * (glm::mix(0.88f, 1.12f, cellRandom) + 0.1f * cbLocal);
            const float erosion = wSt * 0.5f + wSc * 0.8f + wCu * 1.0f;
            const size_t i = static_cast<size_t>(y) * size + x;
            weatherMap.data[i] = vec4(presence, towerTop, anvil, cellRandom);
            weatherMap2.data[i] = vec4(std::clamp(base, 0.0f, 0.95f), localType, density, erosion);
        }
    });
}

// ---------------------------------------------------------------------------------------------
// weather_lut.comp / cloud_shadow.comp
// ---------------------------------------------------------------------------------------------
void generateTransmittance() {
    transmittanceLut.w = 256;
    transmittanceLut.h = 64;
    transmittanceLut.data.assign(256 * 64, vec4(1.0f));
    parallelRows(64, [&](int y) {
        for (int x = 0; x < 256; ++x) {
            const float xMu = (x + 0.5f) / 256.0f, xR = (y + 0.5f) / 64.0f;
            const float H = std::sqrt(kAtmosphereTop * kAtmosphereTop - kPlanetRadius * kPlanetRadius);
            const float rho = H * xR;
            const float r = std::sqrt(rho * rho + kPlanetRadius * kPlanetRadius);
            const float dMin = kAtmosphereTop - r, dMax = rho + H;
            const float d = dMin + xMu * (dMax - dMin);
            const float mu = d <= 0.0f ? 1.0f : std::clamp((H * H - rho * rho - d * d) / (2.0f * r * d), -1.0f, 1.0f);
            const float b = r * mu;
            const float len = std::max(-b + std::sqrt(std::max(b * b - (r * r - kAtmosphereTop * kAtmosphereTop), 0.0f)), 0.0f);
            const float dt = len / 64.0f;
            vec3 depth(0.0f);
            for (int i = 0; i < 64; ++i) {
                const float t = (i + 0.5f) * dt;
                const float ri = std::sqrt(r * r + t * t + 2.0f * r * mu * t);
                depth += airAt(ri - kPlanetRadius).extinction * dt;
            }
            transmittanceLut.data[static_cast<size_t>(y) * 256 + x] = vec4(glm::exp(-glm::min(depth, vec3(80.0f))), 1.0f);
        }
    });
}

float shadowHashJitter(ivec2 p, uint32_t frame) {
    uint32_t h = static_cast<uint32_t>(p.x) * 1597334677u ^ static_cast<uint32_t>(p.y) * 3812015801u ^ frame * 2654435761u;
    h = (h ^ (h >> 15u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    h ^= h >> 16u;
    return static_cast<float>(h & 0xFFFFFFu) / 16777216.0f;
}

// mode 0: before 2026-11-15 (20 steps, static IGN jitter); 1: cloud_shadow.comp now (12..32 steps,
// per-frame hash jitter, exponential history - the steady state after 'frames' frames);
// 2: reference (256 midpoint steps).
void generateCloudShadow(int size, int mode = -1, int frames = 30) {
    if (mode < 0) mode = kV1 ? 0 : 1;
    cloudShadowMap.w = cloudShadowMap.h = size;
    cloudShadowMap.data.assign(static_cast<size_t>(size) * size, vec4(0.0f));
    const int passes = mode == 1 ? frames : 1;
    for (int pass = 0; pass < passes; ++pass) {
        parallelRows(size, [&](int y) {
            for (int x = 0; x < size; ++x) {
                const vec2 uv = (vec2(x, y) + 0.5f) / static_cast<float>(size);
                const vec2 q = vec2(W.shadowMap) + (uv - 0.5f) * W.shadowMap.z;
                const vec2 local = q - vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w + vec2(W.cloudMotion);
                const float base = W.cloudLayer.x, top = W.cloudLayer.y;
                const vec3 L = vec3(W.sunDirection);
                const vec3 start0(local.x, kPlanetRadius + base, local.y);
                const float exitTop = raySphere(start0, L, kPlanetRadius + top).y;
                const vec2 baseHit = raySphere(start0, L, kPlanetRadius + base - 1.0f);
                const bool descends = L.y < 0.0f && baseHit.x > 0.0f;
                const float fullPath = descends ? 0.0f : std::min(std::max(exitTop, 0.0f), 400000.0f);
                const float pathLength = std::min(fullPath, 30000.0f);
                int steps = 20;
                float jitter = fractf(52.9829189f * fractf(glm::dot(vec2(x, y), vec2(0.06711056f, 0.00583715f))));
                if (mode == 1) {
                    steps = std::clamp(static_cast<int>(pathLength / 300.0f), 12, 32);
                    jitter = shadowHashJitter(ivec2(x, y), static_cast<uint32_t>(pass + 1));
                } else if (mode == 2) {
                    steps = 256;
                    jitter = 0.5f;
                }
                const float ds = pathLength / static_cast<float>(steps);
                float depth = 0.0f;
                const vec3 start(local.x, kPlanetRadius + base, local.y);
                for (int i = 0; i < steps; ++i) depth += cloudDensity(start + L * ((i + jitter) * ds), 1).density * ds;
                depth *= W.cloudMisc.y * 0.85f;
                if (fullPath > pathLength + 1.0f)
                    depth += -std::log(std::max(cloudFarSunTransmittance(glm::length(start + L * pathLength) - kPlanetRadius), 1e-6f));
                vec4& texel = cloudShadowMap.data[static_cast<size_t>(y) * size + x];
                texel.x = pass == 0 ? depth : glm::mix(texel.x, depth, 0.2f);
            }
        });
    }
}

// Visibility error of the shadow map modes against the reference (printed by --reconstruct).
void reportShadowMapError(int size) {
    generateCloudShadow(size, 2);
    const std::vector<vec4> reference = cloudShadowMap.data;
    for (int mode = 0; mode < 2; ++mode) {
        generateCloudShadow(size, mode);
        double se = 0.0, grad = 0.0, gradRef = 0.0;
        for (int y = 0; y < size; ++y)
            for (int x = 0; x < size; ++x) {
                const size_t i = static_cast<size_t>(y) * size + x;
                const double v = std::exp(-cloudShadowMap.data[i].x), r = std::exp(-reference[i].x);
                se += (v - r) * (v - r);
                if (x + 1 < size) {
                    grad += std::abs(v - std::exp(-cloudShadowMap.data[i + 1].x));
                    gradRef += std::abs(r - std::exp(-reference[i + 1].x));
                }
            }
        std::printf("SHADOWMAP %s: sun visibility RMSE vs 256-step reference %.4f, mean |texel-to-texel change| %.4f (reference %.4f)\n",
                    mode == 0 ? "before (20 steps, static IGN)" : "now (12-32 steps, accumulated)", std::sqrt(se / (static_cast<double>(size) * size)),
                    grad / (static_cast<double>(size) * (size - 1)), gradRef / (static_cast<double>(size) * (size - 1)));
    }
}

// ---------------------------------------------------------------------------------------------
// Uniforms from a weather frame (mirror of WeatherRenderer::fillUniforms)
// ---------------------------------------------------------------------------------------------
void fillUniforms(const weather::WeatherFrame& f, int viewSteps) {
    using C = weather::AtmosphereConstants;
    const weather::WeatherParams& p = f.params;
    W.cameraPosition = vec4(0.0f, 1.7f, 0.0f, 1.0f);
    W.sunDirection = vec4(f.sunDirection, glm::radians(0.27f));
    W.solarIrradiance = vec4(C::solarTint() * (C::kSolarIrradiance * p.sunIntensity), 1.7f + 1.7f);
    const float turbidity = std::max(p.turbidity, 0.5f);
    W.rayleighScattering = vec4(C::rayleighScattering(), C::mieScatteringBase().x * turbidity);
    W.mieAbsorption = vec4(C::mieAbsorptionBase().x * turbidity, 0.8f, 0.4f, 0.15f);
    W.ozoneAbsorption = vec4(C::ozoneAbsorption(), 0.0f);
    const vec2 layer = weather::cloudLayer(p);
    W.cloudLayer = vec4(layer.x, layer.y, std::clamp(p.cloudCoverage, 0.0f, 1.0f), std::max(p.cloudDensity, 0.0f));
    W.cloudShape = vec4(std::clamp(p.cloudType, 0.0f, 1.0f), std::clamp(p.convection, 0.0f, 1.0f), std::clamp(p.erosion, 0.0f, 1.0f),
                              std::clamp(p.anvil, 0.0f, 1.0f));
    W.cloudMotion = vec4(f.cloudOffset, f.cloudEvolution, std::max(p.cloudScale, 0.2f));
    W.cloudQuality = vec4(static_cast<float>(viewSteps), 6.0f, 40.0f, 0.0f);
    W.cloudMisc = vec4(std::clamp(p.cirrus, 0.0f, 1.0f), 0.06f, 70000.0f, 1.0f);
    W.wind = vec4(f.windVector, f.gust, 0.0f);
    W.fog = vec4(std::max(p.fogDensity, 0.0f) * 0.001f, std::max(p.fogHeight, 1.0f), 0.0f, 1.0f);
    W.lightning = vec4(0.0f);
    const vec2 cloudCamera = -f.cloudOffset;
    const float texel = 160000.0f / 1024.0f;
    W.shadowMap = vec4(glm::floor(cloudCamera / texel) * texel, 40000.0f, std::max(p.clearRadius, 0.0f) * 1000.0f);
    W.groundIrradiance = vec4(f.sunIrradiance, f.overcast);
    W.skyAmbient = vec4(f.diffuseIrradiance / W_PI, 0.0f);
    W.skyZenith = vec4(f.skyZenith, 0.0f);
    const float precip = f.rainExtinction + f.snowExtinction;
    const float g = precip > 0.0f ? (f.rainExtinction * weather::kRainAsymmetry + f.snowExtinction * weather::kSnowAsymmetry) / precip
                                  : weather::kRainAsymmetry;
    W.precipitation2 = vec4(f.rainExtinction, f.snowExtinction, g, 0.0f);
    W.skyAboveClouds = vec4(f.skyAboveClouds, 0.0f);
    W.sunAboveClouds = vec4(f.sunAboveClouds, 0.0f);
}

// ---------------------------------------------------------------------------------------------
// cloud_layer.comp (statistics converged over 16 frame patterns, then the far field)
// ---------------------------------------------------------------------------------------------
float layerHash(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return static_cast<float>(x & 0xFFFFFFu) / 16777216.0f;
}

void generateCloudProfile(int framePatterns = 16) {
    cloudLayerProfile.w = kCloudProfileBins;
    cloudLayerProfile.h = 2;
    cloudLayerProfile.data.assign(static_cast<size_t>(kCloudProfileBins) * 2, vec4(0.0f, 1500.0f, 0.0f, 0.0f));
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    const int kSamples = 96;
    const float kSpacing = 150.0f;
    const vec2 cam = vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w;
    const vec2 centre = cam - vec2(W.cloudMotion);
    parallelRows(kCloudProfileBins, [&](int bin) {
        const float h = base + (static_cast<float>(bin) + 0.5f) / kCloudProfileBins * (top - base);
        double cloudy = 0.0, starts = 0.0, sigmaSum = 0.0, total = 0.0;
        for (uint32_t frame = 1; frame <= static_cast<uint32_t>(framePatterns); ++frame) {
            const float shiftRandom = layerHash(frame * 131u + static_cast<uint32_t>(bin) * 7u + 3u);
            const vec2 sunAz(W.sunDirection.x, W.sunDirection.z);
            const bool sunSide = glm::length(sunAz) > 0.1f;
            const float angle = static_cast<float>(frame) * 2.39996323f + static_cast<float>(bin) * 0.7f;
            const vec2 along = sunSide ? glm::normalize(sunAz) : vec2(std::cos(angle), std::sin(angle));
            const vec2 across(-along.y, along.x);
            for (int lane = 0; lane < 64; ++lane) {
                const float offset = (static_cast<float>(lane) + layerHash(frame * 64u + static_cast<uint32_t>(bin))) / 64.0f - 0.5f;
                const vec2 origin = sunSide ? centre + across * (offset * 48000.0f) + along * (shiftRandom * (74000.0f - kSamples * kSpacing))
                                            : centre + across * (offset * 96000.0f) + along * ((shiftRandom - 0.5f) * 96000.0f - 0.5f * kSamples * kSpacing);
                bool previous = false;
                for (int i = 0; i < kSamples; ++i) {
                    const vec2 q = origin + along * (static_cast<float>(i) * kSpacing);
                    const vec2 local = q - cam + vec2(W.cloudMotion);
                    const float sigma = cloudDensity(vec3(local.x, kPlanetRadius + h, local.y), 1).density * W.cloudMisc.y * 0.85f;
                    const bool inCloud = sigma > 2e-3f;
                    if (inCloud) {
                        cloudy += 1.0;
                        sigmaSum += sigma;
                        if (!previous) starts += 1.0;
                    }
                    previous = inCloud;
                    total += 1.0;
                }
            }
        }
        const float cover = static_cast<float>(cloudy / total);
        const float chord = starts > 0.0 ? static_cast<float>(cloudy * kSpacing / starts) : 1500.0f;
        const float sigmaCloud = cloudy > 0.0 ? static_cast<float>(sigmaSum / cloudy) : 0.0f;
        cloudLayerProfile.data[static_cast<size_t>(bin)] = vec4(cover, std::clamp(chord, kSpacing, 200000.0f), sigmaCloud, cover * sigmaCloud);
    });
    // Far field (mode 1): the CPU twin of the shader's Markov propagation.
    const auto statsAt = [&](float hs) {
        const float x = std::clamp((hs - base) / std::max(top - base, 1.0f) * kCloudProfileBins - 0.5f, 0.0f, static_cast<float>(kCloudProfileBins - 1));
        const int i0 = static_cast<int>(std::floor(x));
        const int i1 = std::min(i0 + 1, kCloudProfileBins - 1);
        return glm::mix(cloudLayerProfile.data[static_cast<size_t>(i0)], cloudLayerProfile.data[static_cast<size_t>(i1)], x - static_cast<float>(i0));
    };
    const vec3 L = vec3(W.sunDirection);
    const float binHeight = (top - base) / kCloudProfileBins;
    for (int bin = 0; bin < kCloudProfileBins; ++bin) {
        const float h = base + (static_cast<float>(bin) + 0.5f) / kCloudProfileBins * (top - base);
        const vec3 o(0.0f, kPlanetRadius + h, 0.0f);
        const float exitTop = raySphere(o, L, kPlanetRadius + top).y;
        const vec2 baseHit = raySphere(o, L, kPlanetRadius + base);
        float pathEnd = std::max(exitTop, 0.0f);
        if (L.y < 0.0f && baseHit.x > 0.0f) pathEnd = std::min(pathEnd, baseHit.x);
        pathEnd = std::min(pathEnd, 400000.0f);
        const float ds = pathEnd / 48.0f;
        const vec4 s0 = statsAt(h);
        vec2 psi(1.0f - std::clamp(s0.x, 0.0f, 0.9999f), std::clamp(s0.x, 0.0f, 0.9999f));
        for (int i = 0; i < 48; ++i) {
            const float hs = glm::length(o + L * ((static_cast<float>(i) + 0.5f) * ds)) - kPlanetRadius;
            const vec4 st = statsAt(hs);
            psi = weather::markovPropagate(psi, st.x, st.y, st.z, ds);
            if (psi.x + psi.y < 1e-7f) break;
        }
        float above = 0.5f * cloudLayerProfile.data[static_cast<size_t>(bin)].w * binHeight, below = above;
        for (int k = 0; k < kCloudProfileBins; ++k) {
            const float w = cloudLayerProfile.data[static_cast<size_t>(k)].w * binHeight;
            if (k > bin) above += w;
            if (k < bin) below += w;
        }
        cloudLayerProfile.data[static_cast<size_t>(kCloudProfileBins + bin)] = vec4(std::clamp(psi.x + psi.y, 0.0f, 1.0f), above, below, 0.0f);
    }
    W.flags |= kFlagCloudStats;
    if (std::getenv("WEATHER_PROFILE")) {
        for (int bin = 0; bin < kCloudProfileBins; bin += 2) {
            const vec4 a = cloudLayerProfile.data[static_cast<size_t>(bin)], b = cloudLayerProfile.data[static_cast<size_t>(kCloudProfileBins + bin)];
            std::printf("PROFILE h %6.0f m  cover %.3f chord %6.0f m sigma_cloud %.4f mean %.5f | farT %.4f tauAbove %.2f tauBelow %.2f\n",
                        base + (bin + 0.5f) / kCloudProfileBins * (top - base), a.x, a.y, a.z, a.w, b.x, b.y, b.z);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// sky_lighting.comp: SH projection of the sky the engine's cube holds (here: renderSky directly,
// with the cube's step counts), iterated for the closed loop clouds <-> sky light.
// ---------------------------------------------------------------------------------------------
void computeSkyLighting(int directions = 768) {
    vec3 acc[9];
    for (vec3& a : acc) a = vec3(0.0f);
    std::vector<std::array<vec3, 9>> perDir(static_cast<size_t>(directions));
    parallelRows(directions, [&](int k) {
        const float i = static_cast<float>(k) + 0.5f;
        const float z = 1.0f - 2.0f * i / static_cast<float>(directions);
        const float r = std::sqrt(std::max(1.0f - z * z, 0.0f));
        const float phi = i * 2.39996323f;
        const vec3 dir(r * std::cos(phi), z, r * std::sin(phi));
        const vec3 L = glm::min(renderSky(dir, 40, 4, 6, 0.5f).radiance, vec3(60000.0f));
        const float y[9] = {0.282095f, 0.488603f * dir.y, 0.488603f * dir.z, 0.488603f * dir.x, 1.092548f * dir.x * dir.y,
                            1.092548f * dir.y * dir.z, 0.315392f * (3.0f * dir.z * dir.z - 1.0f), 1.092548f * dir.x * dir.z,
                            0.546274f * (dir.x * dir.x - dir.y * dir.y)};
        for (int c = 0; c < 9; ++c) perDir[static_cast<size_t>(k)][static_cast<size_t>(c)] = L * y[c];
    });
    for (const auto& d : perDir)
        for (int c = 0; c < 9; ++c) acc[c] += d[static_cast<size_t>(c)];
    const float weight = 4.0f * W_PI / static_cast<float>(directions);
    for (int c = 0; c < 9; ++c) skyLight.sh[c] = vec4(acc[c] * weight, 0.0f);
    const float A0 = W_PI, A1 = 2.0f * W_PI / 3.0f, A2 = W_PI / 4.0f;
    const vec3 up = A0 * 0.282095f * vec3(skyLight.sh[0]) + A1 * 0.488603f * vec3(skyLight.sh[1]) +
                    A2 * (-0.315392f * vec3(skyLight.sh[6]) - 0.546274f * vec3(skyLight.sh[8]));
    skyLight.irradianceUp = vec4(glm::max(up, vec3(0.0f)), cloudFarSunTransmittance(0.5f * (W.cloudLayer.x + W.cloudLayer.y)));
    skyLight.averageRadiance = vec4(glm::max(vec3(skyLight.sh[0]) * 0.282095f, vec3(0.0f)), 1.0f);
    float cover = 0.0f;
    for (int k = 0; k < kCloudProfileBins; k += 2) {
        const float h = W.cloudLayer.x + (static_cast<float>(k) + 0.5f) / kCloudProfileBins * (W.cloudLayer.y - W.cloudLayer.x);
        cover = std::max(cover, cloudLayerStats(h).x);
    }
    const float tauMean = cloudFarField(W.cloudLayer.x).y + cloudFarField(W.cloudLayer.x).z;
    skyLight.feedback = vec4(cloudSunVisibility(planetCamera()), regionalSunVisibility(), tauMean, cover);
    W.flags |= kFlagSkyLight;
}

weather::GpuLightingFeedback lightingFeedback() {
    weather::GpuLightingFeedback f;
    f.valid = true;
    f.skyIrradiance = vec3(skyLight.irradianceUp);
    f.averageRadiance = vec3(skyLight.averageRadiance);
    f.localSunVisibility = skyLight.feedback.x;
    f.regionalSunVisibility = skyLight.feedback.y;
    f.tauMean = skyLight.feedback.z;
    f.cover = skyLight.feedback.w;
    f.midLayerSunVisibility = skyLight.irradianceUp.w;
    return f;
}

float linearToSrgb(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}
vec3 aces(vec3 x) { return glm::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f); }

// ---------------------------------------------------------------------------------------------
// Cloud field statistics (--cloud-stats): model-agnostic measurements of the density field
// ---------------------------------------------------------------------------------------------
// Columns on a 100 m grid over 24 x 24 km around the camera are marched vertically (eroded
// density, 96 steps): a column is cloudy where its vertical optical depth exceeds 0.5. Connected
// cloudy columns form one cloud; per cloud: equivalent diameter, base and top altitude. Sky cover
// is measured from the ground: the share of directions above 10 degrees (uniform in solid angle)
// whose cloud transmittance is below 0.5 - what an observer calls "cloud cover".
double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5))];
}
void describe(const char* name, const std::vector<double>& v, const char* unit) {
    double m = 0.0, s2 = 0.0;
    for (double x : v) m += x;
    m /= std::max<size_t>(v.size(), 1);
    for (double x : v) s2 += (x - m) * (x - m);
    const double sd = std::sqrt(s2 / std::max<size_t>(v.size(), 1));
    std::printf("  %-22s n %5zu  mean %8.0f %s  sd %7.0f  CV %.2f  p10 %7.0f  p50 %7.0f  p90 %7.0f\n", name, v.size(), m, unit, sd,
                m > 0.0 ? sd / m : 0.0, percentile(v, 0.1), percentile(v, 0.5), percentile(v, 0.9));
}

void cloudStats() {
    if (!g_fieldSamples.empty()) {
        const char* names[4] = {"stratus", "stratocumulus", "cumulus", "mixed"};
        for (int k = 0; k < 4; ++k) {
            std::vector<double> v;
            for (int y = 384; y < 640; y += 2)
                for (int x = 384; x < 640; x += 2) v.push_back(g_fieldSamples[static_cast<size_t>(y) * 1024 + x][k]);
            std::printf("FIELD %-14s q05 %.3f q20 %.3f q35 %.3f q50 %.3f q65 %.3f q80 %.3f q95 %.3f\n", names[k], percentile(v, 0.05),
                        percentile(v, 0.2), percentile(v, 0.35), percentile(v, 0.5), percentile(v, 0.65), percentile(v, 0.8), percentile(v, 0.95));
        }
    }
    const float base = W.cloudLayer.x, top = W.cloudLayer.y;
    const int n = 240;
    const float spacing = 100.0f;
    const vec2 cam = vec2(W.cameraPosition.x, W.cameraPosition.z) / W.cameraPosition.w;
    std::vector<float> depth(static_cast<size_t>(n) * n), lo(depth.size(), 0.0f), hi(depth.size(), 0.0f);
    parallelRows(n, [&](int y) {
        for (int x = 0; x < n; ++x) {
            const vec2 local = (vec2(x, y) - 0.5f * static_cast<float>(n) + 0.5f) * spacing;
            const size_t i = static_cast<size_t>(y) * n + x;
            float tau = 0.0f, first = -1.0f, last = -1.0f;
            const int steps = 96;
            const float dh = (top - base) / static_cast<float>(steps);
            for (int k = 0; k < steps; ++k) {
                const float h = base + (static_cast<float>(k) + 0.5f) * dh;
                const float d = cloudDensity(vec3(local.x + cam.x * 0.0f, kPlanetRadius + h, local.y), 0).density;
                tau += d * W.cloudMisc.y * dh;
                if (d > 0.02f) {
                    if (first < 0.0f) first = h;
                    last = h;
                }
            }
            depth[i] = tau;
            lo[i] = first;
            hi[i] = last;
        }
    });
    // Connected components (4-neighbour) of columns with optical depth > 0.5.
    std::vector<int> label(depth.size(), -1);
    std::vector<double> diameters, thickness, bases, tops;
    double cloudyColumns = 0.0;
    for (size_t start = 0; start < depth.size(); ++start) {
        if (depth[start] <= 0.5f || label[start] >= 0) continue;
        std::vector<size_t> stack{start};
        label[start] = static_cast<int>(diameters.size());
        double area = 0.0;
        float minBase = 1e9f, maxTop = -1e9f;
        while (!stack.empty()) {
            const size_t i = stack.back();
            stack.pop_back();
            area += spacing * spacing;
            if (lo[i] >= 0.0f) minBase = std::min(minBase, lo[i]);
            maxTop = std::max(maxTop, hi[i]);
            const int x = static_cast<int>(i % n), y = static_cast<int>(i / n);
            const int nx[4] = {x + 1, x - 1, x, x}, ny[4] = {y, y, y + 1, y - 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] < 0 || ny[k] < 0 || nx[k] >= n || ny[k] >= n) continue;
                const size_t j = static_cast<size_t>(ny[k]) * n + nx[k];
                if (depth[j] > 0.5f && label[j] < 0) {
                    label[j] = label[start];
                    stack.push_back(j);
                }
            }
        }
        cloudyColumns += area / (spacing * spacing);
        diameters.push_back(2.0 * std::sqrt(area / W_PI));
        if (area >= 4.0 * spacing * spacing) { // clouds of at least 4 columns for the vertical statistics
            thickness.push_back(maxTop - minBase);
            bases.push_back(minBase);
            tops.push_back(maxTop);
        }
    }
    // Sky cover from the ground.
    int covered = 0;
    const int dirs = 3000;
    const float s0 = std::sin(glm::radians(10.0f));
    std::vector<int> hits(static_cast<size_t>(dirs), 0);
    parallelRows(dirs, [&](int k) {
        const float u = (static_cast<float>(k) + 0.5f) / static_cast<float>(dirs);
        const float sinE = s0 + (1.0f - s0) * u;
        const float az = 2.0f * W_PI * fractf(static_cast<float>(k) * 0.61803399f);
        const float cosE = std::sqrt(std::max(0.0f, 1.0f - sinE * sinE));
        const vec3 d(cosE * std::sin(az), sinE, cosE * std::cos(az));
        hits[static_cast<size_t>(k)] = renderSky(d, 72, 2, 4, 0.5f).cloudTransmittance < 0.5f ? 1 : 0;
    });
    for (int h : hits) covered += h;
    std::printf("CLOUDSTATS coverage parameter %.2f, type %.2f: sky cover from the ground %.2f, vertical projection %.2f, %zu clouds in 24 x 24 km\n",
                W.cloudLayer.z, W.cloudShape.x, static_cast<double>(covered) / dirs, cloudyColumns / (static_cast<double>(n) * n), diameters.size());
    describe("diameter", diameters, "m");
    describe("thickness", thickness, "m");
    describe("base altitude", bases, "m");
    describe("top altitude", tops, "m");
}

// ---------------------------------------------------------------------------------------------
// Reconstruction emulation (sky_render.comp mode 0 + sky_resolve.comp, static camera)
// ---------------------------------------------------------------------------------------------
// Replays the GPU's half-resolution sky view pipeline on the CPU for N frames: quarter-rate
// marching, the per-pixel jitter and the temporal resolve, in the variant before the 2026-11-15
// fix ("old") and after it ("new"). Measures the residual error against a converged reference
// (many stratified jitters per pixel) - in particular a systematic 2 x 2 pattern and the
// diagonal correlation that the IGN jitter leaves behind when nothing accumulates.
vec3 toYCoCg(vec3 c) { return vec3(0.25f * c.r + 0.5f * c.g + 0.25f * c.b, 0.5f * c.r - 0.5f * c.b, -0.25f * c.r + 0.5f * c.g - 0.25f * c.b); }
vec3 fromYCoCg(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
vec3 compressC(vec3 c) { return c / (1.0f + std::max(c.r, std::max(c.g, c.b))); }
vec3 expandC(vec3 c) { return c / std::max(1.0f - std::max(c.r, std::max(c.g, c.b)), 1e-4f); }

struct ReconResult {
    std::vector<vec4> image;   // half resolution, final frame
    double relRmse = 0.0, clearRmse = 0.0, classBias = 0.0, diagCorr = 0.0, axisCorr = 0.0;
};

ReconResult emulateReconstruction(bool fixed, int hw, int hh, int frames, int steps, const std::vector<vec3>& dirs,
                                  const std::vector<float>& reference, const std::vector<float>& clearSky) {
    std::vector<vec4> raw(static_cast<size_t>(hw) * hh), view(raw.size()), history(raw.size());
    bool historyValid = false;
    for (int frame = 1; frame <= frames; ++frame) {
        const bool quarter = historyValid; // quarter rate needs history (both variants)
        parallelRows(hh, [&](int y) {
            for (int x = 0; x < hw; ++x) {
                const size_t i = static_cast<size_t>(y) * hw + x;
                const uint32_t cls = static_cast<uint32_t>((x & 1) + 2 * (y & 1));
                if (quarter && cls != (static_cast<uint32_t>(frame) & 3u)) {
                    raw[i] = vec4(0.0f, 0.0f, 0.0f, -2.0f);
                    continue;
                }
                float jitter;
                if (fixed && quarter)
                    jitter = fractf(wNoise(vec2(x >> 1, y >> 1), static_cast<float>(frame >> 2)) + 0.25f * static_cast<float>(cls));
                else
                    jitter = wNoise(vec2(x, y), static_cast<float>(frame));
                const SkyResult sky = renderSky(dirs[i], steps, 6, 10, jitter);
                raw[i] = vec4(glm::min(sky.radiance, vec3(60000.0f)), sky.cloudTransmittance);
            }
        });
        parallelRows(hh, [&](int y) {
            for (int x = 0; x < hw; ++x) {
                const size_t i = static_cast<size_t>(y) * hw + x;
                const vec4 current = raw[i];
                const int radius = (fixed && quarter) ? 2 : 1;
                vec3 m1(0.0f), m2(0.0f);
                vec4 sum(0.0f);
                float count = 0.0f;
                for (int dy = -radius; dy <= radius; ++dy)
                    for (int dx = -radius; dx <= radius; ++dx) {
                        const vec4 s = raw[static_cast<size_t>(std::clamp(y + dy, 0, hh - 1)) * hw + std::clamp(x + dx, 0, hw - 1)];
                        if (s.a < 0.0f) continue;
                        const vec3 c = toYCoCg(compressC(vec3(s)));
                        m1 += c;
                        m2 += c * c;
                        sum += s;
                        count += 1.0f;
                    }
                const float n = std::max(count, 1.0f);
                const vec3 mean = m1 / n;
                vec3 sigma;
                if (fixed) sigma = count > 1.0f ? glm::sqrt(glm::max(m2 / n - mean * mean, vec3(0.0f))) : vec3(1e4f);
                else sigma = count > 0.0f ? glm::sqrt(glm::max(m2 / n - mean * mean, vec3(0.0f))) : vec3(1e4f);
                const vec4 neighbourhood = count > 0.0f ? sum / n : vec4(0.0f, 0.0f, 0.0f, 1.0f);
                const vec4 h = history[i]; // static camera: reprojection is the identity
                vec4 out;
                if (current.a < -1.5f) {
                    out = neighbourhood;
                    if (historyValid) {
                        const vec3 c = glm::clamp(toYCoCg(compressC(vec3(h))), mean - 1.5f * sigma, mean + 1.5f * sigma);
                        out = vec4(expandC(fromYCoCg(c)), h.a);
                    }
                } else if (!historyValid) {
                    out = fixed ? (count > 1.0f ? neighbourhood : current) : neighbourhood;
                } else {
                    vec3 lo = mean - 1.25f * sigma, hi = mean + 1.25f * sigma;
                    if (fixed) {
                        const vec3 c = toYCoCg(compressC(vec3(current)));
                        lo = glm::min(lo, c);
                        hi = glm::max(hi, c);
                    }
                    const vec3 clipped = glm::clamp(toYCoCg(compressC(vec3(h))), lo, hi);
                    const vec3 hc = expandC(fromYCoCg(clipped));
                    out = vec4(glm::mix(hc, vec3(current), 0.1f), h.a + (current.a - h.a) * 0.1f);
                }
                view[i] = out;
            }
        });
        history = view;
        historyValid = true;
    }
    ReconResult r;
    r.image = view;
    // Error statistics (luminance, relative to the reference).
    std::vector<double> e(view.size());
    double se = 0.0, clearSe = 0.0, clearN = 0.0;
    double classSum[4] = {}, classCount[4] = {};
    for (int y = 0; y < hh; ++y)
        for (int x = 0; x < hw; ++x) {
            const size_t i = static_cast<size_t>(y) * hw + x;
            const double L = 0.2126 * view[i].r + 0.7152 * view[i].g + 0.0722 * view[i].b;
            const double ref = std::max<double>(reference[i], 1e-6);
            e[i] = L / ref - 1.0;
            se += e[i] * e[i];
            if (clearSky[i] > 0.5f) {
                clearSe += e[i] * e[i];
                clearN += 1.0;
            }
            const int cls = (x & 1) + 2 * (y & 1);
            classSum[cls] += e[i];
            classCount[cls] += 1.0;
        }
    {
        // Clear-sky error by image band (top to bottom).
        std::printf("  clear-sky RMSE by band (top..bottom):");
        for (int band = 0; band < 4; ++band) {
            double bs = 0.0, bn = 0.0;
            for (int y = band * hh / 4; y < (band + 1) * hh / 4; ++y)
                for (int x = 0; x < hw; ++x) {
                    const size_t i = static_cast<size_t>(y) * hw + x;
                    if (clearSky[i] > 0.5f) { bs += e[i] * e[i]; bn += 1.0; }
                }
            std::printf(" %.4f (%.0f px)", std::sqrt(bs / std::max(bn, 1.0)), bn);
        }
        std::printf("\n");
    }
    r.relRmse = std::sqrt(se / static_cast<double>(e.size()));
    r.clearRmse = std::sqrt(clearSe / std::max(clearN, 1.0));
    double cmin = 1e9, cmax = -1e9;
    for (int c = 0; c < 4; ++c) {
        const double m = classSum[c] / std::max(classCount[c], 1.0);
        cmin = std::min(cmin, m);
        cmax = std::max(cmax, m);
    }
    r.classBias = cmax - cmin;
    double c11 = 0.0, c10 = 0.0, var = 0.0;
    for (int y = 0; y + 1 < hh; ++y)
        for (int x = 0; x + 1 < hw; ++x) {
            const size_t i = static_cast<size_t>(y) * hw + x;
            c11 += e[i] * e[i + hw + 1];
            c10 += e[i] * e[i + 1];
            var += e[i] * e[i];
        }
    r.diagCorr = c11 / std::max(var, 1e-30);
    {
        double c01 = 0.0, v = 0.0;
        for (int y = 0; y + 1 < hh; ++y)
            for (int x = 0; x < hw; ++x) {
                const size_t i = static_cast<size_t>(y) * hw + x;
                c01 += e[i] * e[i + hw];
                v += e[i] * e[i];
            }
        std::printf("  error correlation at a vertical offset of one pixel: %+.3f\n", c01 / std::max(v, 1e-30));
    }
    r.axisCorr = c10 / std::max(var, 1e-30);
    return r;
}

int runReconstruction(int width, int height, int frames, int steps, const vec3& forward, const vec3& right, const vec3& up, float tanHalf,
                      float exposure, const std::string& out) {
    const int hw = std::max(1, (width + 1) / 2), hh = std::max(1, (height + 1) / 2);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    std::vector<vec3> dirs(static_cast<size_t>(hw) * hh);
    for (int y = 0; y < hh; ++y)
        for (int x = 0; x < hw; ++x) {
            const vec2 ndc = (vec2(x, y) + 0.5f) / vec2(hw, hh) * 2.0f - 1.0f;
            dirs[static_cast<size_t>(y) * hw + x] = glm::normalize(forward + right * (ndc.x * tanHalf * aspect) - up * (ndc.y * tanHalf));
        }
    reportShadowMapError(512);
    // Converged reference: 32 stratified jitters per pixel, on the 256-step shadow map.
    generateCloudShadow(512, 2);
    std::vector<float> reference(dirs.size()), clearSky(dirs.size());
    parallelRows(hh, [&](int y) {
        for (int x = 0; x < hw; ++x) {
            const size_t i = static_cast<size_t>(y) * hw + x;
            vec3 sum(0.0f);
            float minT = 1.0f;
            for (int k = 0; k < 32; ++k) {
                const SkyResult sky = renderSky(dirs[i], steps, 6, 10, (k + 0.5f) / 32.0f);
                sum += glm::min(sky.radiance, vec3(60000.0f));
                minT = std::min(minT, sky.cloudTransmittance);
            }
            sum /= 32.0f;
            clearSky[i] = minT > 0.995f ? 1.0f : 0.0f;
            reference[i] = 0.2126f * sum.r + 0.7152f * sum.g + 0.0722f * sum.b;
        }
    });
    generateCloudShadow(512); // the variant being measured (WEATHER_V1 or current)
    int status = 0;
    for (int variant = 0; variant < 2; ++variant) {
        const ReconResult r = emulateReconstruction(variant == 1, hw, hh, frames, steps, dirs, reference, clearSky);
        std::printf("RECON %s: %d frames, half res %dx%d: relative RMSE %.5f (clear sky %.5f), 2x2 class bias %.5f, error correlation "
                    "diagonal %+.3f axis %+.3f\n",
                    variant == 1 ? "fixed  " : "before ", frames, hw, hh, r.relRmse, r.clearRmse, r.classBias, r.diagCorr, r.axisCorr);
        // Images: the resolved view (tone mapped) and its error x 25 around grey.
        std::vector<unsigned char> img(static_cast<size_t>(hw) * hh * 3), err(img.size());
        for (size_t i = 0; i < r.image.size(); ++i) {
            const vec3 c = aces(vec3(r.image[i]) * exposure);
            const float L = 0.2126f * r.image[i].r + 0.7152f * r.image[i].g + 0.0722f * r.image[i].b;
            const float ev = std::clamp(0.5f + 5.0f * (L / std::max(reference[i], 1e-6f) - 1.0f), 0.0f, 1.0f);
            for (int k = 0; k < 3; ++k) {
                img[i * 3 + k] = static_cast<unsigned char>(linearToSrgb(c[k]) * 255.0f + 0.5f);
                err[i * 3 + k] = static_cast<unsigned char>(ev * 255.0f + 0.5f);
            }
        }
        const std::string tag = variant == 1 ? ".fixed" : ".before";
        stbi_write_png((out + tag + ".png").c_str(), hw, hh, 3, img.data(), hw * 3);
        stbi_write_png((out + tag + ".error.png").c_str(), hw, hh, 3, err.data(), hw * 3);
    }
    return status;
}

} // namespace

int main(int argc, char** argv) {
    std::string presetId = "golden_hour_cumulonimbus";
    std::string out = "weather_preview.png";
    int width = 640, height = 360, steps = 96, frames = 4, reconstructFrames = 0;
    bool cloudStatsOnly = false;
    float yaw = -1000.0f, pitch = 8.0f, fov = 60.0f, evolution = 0.0f, timeOfDay = -1.0f, ev = 0.0f, sunElevationOverride = -1000.0f;
    float sunAzimuthOverride = -1000.0f, rainOverride = -1.0f, coverageOverride = -1.0f;
    bool legacyGround = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--preset") presetId = next();
        else if (a == "--out") out = next();
        else if (a == "--width") width = std::atoi(next());
        else if (a == "--height") height = std::atoi(next());
        else if (a == "--yaw") yaw = static_cast<float>(std::atof(next()));
        else if (a == "--pitch") pitch = static_cast<float>(std::atof(next()));
        else if (a == "--fov") fov = static_cast<float>(std::atof(next()));
        else if (a == "--steps") steps = std::atoi(next());
        else if (a == "--frames") frames = std::max(1, std::atoi(next()));
        else if (a == "--reconstruct") reconstructFrames = std::max(1, std::atoi(next()));
        else if (a == "--cloud-stats") cloudStatsOnly = true;
        else if (a == "--evolution") evolution = static_cast<float>(std::atof(next()));
        else if (a == "--time") timeOfDay = static_cast<float>(std::atof(next()));
        else if (a == "--ev") ev = static_cast<float>(std::atof(next()));
        else if (a == "--sun-elevation") sunElevationOverride = static_cast<float>(std::atof(next()));
        else if (a == "--sun-azimuth") sunAzimuthOverride = static_cast<float>(std::atof(next()));
        else if (a == "--rain") rainOverride = static_cast<float>(std::atof(next()));
        else if (a == "--coverage") coverageOverride = static_cast<float>(std::atof(next()));
        else if (a == "--flat-ground") legacyGround = true;
        else if (a == "--export-presets") {
            // Writes every built-in preset as a preset file (assets/weather_presets).
            const std::string dir = next();
            for (uint32_t k = 0; k < static_cast<uint32_t>(weather::WeatherPreset::Count); ++k) {
                const auto preset = static_cast<weather::WeatherPreset>(k);
                const std::string file = dir + "/" + weather::presetId(preset) + ".txt";
                const bool ok = weather::saveParams(weather::presetParams(preset), file, std::string("Built-in preset: ") + weather::presetName(preset));
                std::printf("%s %s\n", ok ? "wrote" : "FAILED", file.c_str());
            }
            return 0;
        }
    }
    weather::WeatherParams params;
    bool found = false;
    for (uint32_t i = 0; i < static_cast<uint32_t>(weather::WeatherPreset::Count); ++i)
        if (presetId == weather::presetId(static_cast<weather::WeatherPreset>(i))) {
            params = weather::presetParams(static_cast<weather::WeatherPreset>(i));
            found = true;
        }
    if (!found) {
        std::fprintf(stderr, "unknown preset %s\n", presetId.c_str());
        return 1;
    }
    if (timeOfDay >= 0.0f) {
        params.sunFromTime = 1.0f;
        params.timeOfDay = timeOfDay;
    }
    if (sunElevationOverride > -999.0f) {
        params.sunFromTime = 0.0f;
        params.sunElevation = sunElevationOverride;
        if (sunAzimuthOverride > -999.0f) params.sunAzimuth = sunAzimuthOverride;
    }
    if (rainOverride >= 0.0f) params.rainIntensity = rainOverride;
    if (coverageOverride >= 0.0f) params.cloudCoverage = coverageOverride;
    weather::WeatherSystem ws;
    ws.setDeterministic(1);
    ws.setParams(params);
    ws.update(0.0f);
    weather::WeatherFrame frame = ws.frame();
    frame.cloudEvolution = evolution;
    fillUniforms(frame, steps);
    // Default view: towards the sun's azimuth, offset 25 degrees (clouds lit from the side, sun out of frame).
    const float sunAzimuth = glm::degrees(std::atan2(-frame.sunDirection.x, frame.sunDirection.z)); // north +Z, east -X
    if (yaw < -999.0f) yaw = sunAzimuth + 180.0f - 35.0f;

    const auto t0 = std::chrono::steady_clock::now();
    generateTransmittance();
    generateNoise();
    generateWeatherMap(1024);
    // The engine's prepare order: cloud layer profile, cloud shadow map (uses its far field), sky
    // cube -> sky lighting. The sky light feeds back into the clouds and the haze (closed loop): a
    // few iterations reach the state the GPU converges to over frames. The measured values then
    // replace the CPU estimates in the WeatherSystem (exposure), as the GPU readback does.
    const bool newModel = std::getenv("WEATHER_PREV_LIGHTING") == nullptr;
    if (newModel) generateCloudProfile();
    generateCloudShadow(512);
    if (newModel) {
        // The loop converges slowly where precipitation makes the air optically thick (the rain's
        // in-scattering is lit by the average sky radiance it is part of): iterate until the sky
        // light changes by < 1 % (the GPU iterates once per frame and runs to convergence).
        float previous = -1.0f;
        for (int iteration = 0; iteration < 24; ++iteration) {
            computeSkyLighting();
            const float e = skyLight.irradianceUp.y;
            if (std::getenv("WEATHER_ITER")) std::printf("ITER %d skyE %.5f\n", iteration, e);
            if (previous > 0.0f && std::abs(e - previous) < 0.01f * previous) break;
            previous = e;
        }
        ws.setGpuLighting(lightingFeedback());
        ws.update(0.0f);
        const uint32_t flags = W.flags;
        frame = ws.frame();
        frame.cloudEvolution = evolution;
        fillUniforms(frame, steps);
        W.flags = flags;
    }
    {
        // Diagnostics (README "Weather lighting diagnostics"): the quantities the F10 weather tab shows.
        const auto lum = [](vec3 c) { return 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b; };
        const float mu0 = std::max(frame.sunDirection.y, 0.0f);
        const float slantTau = -std::log(std::max(skyLight.feedback.x, 1e-6f));
        std::printf("DIAG preset %s sun_elevation %.2f deg | direct_sun_ground (after air) %.3f, x cloud beam T %.4f -> on horizontal %.4f | "
                    "cloud_tau_vertical_mean %.1f cloud_tau_slant_sun %.1f cover %.2f | regional_beam_T %.4f | diffuse_sky_E %.4f (clear-sky %.4f) | "
                    "ground_E %.4f | extinction_ground %.3f /km (rain %.3f snow %.3f) visibility %.2f km | rain %.1f mm/h | exposure %+.2f EV (meter %.3f)\n",
                    presetId.c_str(), frame.sunElevation, lum(frame.sunIrradiance), frame.directTransmittance,
                    lum(frame.sunIrradiance) * mu0 * frame.directTransmittance, frame.cloudStats.tauMean, slantTau, frame.cloudStats.cover,
                    1.0f - frame.overcast, lum(frame.diffuseIrradiance), lum(frame.skyIrradiance), lum(frame.groundIrradiance),
                    frame.groundExtinction * 1000.0f, frame.rainExtinction * 1000.0f, frame.snowExtinction * 1000.0f,
                    3.912f / std::max(frame.groundExtinction * 1000.0f, 1e-3f), frame.rainIntensity, frame.exposureEv, frame.meteredIlluminance);
        // Apparent contrast of a black target on the horizon at several distances (aerial perspective
        // incl. rain): C = T (L_sky - 0) / L_sky... reported as transmittance and inscatter luminance.
        std::printf("DIAG contrast");
        for (float km : {0.25f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f}) {
            vec3 T(1.0f);
            const int n = 32;
            for (int i = 0; i < n; ++i) T *= glm::exp(-airAt(1.7f).extinction * (km * 1000.0f / n));
            std::printf(" | %.2f km T %.3f", km, lum(T));
        }
        std::printf("\n");
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (std::getenv("WEATHER_SKYDEBUG")) {
        for (float elev : {90.0f, 45.0f, 20.0f, 5.0f}) {
            for (float rel : {0.0f, 180.0f}) {
                const float az = glm::radians(sunAzimuth + rel), el = glm::radians(elev);
                const vec3 d(std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az));
                const float saveMs = W.mieAbsorption.z;
                const SkyResult full = renderSky(d, steps, 6, 32, 0.5f);
                W.mieAbsorption.z = 0.0f;
                const vec3 skyAmbientSave = vec3(W.skyAmbient);
                W.skyAmbient = vec4(0.0f);
                const SkyResult single = renderSky(d, steps, 6, 32, 0.5f);
                W.mieAbsorption.z = saveMs;
                W.skyAmbient = vec4(skyAmbientSave, 0.0f);
                std::printf("elev %4.0f %s: full %.4f %.4f %.4f (b/r %.2f) | single %.4f %.4f %.4f\n", elev, rel == 0.0f ? "sun side " : "anti-sun", full.radiance.r,
                            full.radiance.g, full.radiance.b, full.radiance.b / std::max(full.radiance.r, 1e-6f), single.radiance.r, single.radiance.g,
                            single.radiance.b);
            }
        }
        for (float h : {0.0f, 1000.0f, 2500.0f, 5000.0f, 8000.0f, 11000.0f}) {
            const vec3 sl = sunlightAt(vec3(0.0f, kPlanetRadius + h, 0.0f));
            std::printf("sunlight at %5.0f m: %.3f %.3f %.3f (b/r %.3f)\n", h, sl.r, sl.g, sl.b, sl.b / std::max(sl.r, 1e-6f));
        }
        const vec3 ts = sunlightAt(planetCamera());
        std::printf("sunlight at camera %.3f %.3f %.3f, skyAmbient %.4f %.4f %.4f\n", ts.r, ts.g, ts.b, W.skyAmbient.r, W.skyAmbient.g, W.skyAmbient.b);
    }
    if (std::getenv("WEATHER_DEBUG")) {
        // Weather map (R presence, G tower top) and statistics; density along a vertical column.
        std::vector<unsigned char> img(1024 * 1024 * 3);
        double mean = 0.0, meanTop = 0.0;
        for (int i = 0; i < 1024 * 1024; ++i) {
            const vec4 v = weatherMap.data[static_cast<size_t>(i)];
            img[i * 3 + 0] = static_cast<unsigned char>(saturate(v.r) * 255.0f);
            img[i * 3 + 1] = static_cast<unsigned char>(saturate(v.g) * 255.0f);
            img[i * 3 + 2] = static_cast<unsigned char>(saturate(v.b) * 255.0f);
            mean += v.r;
            meanTop += v.g;
        }
        stbi_write_png((out + ".map.png").c_str(), 1024, 1024, 3, img.data(), 1024 * 3);
        std::printf("weather map: mean presence %.3f, mean tower top %.3f\n", mean / (1024.0 * 1024.0), meanTop / (1024.0 * 1024.0));
        int hits = 0, samples = 0;
        double densitySum = 0.0, densityMax = 0.0;
        for (int i = 0; i < 20000; ++i) {
            const vec2 q = (vec2(hash12(ivec2(i, 1)), hash12(ivec2(i, 2))) - 0.5f) * 60000.0f;
            const float h = W.cloudLayer.x + hash12(ivec2(i, 3)) * (W.cloudLayer.y - W.cloudLayer.x);
            const vec3 p(q.x, kPlanetRadius + h, q.y);
            const CloudSample c = cloudDensity(p, 0);
            ++samples;
            if (c.density > 0.0f) ++hits;
            densitySum += c.density;
            densityMax = std::max<double>(densityMax, c.density);
        }
        std::printf("density: %.1f %% of layer samples non-zero, mean %.4f, max %.3f\n", 100.0 * hits / samples, densitySum / samples, densityMax);
        for (float h = W.cloudLayer.x; h < W.cloudLayer.y; h += (W.cloudLayer.y - W.cloudLayer.x) / 10.0f) {
            int n = 0;
            for (int i = 0; i < 4000; ++i) {
                const vec2 q = (vec2(hash12(ivec2(i, 7)), hash12(ivec2(i, 8))) - 0.5f) * 60000.0f;
                if (cloudDensity(vec3(q.x, kPlanetRadius + h, q.y), 0).density > 0.0f) ++n;
            }
            std::printf("  altitude %6.0f m: %5.1f %% cloud\n", h, 100.0 * n / 4000.0);
        }
        int histogram[10] = {};
        for (int i = 0; i < 100000; ++i) {
            const vec3 pp(hash12(ivec2(i, 11)), hash12(ivec2(i, 12)), hash12(ivec2(i, 13)));
            const vec4 n = shapeNoise.sample(pp);
            const float lowFbm = n.g * 0.625f + n.b * 0.25f + n.a * 0.125f;
            const float shape = saturate(n.r * 0.75f + lowFbm * 0.25f);
            histogram[std::min(9, static_cast<int>(shape * 10.0f))]++;
        }
        {
            double sum[5] = {}, sum2[5] = {};
            const int N = 20000;
            for (int i = 0; i < N; ++i) {
                const vec3 pp(hash12(ivec2(i, 21)), hash12(ivec2(i, 22)), hash12(ivec2(i, 23)));
                const float v[5] = {perlinFbm(pp, 4, 6), worleyFbm(pp, 4), worleyFbm(pp, 8), worleyFbm(pp, 16), worleyFbm(pp, 2)};
                for (int k = 0; k < 5; ++k) {
                    sum[k] += v[k];
                    sum2[k] += v[k] * v[k];
                }
            }
            const char* names[5] = {"perlinFbm(4,6)", "worleyFbm(4)", "worleyFbm(8)", "worleyFbm(16)", "worleyFbm(2)"};
            for (int k = 0; k < 5; ++k) {
                const double m = sum[k] / N;
                std::printf("%s mean %.4f std %.4f\n", names[k], m, std::sqrt(std::max(0.0, sum2[k] / N - m * m)));
            }
        }
        std::printf("shape value histogram:");
        for (int k = 0; k < 10; ++k) std::printf(" %.2f", histogram[k] / 100000.0);
        std::printf("\n");
        const vec4 n0 = shapeNoise.sample(vec3(0.3f, 0.6f, 0.1f));
        std::printf("shape noise sample %.2f %.2f %.2f %.2f\n", n0.r, n0.g, n0.b, n0.a);
    }

    const float yr = glm::radians(yaw), pr = glm::radians(pitch);
    const vec3 forward(std::cos(pr) * std::sin(yr), std::sin(pr), std::cos(pr) * std::cos(yr));
    const vec3 right = glm::normalize(glm::cross(forward, vec3(0.0f, 1.0f, 0.0f)));
    const vec3 up = glm::cross(right, forward);
    const float tanHalf = std::tan(glm::radians(fov) * 0.5f);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    if (cloudStatsOnly) {
        cloudStats();
        return 0;
    }
    if (reconstructFrames > 0)
        return runReconstruction(width, height, reconstructFrames, steps, forward, right, up, tanHalf, std::exp2(frame.exposureEv + ev), out);
    std::vector<vec3> hdr(static_cast<size_t>(width) * height, vec3(0.0f));
    parallelRows(height, [&](int y) {
        for (int x = 0; x < width; ++x) {
            vec3 sum(0.0f);
            for (int f = 0; f < frames; ++f) {
                const vec2 jitter2 = vec2(fractf(0.5f + f * 0.754877f), fractf(0.5f + f * 0.569840f));
                const vec2 ndc = (vec2(x, y) + jitter2) / vec2(width, height) * 2.0f - 1.0f;
                const vec3 d = glm::normalize(forward + right * (ndc.x * tanHalf * aspect) - up * (ndc.y * tanHalf));
                const float jitter = wNoise(vec2(x, y), static_cast<float>(f));
                SkyResult sky = renderSky(d, steps, 6, 10, jitter);
                // Below the horizon: the flat ground of the planet, lit by the sun through the clouds
                // and the measured sky light, behind the air (aerial perspective incl. rain).
                vec3 radiance = d.y < 0.0f && legacyGround ? vec3(0.01f, 0.009f, 0.008f) : sky.radiance;
                // Sun disc (composite).
                const float angle = std::acos(std::clamp(glm::dot(d, vec3(W.sunDirection)), -1.0f, 1.0f));
                if (angle < W.sunDirection.w) {
                    const float solidAngle = 2.0f * W_PI * (1.0f - std::cos(W.sunDirection.w));
                    radiance += vec3(W.groundIrradiance) / solidAngle * sky.cloudTransmittance;
                }
                sum += radiance;
            }
            hdr[static_cast<size_t>(y) * width + x] = sum / static_cast<float>(frames);
        }
    });
    const auto t2 = std::chrono::steady_clock::now();
    const float exposure = std::exp2(frame.exposureEv + ev);
    {
        // HDR luminance statistics of the image's sky and ground parts (before exposure): the
        // physical radiance the scenario produces, independent of the tone curve.
        std::vector<float> skyL, groundL;
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x) {
                const vec2 ndc = (vec2(x, y) + 0.5f) / vec2(width, height) * 2.0f - 1.0f;
                const vec3 d = glm::normalize(forward + right * (ndc.x * tanHalf * aspect) - up * (ndc.y * tanHalf));
                const vec3 c = hdr[static_cast<size_t>(y) * width + x];
                (d.y >= 0.0f ? skyL : groundL).push_back(0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b);
            }
        const auto stats = [](std::vector<float> v, const char* name) {
            if (v.empty()) return;
            std::sort(v.begin(), v.end());
            double mean = 0.0;
            for (float f : v) mean += f;
            mean /= static_cast<double>(v.size());
            const auto q = [&](double p) { return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1)))]; };
            std::printf("HDR %s luminance: mean %.4f p05 %.4f p50 %.4f p95 %.4f (p95/p05 %.2f)\n", name, mean, q(0.05), q(0.5), q(0.95),
                        q(0.95) / std::max(q(0.05), 1e-6f));
        };
        stats(skyL, "sky");
        stats(groundL, "ground");
    }
    std::vector<unsigned char> rgb(static_cast<size_t>(width) * height * 3);
    for (size_t i = 0; i < hdr.size(); ++i) {
        const vec3 c = aces(hdr[i] * exposure);
        for (int k = 0; k < 3; ++k) rgb[i * 3 + k] = static_cast<unsigned char>(linearToSrgb(c[k]) * 255.0f + 0.5f);
    }
    stbi_write_png(out.c_str(), width, height, 3, rgb.data(), width * 3);
    std::printf("%s: %s %dx%d, sun elevation %.1f deg azimuth %.0f, view yaw %.0f pitch %.0f, exposure %+.2f EV; textures %.1f s, render %.1f s\n",
                out.c_str(), presetId.c_str(), width, height, frame.sunElevation, sunAzimuth, yaw, pitch, frame.exposureEv + ev,
                std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
    return 0;
}
