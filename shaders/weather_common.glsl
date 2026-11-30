// Weather descriptor set and uniforms, shared by the weather compute passes (set 0) and the path
// tracing pipeline (set 4). Mirrors gfx::WeatherUniforms in src/renderer/weather_renderer.cpp.
//
// Units: the atmosphere and clouds work in metres in a planet-centred frame whose +Y axis passes
// through the scene's ground point under the camera; scene positions convert with
// cameraPosition.w (scene units per metre). Altitudes are above the scene's ground level.

#ifndef WEATHER_COMMON_GLSL
#define WEATHER_COMMON_GLSL

#ifndef WEATHER_SET
#define WEATHER_SET 0
#endif

const float W_PI = 3.14159265358979;
const float kPlanetRadius = 6360e3;
const float kAtmosphereTop = 6460e3;
const float kRayleighScaleHeight = 8000.0;
const float kMieScaleHeight = 1200.0;

const uint WEATHER_FLAG_ENABLED = 1u;
const uint WEATHER_FLAG_HYDROLOGY = 2u;     // the surface water grid is valid
const uint WEATHER_FLAG_SHADOW_MAP = 4u;    // the cloud shadow map is valid
const uint WEATHER_FLAG_RASTER_DEPTH = 8u;  // composite: scene depth from the rasterizer's depth buffer
const uint WEATHER_FLAG_PRECIPITATION = 16u;// draw rain / snow streaks in the composite
const uint WEATHER_FLAG_SURFACES = 32u;     // wet / snowy surface response in the path tracer
const uint WEATHER_FLAG_HISTORY = 64u;      // sky view history is valid
const uint WEATHER_FLAG_QUARTER = 128u;     // sky view: one pixel of each 2 x 2 block marched per frame (rotating)
const uint WEATHER_FLAG_CLOUD_STATS = 256u; // the cloud layer profile (cloud_layer.comp) holds measured statistics
const uint WEATHER_FLAG_SKY_LIGHT = 512u;   // the sky lighting buffer (sky_lighting.comp) holds the measured sky light

// Diagnostic views (weather.flags.w; WeatherDebugView in render_settings.h). Debug colours are
// written divided by the exposure (weather.fog.w = 2^-EV) so that they reach the tone mapper as
// intended.
const uint WEATHER_DEBUG_NONE = 0u;
const uint WEATHER_DEBUG_CLOUD_COVERAGE = 1u; // sky: weather map at the cloud layer (type hue, presence)
const uint WEATHER_DEBUG_MARCH_STEPS = 2u;    // sky: cloud march iterations / budget (heat)
const uint WEATHER_DEBUG_HISTORY = 3u;        // sky: marched this frame / filled from history / correction
const uint WEATHER_DEBUG_VOLUMETRIC = 4u;     // sky and air in front of geometry: haze in-scattering only
const uint WEATHER_DEBUG_RAIN_EXPOSURE = 5u;  // surfaces: rain reaches / sheltered ground / covered
const uint WEATHER_DEBUG_WETNESS = 6u;        // surfaces: wetness (heat), standing water (blue)
const uint WEATHER_DEBUG_RUNOFF = 7u;         // surfaces: flow direction / speed, wall rivulets
const uint WEATHER_DEBUG_DRIPS = 8u;          // surfaces: drip rate below edges (heat)
const uint WEATHER_DEBUG_SUN_TRANSMITTANCE = 9u; // geometry: cloud transmittance of the sun's beam; sky: at the cloud layer
const uint WEATHER_DEBUG_EXTINCTION = 10u;    // 1 - transmittance of the air (incl. rain / snow / mist) along the view ray
const uint WEATHER_DEBUG_CLOUD_DEPTH = 11u;   // sky: cloud optical depth along the view ray (log scale heat)
const uint WEATHER_DEBUG_STARS = 12u;         // sky: catalogue stars only (attenuated as rendered)
const uint WEATHER_DEBUG_MILKY_WAY = 13u;     // sky: Milky Way / diffuse starlight only (attenuated as rendered)
const uint WEATHER_DEBUG_MOON = 14u;          // sky: the lunar disc only
const uint WEATHER_DEBUG_SKYGLOW = 15u;       // sky and air: artificial skyglow in-scattering only
const uint WEATHER_DEBUG_DIRECT = 16u;        // geometry (rasterizer): direct light only (sun, Moon, lamps)
const uint WEATHER_DEBUG_INDIRECT = 17u;      // geometry (rasterizer): sky / ambient light only

vec3 weatherHeat(float t) {
    t = clamp(t, 0.0, 1.0);
    return clamp(vec3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), 0.0, 1.0);
}

layout(set = WEATHER_SET, binding = 0, std140) uniform WeatherData {
    mat4 viewProj;         // current, unjittered
    mat4 invViewProj;
    mat4 prevViewProj;
    vec4 cameraPosition;   // xyz scene units, w = scene units per metre
    vec4 sunDirection;     // xyz towards the sun, w = angular radius (rad)
    vec4 solarIrradiance;  // rgb top-of-atmosphere sun irradiance (renderer units), w = camera altitude (m)
    vec4 rayleighScattering; // rgb per metre, w = Mie scattering per metre (turbidity applied)
    vec4 mieAbsorption;      // x Mie absorption per metre, y Mie g, z multiple-scattering factor, w ground albedo
    vec4 ozoneAbsorption;    // rgb per metre, w = unused
    vec4 cloudLayer;       // x base (m), y top (m), z coverage, w density multiplier
    vec4 cloudShape;       // x type (0 stratus .. 1 cumulonimbus), y convection, z erosion, w anvil
    vec4 cloudMotion;      // xy offset (m), z evolution, w horizontal scale
    vec4 cloudQuality;     // x view steps, y light steps, z cube steps, w frame index
    vec4 cloudMisc;        // x cirrus, y extinction per metre at density 1, z max march distance (m), w powder
    vec4 wind;             // xy ground wind (m/s), z gust, w time (s)
    vec4 precipitation;    // x rain (mm/h), y snow (0..1), z wetness override (< 0 = simulated), w puddle amount
    vec4 fog;              // x ground extinction (1/m), y scale height (m), z ground level (scene units), w 2^-EV (debug colours)
    vec4 lightning;        // xyz flash position (m, camera ground frame), w flash intensity
    vec4 hydroGrid;        // xy origin (scene units), z cell size (scene units), w width (cells)
    vec4 hydroGrid2;       // x height (cells), yzw unused
    vec4 shadowMap;        // xy centre of the weather + cloud shadow maps (m, cloud space), z shadow map extent (m), w clear radius (m)
    vec4 resolution;       // xy full resolution, zw sky view resolution
    vec4 groundIrradiance; // rgb sun irradiance at the ground (before clouds), w overcast estimate
    vec4 skyAmbient;       // rgb average sky radiance (rain / splash lighting), w unused
    vec4 skyZenith;        // rgb clear-sky zenith radiance, w unused
    vec4 precipitation2;   // x rain extinction (1/m), y snow extinction (1/m), z asymmetry g of the precipitation, w unused
    vec4 skyAboveClouds;   // rgb clear-sky irradiance falling onto the top of the cloud layer, w unused
    vec4 sunAboveClouds;   // rgb sun irradiance (normal incidence) at the top of the cloud layer, w unused
    // --- Moon, night sky (2026-11-23; WeatherFrame / astronomy.h) ---
    vec4 moonDirection;    // xyz apparent topocentric direction (world), w angular radius (rad)
    vec4 moonIrradiance;   // rgb illuminance from the Moon outside the atmosphere (units), w 1 / disc integral of the LS shape (sr^-1)
    vec4 moonAxisX;        // xyz lunar body X (0 deg longitude, equator), w earthshine radiance (units)
    vec4 moonAxisY;        // xyz lunar body Y (90 deg E), w cone-march weight of the Moon (< 0 = off)
    vec4 moonAxisZ;        // xyz lunar north pole, w cone-march weight of the Sun (< 0 = off)
    vec4 sunFromMoon;      // xyz direction from the Moon to the Sun, w key light (0 sun, 1 moon)
    vec4 moonAboveClouds;  // rgb moonlight at the top of the cloud layer (normal incidence)
    vec4 moonSkyAboveClouds; // rgb moonlit clear-sky irradiance onto the cloud layer
    vec4 celestial0;       // rows of the world -> J2000 equatorial rotation; w: Milky Way scale
    vec4 celestial1;       //   w: fixed-point scale of the star accumulation
    vec4 celestial2;       //   w: airglow zenith radiance (units)
    vec4 nightSky;         // x artificial light source radiance L0 (units), y its scale height (m), z star count, w unused
    vec4 skyglowColour;    // rgb colour of the artificial light (luminance 1), w 1 = skyglow matters this frame
    uvec4 flags;           // x WEATHER_FLAG_*, y cube face being updated, z cube size, w WEATHER_DEBUG_* view
} weather;

layout(set = WEATHER_SET, binding = 1) uniform sampler2D transmittanceLut;
layout(set = WEATHER_SET, binding = 2) uniform sampler3D shapeNoise;
layout(set = WEATHER_SET, binding = 3) uniform sampler3D detailNoise;
layout(set = WEATHER_SET, binding = 4) uniform sampler2D weatherMap;
layout(set = WEATHER_SET, binding = 5) uniform sampler2D cloudShadowMap;
layout(set = WEATHER_SET, binding = 6) uniform samplerCube weatherSkyCube;
layout(set = WEATHER_SET, binding = 7) uniform usampler2D hydrologyGrid;
layout(set = WEATHER_SET, binding = 8) uniform sampler2D skyViewCurrent;

// Sky light measured from the rendered sky cube (sky_lighting.comp writes it; everything else
// reads it): what the clouds, the haze, rain and the scene are lit by. One frame behind the
// cube face being rendered, which is what makes the cloud / sky / haze lighting a closed loop.
#ifdef SKY_LIGHTING_WRITER
layout(set = WEATHER_SET, binding = 25, std430) buffer SkyLighting {
#else
layout(set = WEATHER_SET, binding = 25, std430) readonly buffer SkyLighting {
#endif
    vec4 sh[9];            // order-2 spherical harmonics projection of the sky cube radiance (rgb)
    vec4 irradianceUp;     // rgb irradiance on an up-facing surface from the sky hemisphere, w beam transmittance from mid-layer
    vec4 averageRadiance;  // rgb 4 pi average radiance (sky above + ground below the horizon)
    vec4 feedback;         // x beam transmittance at the camera, y regional beam transmittance below the deck,
                           // z area-mean vertical cloud optical depth, w largest measured cloud fraction
    vec4 sceneMeter;       // x log-average luminance of the final HDR frame (scene_meter.comp), y valid
} skyLight;

// Cloud layer profile (cloud_layer.comp): kCloudProfileBins altitude bins between the layer's base
// and top. Row 0: x cloud fraction, y mean cloud chord (m), z mean in-cloud extinction (1/m),
// w area-mean extinction (1/m). Row 1: x statistical transmittance of the sun's beam from that
// altitude out of the layer, y mean vertical optical depth above it, z ... below it.
layout(set = WEATHER_SET, binding = 26) uniform sampler2D cloudLayerProfile;
// Night sky (assets/sky/generated, tools/sky_assets): the Milky Way and diffuse starlight in J2000
// equatorial plate carree (u = RA / 2 pi, v = 0.5 - Dec / pi), catalogue stars removed, radiance in units;
// the Moon's albedo pattern (near-side mean 1) and surface normals (east, north, up), lunar longitude
// -180..180 centred at u = 0.5.
layout(set = WEATHER_SET, binding = 28) uniform sampler2D milkyWayMap;
layout(set = WEATHER_SET, binding = 29) uniform sampler2D moonAlbedoMap;
layout(set = WEATHER_SET, binding = 30) uniform sampler2D moonNormalMap;
const int kCloudProfileBins = 32;

bool weatherEnabled() { return (weather.flags.x & WEATHER_FLAG_ENABLED) != 0u; }

float wSaturate(float x) { return clamp(x, 0.0, 1.0); }
float wRemap(float v, float lo, float hi, float newLo, float newHi) {
    return newLo + (v - lo) / max(hi - lo, 1e-5) * (newHi - newLo);
}

// --- atmosphere geometry --------------------------------------------------------------------

// Nearest positive intersection distance of a ray (origin o relative to the planet centre) with
// a sphere of radius R; x = near, y = far (negative = behind / none).
vec2 raySphere(vec3 o, vec3 d, float R) {
    float b = dot(o, d);
    float c = dot(o, o) - R * R;
    float disc = b * b - c;
    if (disc < 0.0) return vec2(-1.0);
    float s = sqrt(disc);
    return vec2(-b - s, -b + s);
}

// Camera position in the planet frame (metres): straight above the centre.
vec3 planetCamera() { return vec3(0.0, kPlanetRadius + max(weather.solarIrradiance.w, 1.0), 0.0); }

// --- transmittance lookup table (Bruneton parameterisation) ----------------------------------
// u: view zenith cosine mapped so the horizon gets resolution, v: altitude.

vec2 transmittanceUv(float r, float mu) {
    float H = sqrt(kAtmosphereTop * kAtmosphereTop - kPlanetRadius * kPlanetRadius);
    float rho = sqrt(max(r * r - kPlanetRadius * kPlanetRadius, 0.0));
    float discriminant = r * r * (mu * mu - 1.0) + kAtmosphereTop * kAtmosphereTop;
    float d = max(-r * mu + sqrt(max(discriminant, 0.0)), 0.0);
    float dMin = kAtmosphereTop - r;
    float dMax = rho + H;
    float xMu = (d - dMin) / max(dMax - dMin, 1e-3);
    float xR = rho / H;
    return vec2(xMu, xR);
}

// Transmittance from radius r towards the zenith cosine mu, to space (0 if the planet blocks).
vec3 transmittanceToSpace(float r, float mu) {
    // Below the horizon of this altitude: the planet occludes (smooth over ~0.3 deg).
    float muHorizon = -sqrt(max(1.0 - (kPlanetRadius / r) * (kPlanetRadius / r), 0.0));
    float visible = smoothstep(muHorizon - 0.004, muHorizon + 0.004, mu);
    if (visible <= 0.0) return vec3(0.0);
    vec2 uv = transmittanceUv(r, max(mu, muHorizon + 0.001));
    return textureLod(transmittanceLut, uv, 0.0).rgb * visible;
}

// --- phase functions ----------------------------------------------------------------------

float phaseRayleigh(float nu) { return 3.0 / (16.0 * W_PI) * (1.0 + nu * nu); }
float phaseHg(float nu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * W_PI * pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5));
}
// Cornette-Shanks (Mie aerosols): HG with the Rayleigh-like back lobe.
float phaseMie(float nu, float g) {
    float g2 = g * g;
    float k = 3.0 / (8.0 * W_PI) * (1.0 - g2) / (2.0 + g2);
    return k * (1.0 + nu * nu) / pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5);
}

// --- air medium ----------------------------------------------------------------------------

struct AirSample {
    vec3 extinction;
    vec3 rayleigh;   // scattering
    float mie;       // scattering
    float fog;       // scattering of ground fog (grey)
    float precip;    // scattering of falling rain / snow (grey, forward-peaked)
};

// The one model of the air's extinction: molecules, aerosols, ozone, mist and falling
// precipitation. The sky march, the aerial perspective of geometry, the transmittance LUT (the
// sun's path) and the cloud shadows' haze all read it, so nothing is attenuated twice.
// Precipitation falls from the cloud base to the ground (rate constant with height; evaporation
// below the base is ignored), its extinction from the drop / flake size distributions on the CPU
// (weather::rainExtinction / snowExtinction).
AirSample airAt(float altitude) {
    AirSample a;
    float h = max(altitude, 0.0);
    float rd = exp(-h / kRayleighScaleHeight);
    float md = exp(-h / kMieScaleHeight);
    float ozone = max(0.0, 1.0 - abs(h - 25000.0) / 15000.0);
    a.rayleigh = weather.rayleighScattering.rgb * rd;
    a.mie = weather.rayleighScattering.w * md;
    a.fog = weather.fog.x * exp(-h / max(weather.fog.y, 1.0));
    float precipTop = weather.cloudLayer.x;
    a.precip = (weather.precipitation2.x + weather.precipitation2.y) * (1.0 - smoothstep(precipTop - 150.0, precipTop, h));
    a.extinction = a.rayleigh + vec3(a.mie + weather.mieAbsorption.x * md + a.fog + a.precip) + weather.ozoneAbsorption.rgb * ozone;
    return a;
}

// Sunlight reaching a point in the planet frame (air only; clouds are applied by the caller).
vec3 sunlightAt(vec3 p) {
    float r = length(p);
    float mu = dot(p / r, weather.sunDirection.xyz);
    return weather.solarIrradiance.rgb * transmittanceToSpace(r, mu);
}

// --- cloud layer statistics (cloud_layer.comp) -------------------------------------------------

bool cloudStatsValid() { return (weather.flags.x & WEATHER_FLAG_CLOUD_STATS) != 0u; }

float cloudProfileU(float h) {
    float x = (h - weather.cloudLayer.x) / max(weather.cloudLayer.y - weather.cloudLayer.x, 1.0);
    float n = float(kCloudProfileBins);
    return clamp(x, 0.5 / n, 1.0 - 0.5 / n);
}
// Profile rows (cloud_layer.comp): 0 statistics, 1 far field of the Sun, 2 far field of the Moon.
// (cover, chord m, in-cloud extinction 1/m, mean extinction 1/m) at altitude h (metres).
vec4 cloudLayerStats(float h) {
    if (!cloudStatsValid()) return vec4(0.0, 1500.0, 0.0, 0.0);
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(h), 1.0 / 6.0), 0.0);
}
// (beam transmittance from h out of the layer towards the sun, mean optical depth above h, below h).
vec3 cloudFarField(float h) {
    if (!cloudStatsValid()) return vec3(1.0, 0.0, 0.0);
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(h), 0.5), 0.0).xyz;
}
// Statistical beam transmittance from altitude h through the rest of the layer towards light i
// (0 Sun, 1 Moon).
float cloudFarLightTransmittance(float h, int i) {
    if (h >= weather.cloudLayer.y || !cloudStatsValid()) return 1.0;
    float v = i == 0 ? 0.5 : 5.0 / 6.0;
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(max(h, weather.cloudLayer.x)), v), 0.0).x;
}
float cloudFarSunTransmittance(float h) { return cloudFarLightTransmittance(h, 0); }

// Beam transmittance through the cloud layer for points below it, averaged over the region: the
// statistical value of the measured field (cloud_shadow / cloudShadowDepthAt use it beyond the
// cloud shadow map). Without statistics yet: the CPU estimate (1 - overcast).
float regionalLightVisibility(int i) {
    if (cloudStatsValid()) return cloudFarLightTransmittance(weather.cloudLayer.x, i);
    return clamp(1.0 - weather.groundIrradiance.w, 0.0, 1.0);
}
float regionalSunVisibility() { return regionalLightVisibility(0); }

// --- celestial lights ------------------------------------------------------------------------------
// Two direct lights: the Sun (0) and the Moon (1), each through the same transmittance LUT. The key
// light (weather.sunFromMoon.w) is the one the cloud shadow map and the scene's shadows follow.
int keyLight() { return int(weather.sunFromMoon.w + 0.5); }
vec3 celestialDirection(int i) { return i == 0 ? weather.sunDirection.xyz : weather.moonDirection.xyz; }
vec3 celestialLightAt(vec3 p, int i) {
    float r = length(p);
    vec3 dir = celestialDirection(i);
    vec3 e0 = i == 0 ? weather.solarIrradiance.rgb : weather.moonIrradiance.rgb;
    return e0 * transmittanceToSpace(r, dot(p / r, dir));
}
// Cone-march weight of light i in the clouds (< 0: its light there is negligible, skipped).
float celestialMarchWeight(int i) { return i == 0 ? weather.moonAxisZ.w : weather.moonAxisY.w; }
// The Moon's light matters this frame: false while it is below 1e-4 of the sunlight at cloud altitude
// (WeatherSystem: moonMarchWeight < 0, i.e. every daytime frame). Its per-sample terms in the air, the far
// field and the cirrus are then skipped - a uniform branch, invisible (< 0.01 %), and it keeps the
// daytime sky march at its pre-night-sky cost (RENDERING_REGRESSION_RECOVERY.md, R3).
bool moonLightActive() { return weather.moonAxisY.w >= 0.0; }

// --- sky light (sky_lighting.comp) -------------------------------------------------------------

bool skyLightValid() { return (weather.flags.x & WEATHER_FLAG_SKY_LIGHT) != 0u; }

// A lightning flash lights the whole cloud deck for a moment (an isotropic boost of the sky light).
vec3 lightningSkyRadiance() { return vec3(0.75, 0.82, 1.0) * (weather.lightning.w * 3.0 / W_PI); }

// 4 pi average radiance around the camera: the in-scattering source of the higher scattering
// orders in the haze (isotropic approximation) - the rendered sky with its clouds, so a closed
// deck dims the haze below it.
vec3 skyAverageRadiance() {
    vec3 L = skyLightValid() ? skyLight.averageRadiance.rgb : weather.skyAmbient.rgb * 0.6;
    return L + lightningSkyRadiance();
}
// Irradiance on an up-facing surface from the sky hemisphere.
vec3 skyIrradianceDown() {
    vec3 E = skyLightValid() ? skyLight.irradianceUp.rgb : weather.skyAmbient.rgb * W_PI;
    return E + lightningSkyRadiance() * W_PI;
}
// Total irradiance on the open ground: the sun's and the Moon's beams through the clouds (regional) +
// sky light.
vec3 groundIrradianceTotal() {
    vec3 moon = moonLightActive() ? celestialLightAt(planetCamera(), 1) * (max(weather.moonDirection.y, 0.0) * regionalLightVisibility(1)) : vec3(0.0);
    return weather.groundIrradiance.rgb * (max(weather.sunDirection.y, 0.0) * regionalSunVisibility()) + moon + skyIrradianceDown();
}

// --- night sky sources -----------------------------------------------------------------------------

// Artificial light from the ground (light pollution): an upward, roughly isotropic light field of
// radiance L0 exp(-h / H) (WeatherSystem: L0 from the Bortle class's zenith brightness in reference air).
// It is scattered by the real air - molecules, aerosols, mist, rain - so skyglow brightens in haze and
// rain and towards the horizon by itself, and it lights cloud bases from below (cloudAmbient).
vec3 artificialLightField(float h) {
    // Skipped (uniform branch) while it is below 1e-4 of the sunlight at cloud altitude - every daytime frame at
    // any Bortle class (WeatherRenderer: skyglowColour.w; RENDERING_REGRESSION_RECOVERY.md, R3).
    if (weather.skyglowColour.w < 0.5) return vec3(0.0);
    return weather.skyglowColour.rgb * (weather.nightSky.x * exp(-max(h, 0.0) / max(weather.nightSky.y, 1.0)));
}

// J2000 equatorial direction of a world direction.
vec3 worldToJ2000(vec3 d) { return vec3(dot(weather.celestial0.xyz, d), dot(weather.celestial1.xyz, d), dot(weather.celestial2.xyz, d)); }

// Diffuse starlight and the Milky Way (catalogue stars removed: they are drawn as points) outside the
// atmosphere, radiance in units.
vec3 milkyWayRadiance(vec3 d, float lod) {
    vec3 e = worldToJ2000(d);
    float ra = atan(e.y, e.x);
    float u = ra * (0.5 / W_PI);
    u = u - floor(u);
    float v = 0.5 - asin(clamp(e.z, -1.0, 1.0)) / W_PI;
    return textureLod(milkyWayMap, vec2(u, v), lod).rgb * weather.celestial0.w;
}

// Natural airglow: emission of a thin layer at ~90 km; seen through more of the layer towards the
// horizon (van Rhijn factor). Slightly green (OI 557.7 nm dominates the visual band).
vec3 airglowRadiance(vec3 d) {
    float s = (kPlanetRadius / (kPlanetRadius + 90000.0));
    float mu = clamp(d.y, -1.0, 1.0);
    float vanRhijn = 1.0 / sqrt(max(1.0 - s * s * (1.0 - mu * mu), 0.02));
    return vec3(0.85, 1.0, 0.8) * (weather.celestial2.w * vanRhijn);
}
// Irradiance from the sky on a surface with normal n (order-2 SH, Ramamoorthi & Hanrahan 2001).
vec3 skyIrradianceSh(vec3 n) {
    if (!skyLightValid()) return weather.skyAmbient.rgb * W_PI * (0.6 + 0.4 * n.y);
    const float A0 = W_PI, A1 = 2.0 * W_PI / 3.0, A2 = W_PI / 4.0;
    vec3 E = A0 * 0.282095 * skyLight.sh[0].rgb
           + A1 * 0.488603 * (n.y * skyLight.sh[1].rgb + n.z * skyLight.sh[2].rgb + n.x * skyLight.sh[3].rgb)
           + A2 * (1.092548 * (n.x * n.y * skyLight.sh[4].rgb + n.y * n.z * skyLight.sh[5].rgb + n.x * n.z * skyLight.sh[7].rgb)
                 + 0.315392 * (3.0 * n.z * n.z - 1.0) * skyLight.sh[6].rgb
                 + 0.546274 * (n.x * n.x - n.y * n.y) * skyLight.sh[8].rgb);
    return max(E, vec3(0.0)) + lightningSkyRadiance() * W_PI * max(n.y * 0.5 + 0.5, 0.0);
}

// In-scattered radiance per unit length at a point for the view direction with cosine nu to the
// sun: single scattering of the (cloud-shadowed) sun, plus the higher orders as single scattering
// of the sky's own radiance field (isotropic approximation, 'ambient' = 4 pi average radiance from
// skyAverageRadiance()). Because that radiance is measured from the rendered sky - clouds and
// their shadows included - the multiple-scattered light follows the weather by itself: under a
// closed deck the haze is lit by the dim, grey deck, under a clear sky by the blue sky, and there is
// no separate "multiple scattering factor" or visibility floor to tune. (The previous version
// added sun x 0.4 / 4 pi x max(0.1, visibility): 10 % of the low sun's orange light leaked into the
// haze under any storm.)
vec3 airSingle(AirSample a, float nu) {
    float g = weather.mieAbsorption.y;
    return a.rayleigh * phaseRayleigh(nu) + vec3(a.mie * phaseMie(nu, g) + a.fog * phaseHg(nu, 0.6) + a.precip * phaseHg(nu, weather.precipitation2.z));
}
vec3 airInscatter(AirSample a, vec3 sun, float sunVisibility, float nu, vec3 ambient) {
    vec3 multiple = (a.rayleigh + vec3(a.mie + a.fog + a.precip)) * ambient;
    return airSingle(a, nu) * sun * sunVisibility + multiple;
}
// All sources at a point p (planet frame) for view direction d: single scattering of the Sun and the
// Moon (each with its cloud visibility), the higher orders from the sky's average radiance, and the
// artificial light field (skyglow). The diagnostic view WEATHER_DEBUG_SKYGLOW keeps the last only.
vec3 airInscatterAll(AirSample a, vec3 p, vec3 d, float sunVisibility, float moonVisibility, vec3 ambient) {
    vec3 scattering = a.rayleigh + vec3(a.mie + a.fog + a.precip);
    vec3 skyglow = scattering * artificialLightField(length(p) - kPlanetRadius);
    if (weather.flags.w == WEATHER_DEBUG_SKYGLOW) return skyglow;
    // A light's beam is looked up only where it is visible (in cloud both visibilities are 0): one transmittance
    // lookup per sample, as before the night sky (the cloud scattering does its own).
    vec3 result = scattering * ambient + skyglow;
    if (sunVisibility > 0.0) result += airSingle(a, dot(d, weather.sunDirection.xyz)) * celestialLightAt(p, 0) * sunVisibility;
    if (moonVisibility > 0.0 && moonLightActive()) result += airSingle(a, dot(d, weather.moonDirection.xyz)) * celestialLightAt(p, 1) * moonVisibility;
    return result;
}

// Interleaved gradient noise (Jimenez 2014) with a per-frame golden-ratio offset.
float wNoise(vec2 pixel, float frame) {
    float n = fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
    return fract(n + frame * 0.61803399);
}

#endif // WEATHER_COMMON_GLSL
