// Weather descriptor set and uniforms, shared by the weather compute passes (set 0), the path
// tracing pipeline (set 4) and the rasterizer's weather shading (set 3). Mirrors gfx::WeatherUniforms
// in src/renderer/weather_renderer.cpp.
//
// Atmosphere overhaul (2026-12-02, ATMOSPHERE_OVERHAUL_REPORT.md): the air follows Hillaire, "A Scalable
// and Production Ready Sky and Atmosphere Rendering Technique" (EGSR 2020), with spectrally integrated
// lookup tables:
//   transmittanceLut   (256 x 64)  sunlight transmittance to space, integrated over 48 wavelengths
//                                  (360-830 nm) with the solar spectrum and the CIE 1931 observer into
//                                  linear sRGB (atmo_transmittance.comp)
//   rayleighLut        (256 x 64)  the same, weighted by the Rayleigh cross-section (lambda^-4), divided
//                                  by the effective Rayleigh coefficient: single scattering of molecules
//                                  is exact per band, not 3 wavelengths treated as RGB
//   multiScatterLut    (32 x 32)   Psi_ms (Hillaire 2020 sec. 5.5): all higher scattering orders as an
//                                  isotropic source per unit scattering coefficient, per (altitude, sun
//                                  zenith cosine)
//   skyIrradianceLut   (96 x 32)   clear-sky light per (altitude, sun zenith cosine), no direct sun: irradiance
//                                  on an up-facing surface, and the mean radiance of the upper / lower
//                                  hemisphere (the light a cloud volume receives from above / from the air below)
//   skyViewLut         (256 x 128) the clear air BEHIND the cloud layers along every view direction of the
//                                  camera (from the top cloud layer's exit to space), incl. cloud shadows
//                                  of the low sun on it (atmo_skyview.comp)
// Clouds: up to kMaxCloudLayers independent layers (clouds.glsl), each with its own weather map slice,
// wind drift, shear, form and statistics.
//
// Units: metres in a planet-centred frame whose +Y axis passes through the scene's ground point under
// the camera; scene positions convert with cameraPosition.w (scene units per metre).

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
const int kMaxCloudLayers = 4;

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
const uint WEATHER_FLAG_SKY_VIEW_LUT = 1024u; // the sky-view LUT is valid (else the tail is integrated explicitly)
const uint WEATHER_FLAG_REFERENCE = 2048u;  // reference quality: no LUT shortcuts in the camera view

// Diagnostic views (weather.flags.w; WeatherDebugView in render_settings.h). Debug colours are
// written divided by the exposure (weather.fog.w = 2^-EV) so that they reach the tone mapper as
// intended.
const uint WEATHER_DEBUG_NONE = 0u;
const uint WEATHER_DEBUG_CLOUD_COVERAGE = 1u; // sky: weather map of the lowest layer (type hue, presence)
const uint WEATHER_DEBUG_MARCH_STEPS = 2u;    // sky: cloud march iterations / budget (heat)
const uint WEATHER_DEBUG_HISTORY = 3u;        // sky: marched this frame / filled from history / correction
const uint WEATHER_DEBUG_VOLUMETRIC = 4u;     // sky and air in front of geometry: haze in-scattering only
const uint WEATHER_DEBUG_RAIN_EXPOSURE = 5u;  // surfaces: rain reaches / sheltered ground / covered
const uint WEATHER_DEBUG_WETNESS = 6u;        // surfaces: wetness (heat), standing water (blue)
const uint WEATHER_DEBUG_RUNOFF = 7u;         // surfaces: flow direction / speed, wall rivulets
const uint WEATHER_DEBUG_DRIPS = 8u;          // surfaces: drip rate below edges (heat)
const uint WEATHER_DEBUG_SUN_TRANSMITTANCE = 9u; // geometry: cloud transmittance of the sun's beam; sky: at the lowest layer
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

// One cloud layer (weather::CloudLayerDesc on the CPU, clouds.glsl reads it).
struct CloudLayerData {
    vec4 altitude; // x base (m), y top (m), z coverage 0..1, w extinction per metre at density 1 (density multiplier applied)
    vec4 shape;    // x type (0 stratus .. 0.3 stratocumulus / altocumulus .. 0.55 cumulus .. 1 cumulonimbus), y convection, z erosion, w anvil
    vec4 motion;   // xy wind drift of this layer's cloud space (m), z evolution, w horizontal scale (1 = ~3 km cells)
    vec4 form;     // xy band axis (unit, world XZ: the direction clouds are elongated along), z stretch (>= 1), w base undulation (m)
    vec4 mapInfo;  // xy weather map centre (this layer's cloud space, snapped to texels), z kind (0 water, 1 ice), w shear (m of drift per m of height)
    vec4 shearDir; // xy direction of the shear drift (unit), z droplet effective diameter (um; phase function), w detail scale (m)
};

layout(set = WEATHER_SET, binding = 0, std140) uniform WeatherData {
    mat4 viewProj;         // current, unjittered
    mat4 invViewProj;
    mat4 prevViewProj;
    vec4 cameraPosition;   // xyz scene units, w = scene units per metre
    vec4 sunDirection;     // xyz towards the sun, w = angular radius (rad)
    vec4 solarIrradiance;  // rgb top-of-atmosphere sun irradiance (renderer units), w = camera altitude (m)
    vec4 rayleighScattering; // rgb effective Rayleigh scattering at sea level (1/m, band averages), w unused
    vec4 mieScattering;    // rgb effective aerosol scattering at sea level (turbidity, Angstrom applied), w Angstrom exponent
    vec4 mieAbsorption;    // rgb effective aerosol absorption at sea level, w aerosol asymmetry g
    vec4 ozoneAbsorption;  // rgb effective ozone absorption at the peak density, w ground albedo
    vec4 atmosphereParams; // x turbidity, y ozone column (DU), z deck edge distance towards the key light (m, 0 = none), w unused
    vec4 cloudLayer;       // x lowest base, y highest top over the active layers (m), z largest coverage, w active layer count
    vec4 cloudQuality;     // x view steps, y light steps, z cube steps, w frame index
    vec4 cloudMisc;        // x unused, y reference extinction per metre (density 1), z max march distance (m), w volumetric lighting scatters the key light closer than this (m, 0 = off)
    vec4 wind;             // xy ground wind (m/s), z gust, w time (s)
    vec4 precipitation;    // x rain (mm/h), y snow (0..1), z wetness override (< 0 = simulated), w puddle amount
    vec4 fog;              // x ground extinction (1/m), y scale height (m), z ground level (scene units), w 2^-EV (debug colours)
    vec4 lightning;        // xyz flash position (m, camera ground frame), w flash intensity
    vec4 hydroGrid;        // xy origin (scene units), z cell size (scene units), w width (cells)
    vec4 hydroGrid2;       // x height (cells), y streak visibility, z exposure time, w unused
    vec4 shadowMap;        // xy centre of the cloud shadow map (m, world ground frame: p.xz + camera), z extent (m), w clear radius (m)
    vec4 resolution;       // xy full resolution, zw sky view resolution
    vec4 groundIrradiance; // rgb sun irradiance at the ground (before clouds), w overcast estimate
    vec4 skyAmbient;       // rgb average sky radiance (CPU estimate, until the sky light is measured), w unused
    vec4 skyZenith;        // rgb clear-sky zenith radiance (CPU), w unused
    vec4 precipitation2;   // x rain extinction (1/m), y snow extinction (1/m), z asymmetry g of the precipitation, w unused
    vec4 skyAboveClouds;   // rgb clear-sky irradiance onto the top layer (CPU estimate, UI only), w unused
    vec4 sunAboveClouds;   // rgb sun irradiance at the top layer (CPU estimate, UI only), w unused
    // --- Moon, night sky (2026-11-23; WeatherFrame / astronomy.h) ---
    vec4 moonDirection;    // xyz apparent topocentric direction (world), w angular radius (rad)
    vec4 moonIrradiance;   // rgb illuminance from the Moon outside the atmosphere (units), w 1 / disc integral of the LS shape (sr^-1)
    vec4 moonAxisX;        // xyz lunar body X (0 deg longitude, equator), w earthshine radiance (units)
    vec4 moonAxisY;        // xyz lunar body Y (90 deg E), w cone-march weight of the Moon (< 0 = off)
    vec4 moonAxisZ;        // xyz lunar north pole, w cone-march weight of the Sun (< 0 = off)
    vec4 sunFromMoon;      // xyz direction from the Moon to the Sun, w key light (0 sun, 1 moon)
    vec4 moonAboveClouds;  // rgb moonlight at the top of the cloud layer (normal incidence; CPU, UI only)
    vec4 moonSkyAboveClouds; // rgb moonlit clear-sky irradiance onto the cloud layer (CPU, UI only)
    vec4 celestial0;       // rows of the world -> J2000 equatorial rotation; w: Milky Way scale
    vec4 celestial1;       //   w: fixed-point scale of the star accumulation
    vec4 celestial2;       //   w: airglow zenith radiance (units)
    vec4 nightSky;         // x artificial light source radiance L0 (units), y its scale height (m), z star count, w pre-exposure
    vec4 skyglowColour;    // rgb colour of the artificial light (luminance 1), w 1 = skyglow matters this frame
    vec4 noiseInfo;        // xy blue-noise texel offset of this frame (R2 sequence), z value offset (golden ratio), w quality level
    CloudLayerData cloudLayers[kMaxCloudLayers]; // sorted by altitude, non-overlapping; cloudLayer.w are active
    uvec4 flags;           // x WEATHER_FLAG_*, y cube face being updated, z cube size, w WEATHER_DEBUG_* view
} weather;

layout(set = WEATHER_SET, binding = 1) uniform sampler2D transmittanceLut;
layout(set = WEATHER_SET, binding = 2) uniform sampler3D shapeNoise;
layout(set = WEATHER_SET, binding = 3) uniform sampler3D detailNoise;
layout(set = WEATHER_SET, binding = 4) uniform sampler2DArray weatherMap; // one slice per cloud layer
layout(set = WEATHER_SET, binding = 5) uniform sampler2D cloudShadowMap;
layout(set = WEATHER_SET, binding = 6) uniform samplerCube weatherSkyCube;
layout(set = WEATHER_SET, binding = 7) uniform usampler2D hydrologyGrid;
layout(set = WEATHER_SET, binding = 8) uniform sampler2D skyViewCurrent;
layout(set = WEATHER_SET, binding = 9) uniform sampler2D rayleighLut;
layout(set = WEATHER_SET, binding = 33) uniform sampler2D multiScatterLut;
layout(set = WEATHER_SET, binding = 35) uniform sampler2D skyIrradianceLut;
layout(set = WEATHER_SET, binding = 37) uniform sampler2D skyViewLut;
layout(set = WEATHER_SET, binding = 39) uniform sampler3D warpNoise;
layout(set = WEATHER_SET, binding = 41) uniform sampler2D blueNoise;

// Sky light measured from the rendered sky cube (sky_lighting.comp writes it): the scene's diffuse sky
// light (SH) and feedback for the CPU.
#ifdef SKY_LIGHTING_WRITER
layout(set = WEATHER_SET, binding = 25, std430) buffer SkyLighting {
#else
layout(set = WEATHER_SET, binding = 25, std430) readonly buffer SkyLighting {
#endif
    vec4 sh[9];            // order-2 spherical harmonics projection of the sky cube radiance (rgb)
    vec4 irradianceUp;     // rgb irradiance on an up-facing surface from the sky hemisphere, w beam transmittance from the lowest layer's middle
    vec4 averageRadiance;  // rgb 4 pi average radiance (sky above + ground below the horizon)
    vec4 feedback;         // x beam transmittance at the camera, y regional beam transmittance at the ground,
                           // z area-mean vertical cloud optical depth (all layers), w combined cloud cover
    vec4 sceneMeter;       // x log-average luminance of the final HDR frame (scene_meter.comp), y valid
} skyLight;

// Cloud layer profiles (cloud_layer.comp): kCloudProfileRows rows per layer, kCloudProfileBins altitude
// bins between that layer's base and top.
//   row 0  per bin: x cloud fraction, y mean cloud chord (m), z mean in-cloud extinction (1/m), w area-mean extinction (1/m)
//   row 1  per bin: Sun far field: x beam transmittance from the bin out of THIS layer, y mean vertical optical depth above, z ... below
//   row 2  per bin: the same for the Moon
//   row 3  bin 0: summary (x largest cloud fraction, y mean chord, z mean in-cloud extinction, w vertical optical depth);
//          bin 1: x Sun beam transmittance crossing the whole layer, y Moon, (from below or above, whichever the light needs)
//   row 4  illumination (bin 0: diffuse irradiance falling onto the layer top, w combined cover above;
//          bin 1: diffuse irradiance leaving the base downwards, w combined cover incl. this layer;
//          bin 2: upward irradiance arriving at the base; bin 3: Sun beam irradiance at the top (normal
//          incidence, layers above applied); bin 4: Moon beam irradiance at the top)
layout(set = WEATHER_SET, binding = 26) uniform sampler2D cloudLayerProfile;
// Night sky (assets/sky/generated, tools/sky_assets).
layout(set = WEATHER_SET, binding = 28) uniform sampler2D milkyWayMap;
layout(set = WEATHER_SET, binding = 29) uniform sampler2D moonAlbedoMap;
layout(set = WEATHER_SET, binding = 30) uniform sampler2D moonNormalMap;
const int kCloudProfileBins = 32;
const int kCloudProfileRows = 5;

bool weatherEnabled() { return (weather.flags.x & WEATHER_FLAG_ENABLED) != 0u; }

float wSaturate(float x) { return clamp(x, 0.0, 1.0); }
float wRemap(float v, float lo, float hi, float newLo, float newHi) {
    return newLo + (v - lo) / max(hi - lo, 1e-5) * (newHi - newLo);
}

// --- atmosphere geometry --------------------------------------------------------------------

// Intersection distances of a ray (origin o relative to the planet centre) with a sphere of
// radius R; x = near, y = far (negative = behind / none).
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

// --- transmittance lookup tables (Bruneton parameterisation) -----------------------------------
// u: distance to the top of the atmosphere along (r, mu), mapped so the horizon gets resolution;
// v: altitude.
vec2 transmittanceUv(float r, float mu) {
    float H = sqrt(kAtmosphereTop * kAtmosphereTop - kPlanetRadius * kPlanetRadius);
    float rho = sqrt(max(r * r - kPlanetRadius * kPlanetRadius, 0.0));
    float discriminant = r * r * (mu * mu - 1.0) + kAtmosphereTop * kAtmosphereTop;
    float d = max(-r * mu + sqrt(max(discriminant, 0.0)), 0.0);
    float dMin = kAtmosphereTop - r;
    float dMax = rho + H;
    float xMu = (d - dMin) / max(dMax - dMin, 1e-3);
    float xR = rho / H;
    // Texel centres (256 x 64): no clamping artefacts at the table's edges.
    return vec2(0.5 / 256.0 + xMu * (255.0 / 256.0), 0.5 / 64.0 + xR * (63.0 / 64.0));
}

// Planetary shadow: the share of the sun's disc above the planet's limb seen from radius r at zenith
// cosine mu (smooth over the disc's angular diameter, so the Earth's shadow has a penumbra).
float planetVisibility(float r, float mu) {
    float muHorizon = -sqrt(max(1.0 - (kPlanetRadius / r) * (kPlanetRadius / r), 0.0));
    float halfWidth = max(weather.sunDirection.w, 0.0025) * sqrt(max(1.0 - muHorizon * muHorizon, 1e-4));
    return smoothstep(muHorizon - halfWidth, muHorizon + halfWidth, mu);
}

// Band-integrated sunlight transmittance from radius r towards zenith cosine mu, to space (0 where
// the planet blocks the sun: planetary shadow).
vec3 transmittanceToSpace(float r, float mu) {
    float visible = planetVisibility(r, mu);
    if (visible <= 0.0) return vec3(0.0);
    float muHorizon = -sqrt(max(1.0 - (kPlanetRadius / r) * (kPlanetRadius / r), 0.0));
    return textureLod(transmittanceLut, transmittanceUv(r, max(mu, muHorizon + 1e-4)), 0.0).rgb * visible;
}
// Rayleigh-weighted transmittance (multiply by the effective Rayleigh coefficient: exact per band).
vec3 rayleighTransmittanceToSpace(float r, float mu) {
    float visible = planetVisibility(r, mu);
    if (visible <= 0.0) return vec3(0.0);
    float muHorizon = -sqrt(max(1.0 - (kPlanetRadius / r) * (kPlanetRadius / r), 0.0));
    return textureLod(rayleighLut, transmittanceUv(r, max(mu, muHorizon + 1e-4)), 0.0).rgb * visible;
}

// --- multiple scattering and sky irradiance LUTs (32 x 32: u = sun zenith cosine, v = altitude) ---
vec2 altitudeSunUv(float r, float muS) {
    float x = clamp(muS * 0.5 + 0.5, 0.0, 1.0);
    float y = clamp((r - kPlanetRadius) / (kAtmosphereTop - kPlanetRadius), 0.0, 1.0);
    return vec2(0.5 / 32.0 + x * (31.0 / 32.0), 0.5 / 32.0 + y * (31.0 / 32.0));
}
// Psi_ms: isotropic multiple-scattering source per unit scattering coefficient and unit irradiance.
vec3 multipleScattering(float r, float muS) { return textureLod(multiScatterLut, altitudeSunUv(r, muS), 0.0).rgb; }
// Sky light LUT (96 x 32, three sections; atmo_multiscatter.comp), per unit irradiance, no direct sun:
vec3 skyLightSection(float r, float muS, int section) {
    vec2 uv = altitudeSunUv(r, muS);
    return textureLod(skyIrradianceLut, vec2((uv.x + float(section)) / 3.0, uv.y), 0.0).rgb;
}
// Irradiance on an up-facing surface (cosine weighted).
vec3 clearSkyIrradiance(float r, float muS) { return skyLightSection(r, muS, 0); }
// pi x mean radiance of the upper hemisphere: the clear sky's light on a cloud volume from above.
vec3 clearSkyAbove(float r, float muS) { return skyLightSection(r, muS, 1); }
// pi x mean radiance of the lower hemisphere, air only: the sunlit air (and twilight band) below a point.
vec3 clearAirBelow(float r, float muS) { return skyLightSection(r, muS, 2); }

// --- phase functions ----------------------------------------------------------------------

float phaseRayleigh(float nu) { return 3.0 / (16.0 * W_PI) * (1.0 + nu * nu); }
float phaseHg(float nu, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * W_PI * pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5));
}
// Cornette-Shanks (aerosols): HG with the Rayleigh-like back lobe.
float phaseMie(float nu, float g) {
    float g2 = g * g;
    float k = 3.0 / (8.0 * W_PI) * (1.0 - g2) / (2.0 + g2);
    return k * (1.0 + nu * nu) / pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5);
}
// Draine (2003) phase function (HG with a cos^2 term), normalised.
float phaseDraine(float nu, float g, float alpha) {
    float g2 = g * g;
    return (1.0 - g2) * (1.0 + alpha * nu * nu) /
           (4.0 * W_PI * (1.0 + alpha * (1.0 + 2.0 * g2) / 3.0) * pow(max(1.0 + g2 - 2.0 * g * nu, 1e-4), 1.5));
}
// Approximate Mie phase function of water droplets (Jendersie & d'Eon, "An Approximate Mie Scattering
// Function for Fog and Cloud Rendering", SIGGRAPH 2023 Talks): HG + Draine blend fitted to Lorenz-Mie
// for droplet diameters 5-50 um. 'scale' shrinks both asymmetries (multiple-scattering octaves).
float phaseCloudDroplets(float nu, float diameter, float scale) {
    float d = clamp(diameter, 5.0, 50.0);
    float gHg = exp(-0.0990567 / (d - 1.67154));
    float gD = exp(-2.20679 / (d + 3.91029) - 0.428934);
    float alpha = exp(3.62489 - 8.29288 / (d + 5.52825));
    float wD = exp(-0.599085 / (d - 0.641583) - 0.665888);
    return mix(phaseHg(nu, gHg * scale), phaseDraine(nu, gD * scale, alpha), wD);
}
// Ice crystals (cirrus): a strong forward peak and a weak back lobe (no halo).
float phaseIce(float nu, float scale) { return mix(phaseHg(nu, 0.78 * scale), phaseHg(nu, -0.25 * scale), 0.12); }

// --- air medium ----------------------------------------------------------------------------

struct AirSample {
    vec3 extinction;
    vec3 rayleigh;   // scattering
    vec3 mie;        // scattering
    float fog;       // scattering of ground fog (grey)
    float precip;    // scattering of falling rain / snow (grey, forward-peaked)
    float rayleighDensity; // relative molecule density (Rayleigh-weighted LUT)
};

float ozoneDensity(float h) { return max(0.0, 1.0 - abs(h - 25000.0) / 15000.0); }

// The one model of the air's extinction: molecules, aerosols, ozone, mist and falling precipitation
// (effective band coefficients of the same spectral model the LUTs integrate). Precipitation falls
// from the lowest cloud base to the ground.
AirSample airAt(float altitude) {
    AirSample a;
    float h = max(altitude, 0.0);
    float rd = exp(-h / kRayleighScaleHeight);
    float md = exp(-h / kMieScaleHeight);
    a.rayleighDensity = rd;
    a.rayleigh = weather.rayleighScattering.rgb * rd;
    a.mie = weather.mieScattering.rgb * md;
    a.fog = weather.fog.x * exp(-h / max(weather.fog.y, 1.0));
    float precipTop = weather.cloudLayer.x;
    a.precip = (weather.precipitation2.x + weather.precipitation2.y) * (1.0 - smoothstep(precipTop - 150.0, precipTop, h));
    a.extinction = a.rayleigh + a.mie + weather.mieAbsorption.rgb * md + vec3(a.fog + a.precip) + weather.ozoneAbsorption.rgb * ozoneDensity(h);
    return a;
}
vec3 airScattering(AirSample a) { return a.rayleigh + a.mie + vec3(a.fog + a.precip); }

// Sunlight reaching a point in the planet frame (air only; clouds are applied by the caller).
vec3 sunlightAt(vec3 p) {
    float r = length(p);
    return weather.solarIrradiance.rgb * transmittanceToSpace(r, dot(p / r, weather.sunDirection.xyz));
}

// --- celestial lights ------------------------------------------------------------------------------
// Two direct lights: the Sun (0) and the Moon (1), each through the same transmittance LUT. The key
// light (weather.sunFromMoon.w) is the one the cloud shadow map and the scene's shadows follow.
int keyLight() { return int(weather.sunFromMoon.w + 0.5); }
vec3 celestialDirection(int i) { return i == 0 ? weather.sunDirection.xyz : weather.moonDirection.xyz; }
vec3 celestialIrradiance(int i) { return i == 0 ? weather.solarIrradiance.rgb : weather.moonIrradiance.rgb; }
vec3 celestialLightAt(vec3 p, int i) {
    float r = length(p);
    return celestialIrradiance(i) * transmittanceToSpace(r, dot(p / r, celestialDirection(i)));
}
// Cone-march weight of light i in the clouds (< 0: its light there is negligible, skipped).
float celestialMarchWeight(int i) { return i == 0 ? weather.moonAxisZ.w : weather.moonAxisY.w; }
// The Moon's light matters this frame (WeatherSystem: moonMarchWeight >= 0); a uniform branch.
bool moonLightActive() { return weather.moonAxisY.w >= 0.0; }

// --- cloud layers (sorted by altitude) ---------------------------------------------------------

int cloudLayerCount() { return int(weather.cloudLayer.w + 0.5); }
float layerBase(int i) { return weather.cloudLayers[i].altitude.x; }
float layerTop(int i) { return weather.cloudLayers[i].altitude.y; }
bool cloudStatsValid() { return (weather.flags.x & WEATHER_FLAG_CLOUD_STATS) != 0u; }

float profileV(int layer, int row) { return (float(layer * kCloudProfileRows + row) + 0.5) / float(kMaxCloudLayers * kCloudProfileRows); }
float cloudProfileU(int layer, float h) {
    float x = (h - layerBase(layer)) / max(layerTop(layer) - layerBase(layer), 1.0);
    float n = float(kCloudProfileBins);
    return clamp(x, 0.5 / n, 1.0 - 0.5 / n);
}
vec4 profileTexel(int layer, int row, int bin) {
    return texelFetch(cloudLayerProfile, ivec2(bin, layer * kCloudProfileRows + row), 0);
}
// (cover, chord m, in-cloud extinction 1/m, mean extinction 1/m) at altitude h of a layer.
vec4 cloudLayerStats(int layer, float h) {
    if (!cloudStatsValid()) return vec4(0.0, 1500.0, 0.0, 0.0);
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(layer, h), profileV(layer, 0)), 0.0);
}
// (beam transmittance from h out of the layer towards the sun, mean optical depth above h, below h).
vec3 cloudFarField(int layer, float h) {
    if (!cloudStatsValid()) return vec3(1.0, 0.0, 0.0);
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(layer, h), profileV(layer, 1)), 0.0).xyz;
}
// Statistical beam transmittance from altitude h through the rest of ITS layer towards light i.
float cloudFarLightTransmittance(int layer, float h, int i) {
    if (h >= layerTop(layer) || !cloudStatsValid()) return 1.0;
    return textureLod(cloudLayerProfile, vec2(cloudProfileU(layer, max(h, layerBase(layer))), profileV(layer, 1 + i)), 0.0).x;
}
// Layer summary: (largest cover, mean chord, mean in-cloud extinction, vertical optical depth).
vec4 cloudLayerSummary(int layer) {
    if (!cloudStatsValid()) return vec4(0.0, 1500.0, 0.0, 0.0);
    return profileTexel(layer, 3, 0);
}

// --- weather maps (weather_map.comp) --------------------------------------------------------------
const float kWeatherMapExtent = 160000.0;
// Horizontal cloud-space position (metres) of a planet-frame point in layer i: the world position minus
// the layer's wind drift, so clouds stay fixed in the air mass that carries them.
vec2 worldGround(vec3 p) { return p.xz + weather.cameraPosition.xz / weather.cameraPosition.w; }
vec2 layerCloudSpace(vec3 p, int i) { return worldGround(p) - weather.cloudLayers[i].motion.xy; }
vec2 weatherMapUv(int i, vec2 q) { return (q - weather.cloudLayers[i].mapInfo.xy) / kWeatherMapExtent + 0.5; }
// Weather map slice i: R presence, G column top (fraction of the layer), B column base, A local type.
vec4 sampleWeatherMap(int i, vec2 q) {
    vec2 uv = weatherMapUv(i, q);
    vec4 w = textureLod(weatherMap, vec3(uv, float(i)), 0.0);
    float edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5)) * 2.0;
    w.r *= 1.0 - smoothstep(0.82, 0.98, edge);
    return w;
}

// Beam transmittance of the part of the ray p + L t inside layer j's shell, from the LARGE-SCALE cloud
// distribution along the actual path: the presence of the layer's weather map is sampled along every
// shell crossing (a ray grazing under a deck re-enters cloud altitudes 100-300 km towards a low sun) and
// converted into a local cloud fraction; each stretch is crossed as a Poisson process of clouds of the
// layer's mean chord and in-cloud extinction (cloudLayerSummary): T = exp(-sum c / lambda (1 - exp(-sigma
// lambda)) dt). Beyond the map window the presence at its border along the ray is held (a deck that
// continues still blocks a low sun - no "golden storm"; a deck that ends lets twilight light under it).
float layerPathTransmittance(int j, vec3 p, vec3 L) {
    vec4 summary = cloudLayerSummary(j);
    if (summary.z <= 0.0 || summary.x <= 0.0) return 1.0;
    float Rb = kPlanetRadius + layerBase(j), Rt = kPlanetRadius + layerTop(j);
    vec2 outer = raySphere(p, L, Rt);
    if (outer.y <= 0.0) return 1.0;
    float tPlanet = raySphere(p, L, kPlanetRadius).x;
    float tEnd = min(tPlanet > 0.0 ? min(outer.y, tPlanet) : outer.y, 400000.0);
    float t0 = max(outer.x, 0.0);
    if (tEnd <= t0) return 1.0;
    vec2 inner = raySphere(p, L, Rb);
    // Up to two crossings: [t0, inner.x] and [inner.y, tEnd] when the ray dips below the base, else one.
    vec2 seg[2];
    int segments = 1;
    seg[0] = vec2(t0, tEnd);
    if (inner.y > t0 && inner.x < tEnd) {
        seg[0] = vec2(t0, max(min(inner.x, tEnd), t0));
        seg[1] = vec2(max(inner.y, t0), tEnd);
        segments = 2;
    }
    float lambda = max(summary.y, 50.0);
    float perCloud = 1.0 - exp(-min(summary.z * lambda, 60.0));
    // Presence -> cloud fraction: the layer's measured largest cover belongs to its mean presence (~0.75
    // fill of a present column, clouds.glsl); clamp to the measured cover.
    float fill = summary.x / max(weather.cloudLayers[j].altitude.z, 0.05);
    float tau = 0.0;
    for (int k = 0; k < 2; ++k) {
        if (k >= segments) break;
        float a = seg[k].x, b = seg[k].y;
        if (b <= a) continue;
        const int kSamples = 6;
        float dt = (b - a) / float(kSamples);
        for (int i = 0; i < kSamples; ++i) {
            vec3 x = p + L * (a + (float(i) + 0.5) * dt);
            // Clamped to the window: beyond it the border's presence along the ray is held (continuous).
            vec2 uv = clamp(weatherMapUv(j, layerCloudSpace(x, j)), vec2(0.01), vec2(0.99));
            float presence = textureLod(weatherMap, vec3(uv, float(j)), 0.0).r;
            float cover = clamp(presence * fill, 0.0, min(summary.x, 0.9999));
            tau += cover / lambda * perCloud * dt;
        }
    }
    return exp(-min(tau, 60.0));
}

// Statistical beam transmittance of a straight path of length 'chord' through a broken layer of uniform
// statistics (Poisson process of clouds; used where no position is known, e.g. the illumination cascade).
float brokenLayerTransmittance(vec4 summary, float chord) {
    float cover = clamp(summary.x, 0.0, 0.9999);
    if (chord <= 0.0 || cover <= 0.0 || summary.z <= 0.0) return 1.0;
    float lambda = max(summary.y, 50.0);
    // Clouds of mean chord lambda and gaps of mean chord lambda (1 - c) / c alternate: c / lambda
    // cloud crossings per metre.
    float n = chord * cover / lambda;
    return exp(-n * (1.0 - exp(-min(summary.z * lambda, 60.0))));
}

// Length of the part of the ray p + L t (t > 0) inside the spherical shell [R0, R1] (until the ray
// hits the planet).
float shellChord(vec3 p, vec3 L, float R0, float R1) {
    vec2 outer = raySphere(p, L, R1);
    if (outer.y <= 0.0) return 0.0;
    float tPlanet = raySphere(p, L, kPlanetRadius).x;
    float tEnd = tPlanet > 0.0 ? min(outer.y, tPlanet) : outer.y;
    float t0 = max(outer.x, 0.0);
    if (tEnd <= t0) return 0.0;
    float inside = tEnd - t0;
    vec2 inner = raySphere(p, L, R0);
    if (inner.y > 0.0 && inner.x < tEnd) {
        float a = max(inner.x, t0), b = min(inner.y, tEnd);
        inside -= max(b - a, 0.0);
    }
    return max(inside, 0.0);
}

// Beam transmittance of light i's ray from p through every cloud layer except 'skip' (large-scale
// distribution along the path; clouds.glsl marches the sample's own layer explicitly).
float otherLayersTransmittance(vec3 p, vec3 L, int skip) {
    float T = 1.0;
    int n = cloudLayerCount();
    for (int j = 0; j < kMaxCloudLayers; ++j) {
        if (j >= n) break;
        if (j == skip) continue;
        T *= layerPathTransmittance(j, p, L);
    }
    return T;
}

// The layer containing altitude h, or -1.
int layerAt(float h) {
    int n = cloudLayerCount();
    for (int j = 0; j < kMaxCloudLayers; ++j) {
        if (j >= n) break;
        if (h > layerBase(j) && h < layerTop(j)) return j;
    }
    return -1;
}

// Beam transmittance through all cloud layers for a point at the ground, averaged over the region
// (statistical): beyond the cloud shadow map and before statistics exist (CPU estimate).
float regionalLightVisibility(int i) {
    if (!cloudStatsValid()) return clamp(1.0 - weather.groundIrradiance.w, 0.0, 1.0);
    return otherLayersTransmittance(planetCamera(), celestialDirection(i), -1);
}
float regionalSunVisibility() { return regionalLightVisibility(0); }

// --- diffuse light between the cloud layers (cloud_layer.comp mode 2: two-stream cascade) ----------

// Combined cloud cover overhead and the diffuse radiance field at altitude h (between / below layers):
// x..z = 4 pi average radiance of the deck-lit field (downward diffuse irradiance from the layer above +
// upward irradiance from below, / 2 pi), w = combined cover of the layers above h.
vec4 deckRadianceField(float h) {
    int n = cloudLayerCount();
    if (n == 0 || !cloudStatsValid()) return vec4(0.0);
    // The nearest layer above h.
    int above = -1;
    for (int j = 0; j < kMaxCloudLayers; ++j) {
        if (j >= n) break;
        if (layerBase(j) >= h) { above = j; break; }
    }
    if (above < 0) return vec4(0.0);
    vec4 down = profileTexel(above, 4, 1); // leaving its base downwards, w = combined cover incl. it
    vec4 up = profileTexel(above, 4, 2);   // arriving at its base from below
    return vec4((down.rgb + up.rgb) / (2.0 * W_PI), down.w);
}

// --- sky light (sky_lighting.comp) -------------------------------------------------------------

bool skyLightValid() { return (weather.flags.x & WEATHER_FLAG_SKY_LIGHT) != 0u; }

// A lightning flash lights the whole cloud deck for a moment (an isotropic boost of the sky light).
vec3 lightningSkyRadiance() { return vec3(0.75, 0.82, 1.0) * (weather.lightning.w * 3.0 / W_PI); }

// Irradiance on an up-facing surface from the sky hemisphere (measured from the rendered sky cube).
vec3 skyIrradianceDown() {
    vec3 E = skyLightValid() ? skyLight.irradianceUp.rgb : weather.skyAmbient.rgb * W_PI;
    return E + lightningSkyRadiance() * W_PI;
}
// Total irradiance on the open ground: the sun's and the Moon's beams through the clouds (regional) + sky light.
vec3 groundIrradianceTotal() {
    vec3 moon = moonLightActive() ? celestialLightAt(planetCamera(), 1) * (max(weather.moonDirection.y, 0.0) * regionalLightVisibility(1)) : vec3(0.0);
    return weather.groundIrradiance.rgb * (max(weather.sunDirection.y, 0.0) * regionalSunVisibility()) + moon + skyIrradianceDown();
}

// --- night sky sources -----------------------------------------------------------------------------

// Artificial light from the ground (light pollution): an upward, roughly isotropic light field of
// radiance L0 exp(-h / H), scattered by the real air (skyglow) and lighting cloud bases from below.
vec3 artificialLightField(float h) {
    if (weather.skyglowColour.w < 0.5) return vec3(0.0);
    return weather.skyglowColour.rgb * (weather.nightSky.x * exp(-max(h, 0.0) / max(weather.nightSky.y, 1.0)));
}

// J2000 equatorial direction of a world direction.
vec3 worldToJ2000(vec3 d) { return vec3(dot(weather.celestial0.xyz, d), dot(weather.celestial1.xyz, d), dot(weather.celestial2.xyz, d)); }

// Diffuse starlight and the Milky Way outside the atmosphere, radiance in units.
vec3 milkyWayRadiance(vec3 d, float lod) {
    vec3 e = worldToJ2000(d);
    float ra = atan(e.y, e.x);
    float u = ra * (0.5 / W_PI);
    u = u - floor(u);
    float v = 0.5 - asin(clamp(e.z, -1.0, 1.0)) / W_PI;
    return textureLod(milkyWayMap, vec2(u, v), lod).rgb * weather.celestial0.w;
}

// Natural airglow: emission of a thin layer at ~90 km (van Rhijn factor towards the horizon).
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

// --- in-scattering of the air ------------------------------------------------------------------------

// Single scattering of light i at a point (planet frame) for view direction d, per unit length, without
// the cloud visibility: Rayleigh with the Rayleigh-weighted transmittance (exact per band), aerosols, mist
// and precipitation with the sunlight transmittance.
vec3 airSingleLight(AirSample a, vec3 p, vec3 d, int i) {
    vec3 L = celestialDirection(i);
    float r = length(p);
    float mu = dot(p / r, L);
    float nu = dot(d, L);
    vec3 E0 = celestialIrradiance(i);
    vec3 Tr = rayleighTransmittanceToSpace(r, mu);
    vec3 rayleigh = weather.rayleighScattering.rgb * (a.rayleighDensity * phaseRayleigh(nu)) * Tr;
    vec3 T = transmittanceToSpace(r, mu);
    vec3 other = (a.mie * phaseMie(nu, weather.mieAbsorption.w) + vec3(a.fog * phaseHg(nu, 0.6) + a.precip * phaseHg(nu, weather.precipitation2.z))) * T;
    return E0 * (rayleigh + other);
}
// Higher scattering orders at a point: Psi_ms (clear sky) for the part of the sky above that is open,
// the diffuse radiance field of the cloud decks for the covered part (deckRadianceField), so the haze
// under a closed deck is lit by the deck, not by the sun.
vec3 airMultipleScattering(AirSample a, vec3 p) {
    float r = length(p);
    vec3 up = p / r;
    vec4 deck = deckRadianceField(r - kPlanetRadius);
    vec3 psi = multipleScattering(r, dot(up, weather.sunDirection.xyz)) * weather.solarIrradiance.rgb;
    if (moonLightActive()) psi += multipleScattering(r, dot(up, weather.moonDirection.xyz)) * weather.moonIrradiance.rgb;
    return airScattering(a) * (psi * (1.0 - deck.w) + deck.rgb * deck.w + lightningSkyRadiance() * 0.3);
}
// All sources at a point p (planet frame) for view direction d: single scattering of the Sun and the
// Moon (each with its cloud visibility), higher orders, and the artificial light field (skyglow).
vec3 airInscatterAll(AirSample a, vec3 p, vec3 d, float sunVisibility, float moonVisibility) {
    vec3 scattering = airScattering(a);
    vec3 skyglow = scattering * artificialLightField(length(p) - kPlanetRadius);
    if (weather.flags.w == WEATHER_DEBUG_SKYGLOW) return skyglow;
    vec3 result = airMultipleScattering(a, p) + skyglow;
    if (sunVisibility > 0.0) result += airSingleLight(a, p, d, 0) * sunVisibility;
    if (moonVisibility > 0.0 && moonLightActive()) result += airSingleLight(a, p, d, 1) * moonVisibility;
    return result;
}

// --- sampling noise ------------------------------------------------------------------------------

// Interleaved gradient noise (Jimenez 2014) with a per-frame golden-ratio offset.
float wNoise(vec2 pixel, float frame) {
    float n = fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
    return fract(n + frame * 0.61803399);
}
// Spatio-temporal blue noise: a 64 x 64 void-and-cluster mask (WeatherRenderer::createBlueNoise),
// shifted every frame along the R2 sequence, its value rotated by the golden ratio. Per-pixel jitter
// with blue-noise error distribution (the temporal filter removes it faster than white noise or IGN).
float blueNoiseJitter(ivec2 pixel, float salt) {
    ivec2 offset = ivec2(weather.noiseInfo.xy + vec2(salt * 17.0, salt * 29.0));
    float n = texelFetch(blueNoise, (pixel + offset) & 63, 0).r;
    return fract(n + weather.noiseInfo.z + salt * 0.38196601);
}

#endif // WEATHER_COMMON_GLSL
