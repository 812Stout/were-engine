// Runtime-configurable renderer settings. Everything here can be changed between frames; the
// renderer recreates GPU resources itself when a change requires it (shadow resolution).
#pragma once

#include <algorithm>
#include <cmath>

#include "fire/fire_params.h"

#include <glm/glm.hpp>

#include <cstdint>

namespace weather {
struct WeatherFrame;
class HydrologyWorker;
} // namespace weather

namespace gfx {

// Values are mirrored by the DEBUG_VIEW_* constants in shaders/common.glsl.
enum class DebugView : uint32_t {
    Lit,
    Albedo,
    Normal,
    GeometryNormal,
    Roughness,
    Metallic,
    UV,
    Lighting,
    Occlusion,
    Emissive,
    ShadowCascades, // tints the scene by the cascade each pixel samples
    ShadowFactor,   // sun visibility only
    MipLevel,       // which base colour mip the GPU selects
    LightCount,     // number of point lights reaching each pixel
    Overdraw,       // how many fragments were shaded per pixel
    RtShadow,         // ray-traced sun visibility (needs hardware ray tracing)
    ShadowDifference, // shadow map visibility minus ray-traced visibility
    RayCount,         // rays traced per pixel (shadow rays in the rasterizer, all rays in the path tracer)
    PtSamples,        // path tracer: accumulated samples
    PomHeight,        // parallax mapping: height map value at the displaced UV
    PomDisplacement,  // parallax mapping: UV displacement and layers marched
    DenoiseRaw,       // path tracer reconstruction: this frame's samples only
    DenoiseTemporal,  // path tracer reconstruction: temporal accumulation, no spatial filter
    DenoiseVariance,  // path tracer reconstruction: relative noise of the accumulated mean
    DenoiseHistory,   // path tracer reconstruction: history length per pixel
    MotionVectors,    // path tracer reconstruction: screen-space motion
    Depth,            // distance from the camera (both renderers)
    DirectLighting,   // path tracer: light reaching the camera after one scattering event (emission + NEE at the first hit)
    IndirectLighting, // path tracer: everything after the first bounce
    InstanceId,       // path tracer: acceleration-structure instance / geometry of the first hit
    // Raster G-buffer (hybrid stage 1, raster_gbuffer.h): the stored values decoded, comparable with
    // the forward views above that compute the same quantities directly.
    GBufferNormal,
    GBufferRoughness,
    GBufferBaseColor,
    GBufferMetallic,
    GBufferOcclusion,
    HiZMin,           // Hi-Z pyramid level hybrid.hizDebugLevel, nearest depth
    HiZMax,           // same level, farthest depth
    HiZPrevious,      // previous frame's pyramid, level 0 (temporal history)
    // Hybrid stage 2 (screen_space_lighting.h): produced by the indirect resolve in Hybrid mode.
    SsilvbIndirect,   // near-field indirect light gathered by SSILVB (denoised)
    SsilvbVisibility, // directional ambient occlusion: cosine-weighted share of open directions
    SsilvbBentNormal, // mean open direction
    SsrReflection,    // screen-space reflection radiance (where it has confidence)
    SsrConfidence,    // 0 = sky / environment fallback, 1 = screen-space hit
    IndirectDiffuse,  // final indirect diffuse (near field + sky through open directions)
    IndirectSpecular, // final indirect specular (SSR blended with the environment fallback)
    Count
};
const char* debugViewName(DebugView view);
// Whether a debug view is produced by the rasterizer / the path tracer. Views a renderer
// cannot produce are disabled in the UI for it (and fall back to "lit" if requested anyway).
bool debugViewSupported(DebugView view, bool pathTraced);

// Aces: Narkowicz' curve per channel. AcesHill: the fit with the ACES gamut matrices. Agx: Sobotka's
// film-like transform. The last two take very bright colours (fire, lamps) to white like film does,
// where a curve per channel pins them at pure yellow or orange.
enum class Tonemapper : uint32_t { Aces, Reinhard, Clamp, AcesHill, Agx, Count };
const char* tonemapperName(Tonemapper tonemapper);

// How the frame's image is produced.
enum class RenderMode : uint32_t {
    Raster,     // rasterizer (shadow maps or ray-queried shadows)
    PathTraced, // progressive path tracing with the hardware ray tracing pipeline
    Hybrid,     // adaptive hybrid (in development: stage 1 renders as the rasterizer, with the G-buffer)
    Count
};
const char* renderModeName(RenderMode mode);

// How the rasterizer determines the sun's visibility.
enum class ShadowTechnique : uint32_t {
    ShadowMaps, // cascaded shadow maps
    RayTraced,  // one or more ray queries per fragment against the scene TLAS
    Compare,    // split screen: shadow maps on the left, ray traced on the right
    Count
};
const char* shadowTechniqueName(ShadowTechnique technique);

enum class ShadingModel : uint32_t {
    Legacy, // Lambert + normalized Blinn-Phong (Phase 1 shader, kept working)
    Pbr,    // metallic-roughness Cook-Torrance BRDF from shaders/pbr_brdf.glsl
    Count
};

struct ShadowSettings {
    bool enabled = true;
    uint32_t cascadeCount = 4;       // 1..4
    uint32_t resolution = 2048;      // per cascade, square
    float maxDistance = 60.0f;       // metres from the camera covered by shadows
    float splitLambda = 0.8f;        // 0 = uniform splits, 1 = logarithmic
    bool stabilize = true;           // snap cascades to texel increments (no shimmering)
    float depthBiasConstant = 1.5f;  // in depth-buffer units
    float depthBiasSlope = 2.0f;     // multiplied by the polygon's depth slope
    float normalOffset = 1.5f;       // receiver offset along the normal, in shadow texels
    uint32_t pcfRadius = 1;          // 0 = one bilinear tap, 1 = 3x3 taps, 2 = 5x5 taps
    bool cullCasters = true;         // frustum-cull draws per cascade

    // Ray-traced shadows (ignored without hardware ray tracing: shadow maps are used instead).
    ShadowTechnique technique = ShadowTechnique::ShadowMaps;
    float rtNormalBias = 0.002f;     // metres the ray origin is moved along the surface normal
    bool rtSoft = false;             // sample the sun's disc (RenderSettings::sunAngularRadius) for penumbrae
    uint32_t rtSoftRays = 4;         // rays per fragment when soft shadows are on (1..16)
    float compareSplit = 0.5f;       // position of the divider in Compare mode, fraction of the width
};

constexpr uint32_t kMaxShadowCascades = 4;

// How the path tracer picks the point light it sends a shadow ray to at each vertex.
enum class LightSampling : uint32_t {
    Uniform, // uniformly among the lights whose range reaches the vertex (Phase 3)
    Power,   // in proportion to each light's unoccluded contribution: intensity * falloff * cosine
    Count
};
const char* lightSamplingName(LightSampling strategy);

enum class DenoiserQuality : uint32_t { Low, Medium, High, Custom, Count };
const char* denoiserQualityName(DenoiserQuality quality);
// Which reconstruction turns the path tracer's samples into the image. DLSS Ray Reconstruction
// (NVIDIA RTX GPUs, NGX) falls back to the custom denoiser where it is unavailable.
enum class DenoiserBackend : uint32_t { Custom, DlssRayReconstruction, Count };
const char* denoiserBackendName(DenoiserBackend backend);

// Spatiotemporal reconstruction of the path-traced image (SVGF-style, see denoiser.h).
// 'spatial' and 'temporal' both off = the unbiased progressive reference accumulation.
struct DenoiserSettings {
    DenoiserBackend backend = DenoiserBackend::DlssRayReconstruction;
    uint32_t rrPreset = 4;            // DLSS-RR render preset: 0 driver default, 4 D (measured best here), 5 E, 6 F
    // DLSS-RR upscaling: the path tracer traces at this fraction of the output resolution per axis
    // and DLSS-RR reconstructs the full-resolution image. 1 = DLAA (no upscaling), 0.667 Quality,
    // 0.58 Balanced, 0.5 Performance, 0.333 Ultra Performance. Ray dispatch cost scales with its square.
    float rrRenderScale = 0.667f;
    // Custom: denoise the specular lobe's light separately (reflection-aware reprojection and
    // roughness-limited filtering). Off by default: measured no gain on the bundled scenes (<= 3 %
    // of pixels glossy) at 2.5-5 ms more ray dispatch time (README, Phase 6).
    bool specularSignal = false;
    bool haltonJitter = false;        // custom: one Halton offset per frame for all pixels (else random per pixel)
    bool spatial = true;              // edge-avoiding a-trous filtering ("denoising")
    bool temporal = true;             // reprojection and accumulation of history across frames
    DenoiserQuality quality = DenoiserQuality::Medium;
    uint32_t iterations = 5;          // a-trous iterations (taps 1, 2, 4, 8 ... pixels apart)
    bool wideKernel = false;          // 5x5 kernel per iteration (else 3x3)
    float phiColor = 4.0f;            // luminance edge-stopping, in standard deviations of the mean
    float phiNormal = 64.0f;          // normal edge-stopping exponent
    float phiDepth = 1.0f;            // plane-distance tolerance, in pixel footprints per tap distance
    uint32_t historyCap = 256;        // frames of history where the camera is still
    uint32_t movingHistoryCap = 24;   // ... where the surface moves on screen (less resampling blur)
    float depthTolerance = 0.02f;     // history rejection: relative depth difference
    float normalTolerance = 0.85f;    // history rejection: minimum cosine between normals
    bool taa = true;                  // temporal anti-aliasing of the result (needs jitter)
    float taaBlend = 0.1f;            // weight of the current frame in TAA
    bool jitter = true;               // sub-pixel jitter of camera rays
    bool compare = false;             // split screen: raw samples left, denoised right
    float compareSplit = 0.5f;        // divider position, fraction of the width
};
// Sets iterations / kernel of a quality preset (no-op for Custom).
void applyDenoiserQuality(DenoiserSettings& settings, DenoiserQuality quality);

// The camera's lens and sensor (camera_optics.h). Applied to the finished image.
struct CameraOpticsSettings {
    bool enabled = true;
    bool bloom = true;                // veiling glare: light the lens scatters over the image
    float bloomStrength = 0.02f;      // share of the light that is scattered (real lenses 0.01 - 0.05)
    float bloomScatter = 0.7f;        // how wide (0 = tight, 1 = over the whole image)
    bool lensFlare = true;            // reflections between the lens's glass surfaces, and the star
    float ghostIntensity = 1.0f;      // 1 = physical
    float starburst = 1.0f;           // diffraction at the aperture blades; 1 = physical
    uint32_t lensCoating = 1;         // 0 = uncoated (strong flare), 1 = single layer, 2 = multi-coated
    float fNumber = 8.0f;             // stopped down: smaller ghosts, longer star
    uint32_t apertureBlades = 6;
    float apertureRotation = 0.26f;   // radians
    float bladeCurvature = 0.1f;      // 0 = straight blades, 1 = round aperture
    float vignette = 0.2f;            // share of the natural (cosine-fourth) falloff
    float chromaticAberration = 0.0f; // lateral, 1 = 0.5 % between red and blue at the corner
    float filmGrain = 0.0f;           // sensor noise
    float whiteBalance = 6500.0f;     // K of the light rendered neutral (6500 = off; 3200 = tungsten)
};

// Volumetric lighting (volumetric_lighting.h): light shafts in dust, haze and the weather's air.
enum class VolumetricQuality : uint32_t { Low, Medium, High, Ultra, Custom, Count };
const char* volumetricQualityName(VolumetricQuality quality);

inline constexpr uint32_t kMaxDustVolumes = 4; // shaders: kMaxVolumes (volumetric_common.glsl)

// A box of dusty air. Independent of the outdoor haze and of the weather's fog.
struct DustVolume {
    glm::vec3 min{0.0f}, max{0.0f}; // scene units
    float density = 0.03f;          // extinction, 1/m
    float feather = 0.5f;           // m, fades in from the faces of the box
    glm::vec3 tint{1.0f};           // colour of the dust (times 'albedo')
    // How strongly this dust answers to each kind of light; 1 = physical. Beams can be made to stand out
    // without thickening the air, which would grey out the room as well.
    float sunGain = 1.0f, lampGain = 1.0f, skyGain = 1.0f;
    bool enclosedOnly = false;      // only where geometry closes off the sky: rooms, not the garden
};

struct VolumetricSettings {
    bool enabled = true;
    // Every preset but Custom decides resolutionDivisor, the sample counts and filterPasses.
    VolumetricQuality quality = VolumetricQuality::High;
    uint32_t resolutionDivisor = 2;  // 1 = full resolution, 2 = half, 3, 4
    uint32_t dustSamples = 14;       // per ray through dust volumes, one shadow ray each
    uint32_t airSamples = 8;         // per ray through haze and weather air, one shadow ray each
    uint32_t lampSamples = 1;        // per ray, over all point lights
    uint32_t skySamples = 1;         // per ray: daylight from the sky through openings
    uint32_t filterPasses = 2;       // depth-aware blur after the temporal accumulation

    float density = 1.0f;            // multiplies the density of every dust volume
    float albedo = 0.95f;            // share of the extinction that scatters; the rest is absorbed
    float anisotropy = 0.45f;        // Henyey-Greenstein g of dust and haze: 0 = even, towards 1 = forward
    float sunIntensity = 1.0f;       // 1 = physical
    float lampIntensity = 1.0f;
    float skyIntensity = 1.0f;
    float densityVariation = 0.35f;  // thicker and thinner currents in the dust, 0 = even
    float haze = 0.0f;               // extinction of an even outdoor haze, 1/m (on top of the weather's air)
    bool weatherAir = true;          // the weather's own mist and air cast shafts too
    float range = 80.0f;             // m, haze and weather air are sampled this far

    bool temporal = true;
    uint32_t historyFrames = 24;
    uint32_t debugView = 0;          // 1 = scattered light alone, 2 = transmittance

    // Scenes without volumes of their own: one over the whole scene (not larger than 150 m).
    bool sceneDust = true;
    float sceneDustDensity = 0.008f; // 1/m
    bool sceneDustEnclosedOnly = false;
    uint32_t volumeCount = 0;        // set by the application
    DustVolume volumes[kMaxDustVolumes];
};
// The settings with the preset's values filled in and everything in range.
VolumetricSettings resolveVolumetricQuality(const VolumetricSettings& settings);

struct PathTracerSettings {
    uint32_t samplesPerFrame = 1;  // paths per pixel traced each frame (1..64)
    uint32_t maxBounces = 4;       // indirect bounces after the first hit; 0 = direct lighting only
    uint32_t maxSamples = 0;       // stop accumulating at this many samples per pixel, 0 = never
    bool sunNee = true;            // sample the sun explicitly at every path vertex
    bool sunMis = true;            // combine explicit sun sampling with BSDF sampling (power heuristic)
    bool russianRoulette = true;   // probabilistic termination after the second bounce
    float radianceClamp = 0.0f;    // clamp for indirect contributions, 0 = off (unbiased)
    bool deterministic = true;     // same seed after every reset: identical images for identical input
    uint32_t seed = 0;
    // Light sampling. The light fixture around each point light (its glass and bulb) is part
    // of the emitter and does not shadow that light; everything else does.
    LightSampling lightSampling = LightSampling::Power;
    // Importance-sample the HDR environment (MIS with BSDF rays). Off by default: on Sponza the
    // sky enters through the courtyard opening, cosine-weighted BSDF rays already find it, and
    // the extra incoherent shadow ray per vertex measured lower efficiency (error x time).
    bool environmentNee = false;
    uint32_t environmentNeeMaxBounce = 64; // ... at path vertices up to this bounce (0 = camera hit only)
    bool emissiveNee = true;       // sample emissive triangles explicitly (MIS with BSDF rays)
    uint32_t rouletteStartBounce = 2; // Russian roulette from this bounce on
    // Experimental (Phase 5 ReSTIR DI evaluation): resampled importance sampling of emissive
    // triangles - 'risCandidates' candidates from the power table, one chosen by its unshadowed
    // contribution (BSDF x emission x geometry); emitters are then reached by light sampling only
    // (unbiased without RIS-aware MIS). 0 = off (the default sampler). No temporal / spatial reuse.
    uint32_t risCandidates = 0;
    DenoiserSettings denoiser;
};

enum class ParallaxPreset : uint32_t { Low, Medium, High, Ultra, Custom, Count };
const char* parallaxPresetName(ParallaxPreset preset);

// Parallax occlusion mapping (rasterizer only; applies to materials that have a height map).
struct ParallaxSettings {
    bool enabled = true;
    ParallaxPreset preset = ParallaxPreset::Medium;
    float heightScale = 0.03f;       // metres between the lowest and the highest point of a height map
    uint32_t minLayers = 8;          // ray march steps when looking straight at the surface
    uint32_t maxLayers = 32;         // ... and at grazing angles
    bool selfShadow = true;          // march towards the sun for shadows inside the relief
    float selfShadowStrength = 1.0f;
    float fadeStart = 10.0f;         // metres from the camera where the effect starts to fade out
    float fadeEnd = 18.0f;           // ... and where it is gone (no height samples beyond)
};
// Sets the layer counts of a preset (no-op for Custom).
void applyParallaxPreset(ParallaxSettings& settings, ParallaxPreset preset);

// Weather rendering (WeatherRenderer): procedural sky and volumetric clouds, cloud shadows, wet
// surfaces and precipitation. Off by default: the HDR environment lights the scene as before.
// Weather diagnostic views (WEATHER_DEBUG_* in shaders/weather_common.glsl).
enum class WeatherDebugView : uint32_t {
    None,
    CloudCoverage, // sky: weather map at the cloud layer (cloud type as hue, presence as brightness)
    MarchSteps,    // sky: cloud march iterations relative to the budget
    History,       // sky: marched this frame / filled from the reprojected history / temporal correction
    Volumetric,    // the haze alone, with cloud shadows (god rays); clouds not drawn
    RainExposure,  // surfaces: rain reaches / sheltered ground / covered
    Wetness,       // surfaces: wetness and standing water
    Runoff,        // surfaces: flow direction and speed, wall rivulets
    Drips,         // surfaces: drip rate below edges
    SunTransmittance, // cloud transmittance of the sun's beam: geometry at the surface, sky below the cloud base
    Extinction,    // 1 - transmittance of the air (rain, snow, mist included) along the view ray
    CloudDepth,    // sky: cloud optical depth along the view ray (log heat)
    Stars,         // sky: catalogue stars only
    MilkyWay,      // sky: Milky Way / diffuse starlight only
    Moon,          // sky: the lunar disc only
    Skyglow,       // sky and air: artificial skyglow only
    DirectLight,   // geometry (rasterizer, PBR): direct light only (Sun, Moon, lamps)
    IndirectLight, // geometry (rasterizer, PBR): sky / ambient light only
    Count
};
// Pre-exposure of the HDR target (RGBA16F). The renderer works in absolute units (1 unit = 5333 cd/m^2):
// a moonless night sky is ~1e-8 units, below half-float precision (subnormal step 6e-8) - it banded
// into contours. The rasterizer and the weather composite therefore write radiance x P with P = 2^EV
// (the frame's own exposure, so the stored values are display-scaled) and the tone mapper divides by P.
// The path tracer keeps P = 1 (unchanged; its accumulation is FP32). Sky view and sky cube are FP32 and
// stay physical.
inline float preExposureScale(float exposureEv, bool pathTraced) { // pathTraced: also pass true without weather (P = 1)
    if (pathTraced) return 1.0f;
    return std::exp2(std::clamp(exposureEv, -4.0f, 16.0f));
}

// Lux per renderer unit (weather/astronomy.h astro::kLuxPerUnit).
constexpr float kLuxPerRendererUnit = 128000.0f / 24.0f;
// Radiant intensity (units/sr) of an isotropic lamp of 'lumens'.
inline float lampIntensityUnits(float lumens) { return lumens / (4.0f * 3.14159265f) / kLuxPerRendererUnit; }
// Distance (m) at which a light of intensity I (units/sr) falls to 'cutoffLux' (inverse square).
inline float physicalLightRange(float intensityUnits, float cutoffLux) {
    const float r = std::sqrt(std::max(intensityUnits, 0.0f) * kLuxPerRendererUnit / std::max(cutoffLux, 1e-6f));
    return r > 0.1f ? r : 0.1f;
}

inline const char* weatherDebugViewName(WeatherDebugView v) {
    static const char* names[] = {"off", "cloud_coverage", "march_steps", "history", "volumetric", "rain_exposure", "wetness", "runoff", "drips",
                                  "sun_transmittance", "extinction", "cloud_depth", "stars", "milky_way", "moon", "skyglow", "direct", "indirect"};
    const uint32_t i = static_cast<uint32_t>(v);
    return i < static_cast<uint32_t>(WeatherDebugView::Count) ? names[i] : "off";
}

// Sky / cloud quality presets (2026-12-02). Reference: full-resolution sky view, every pixel marched every
// frame with long budgets, the clear air behind the clouds integrated explicitly (no sky-view LUT) - for
// visual comparisons with a static camera, not for interactive use.
enum class SkyQuality : uint32_t { Low, Medium, High, Ultra, Reference, Count };

struct WeatherRenderOptions {
    bool enabled = false;
    SkyQuality skyQuality = SkyQuality::High;
    uint32_t skyResolutionDivisor = 2; // sky view: 1 full, 2 half, 4 quarter resolution (set by the quality preset)
    uint32_t viewSteps = 72;       // cloud march budget per camera-view pixel (half resolution)
    uint32_t lightSteps = 6;       // cone samples towards the sun per cloud sample
    uint32_t cubeSteps = 40;       // cloud march budget for the lighting cube map
    bool precipitation = true;     // rain / snow streaks and splashes in the composite
    bool surfaces = true;          // wet / snowy materials in the path tracer
    bool composite = true;         // full-resolution sky, aerial perspective (else only the cube is used)
    bool quarterRate = true;       // sky view: march a quarter of the pixels per frame (temporal fill)
    // Rain streak opacity relative to the photometric estimate (diameter / streak length). The
    // physical value makes streaks almost invisible on screen; cameras show them more because
    // drops catch light sources and the sky. 1 = strictly physical.
    float streakVisibility = 4.0f;
    float exposureTime = 1.0f / 50.0f; // seconds: motion blur length of the drops
    // Night sky components (debug toggles: off removes the component, the rest is unchanged).
    bool stars = true;
    bool milkyWay = true;
    bool moon = true;
    bool nightVision = true; // mesopic / scotopic perception in the tone mapping (perceptual, not radiometric)
    WeatherDebugView debugView = WeatherDebugView::None; // not saved with the settings
};

// Sets the march budgets, the sky view resolution and the quarter-rate marching of a quality preset.
inline void applySkyQuality(WeatherRenderOptions& o, SkyQuality q) {
    o.skyQuality = q;
    switch (q) {
    case SkyQuality::Low: o.viewSteps = 40; o.lightSteps = 4; o.cubeSteps = 24; o.skyResolutionDivisor = 4; o.quarterRate = true; break;
    case SkyQuality::Medium: o.viewSteps = 56; o.lightSteps = 5; o.cubeSteps = 32; o.skyResolutionDivisor = 2; o.quarterRate = true; break;
    case SkyQuality::High: o.viewSteps = 72; o.lightSteps = 6; o.cubeSteps = 40; o.skyResolutionDivisor = 2; o.quarterRate = true; break;
    case SkyQuality::Ultra: o.viewSteps = 128; o.lightSteps = 8; o.cubeSteps = 64; o.skyResolutionDivisor = 2; o.quarterRate = false; break;
    case SkyQuality::Reference: o.viewSteps = 256; o.lightSteps = 8; o.cubeSteps = 96; o.skyResolutionDivisor = 1; o.quarterRate = false; break;
    default: break;
    }
}
inline const char* skyQualityName(SkyQuality q) {
    switch (q) {
    case SkyQuality::Low: return "low";
    case SkyQuality::Medium: return "medium";
    case SkyQuality::High: return "high";
    case SkyQuality::Ultra: return "ultra";
    case SkyQuality::Reference: return "reference";
    default: return "?";
    }
}

// Adaptive hybrid renderer (docs/WERE_ROADMAP.md). Stage 1: diagnostics only.
struct HybridSettings {
    uint32_t hizDebugLevel = 0; // Hi-Z level shown by the HiZMin / HiZMax debug views
    // Stage 2: screen-space indirect light (SSILVB) and reflections, Hybrid mode only. With both
    // off, Hybrid reproduces Raster (the ambient term is still resolved after the scene pass).
    bool ssilvb = true;
    uint32_t ssilvbSlices = 2;         // slice directions per pixel and frame (half resolution)
    uint32_t ssilvbSteps = 8;          // samples per slice side
    float ssilvbRadius = 6.0f;         // world-space gather radius (m); at most half the screen height in pixels
    float ssilvbThickness = 1.5f;      // assumed thickness of every depth sample (m)
    float ssilvbIntensity = 1.0f;      // scale of the gathered indirect light (1 = physical)
    float ssilvbMaxLuminance = 32.0f;  // per-sample radiance clamp, pre-exposed (fireflies, feedback)
    bool ssr = true;
    float ssrRoughnessCutoff = 0.6f;   // above: environment only (fades out from 0.75 x cutoff)
    float ssrThickness = 0.3f;         // hit acceptance: view-space distance to the depth surface (m)
    uint32_t ssrMaxIterations = 64;    // Hi-Z traversal steps per ray
    bool temporal = true;              // temporal accumulation of both signals
    bool denoise = true;               // spatial filter of the SSILVB signal
};

struct RenderSettings {
    RenderMode renderMode = RenderMode::Raster;
    DebugView debugView = DebugView::Lit;
    ShadingModel shadingModel = ShadingModel::Pbr; // falls back to Legacy if PBR is unavailable
    bool wireframe = false;
    bool frustumCulling = true;
    bool drawTransparent = true; // diagnostic: skip alpha-blended draws (G-buffer checks: it holds opaque surfaces only)
    bool useVertexColors = true; // glTF: COLOR_0 multiplies base colour (all white in Sponza)
    // When set, culling uses this view-projection instead of the camera's (frozen frustum).
    const glm::mat4* cullingViewProjection = nullptr;

    // Sun. The scene's directional light supplies the direction unless overridden.
    bool useSceneSunDirection = true;
    glm::vec3 sunDirection = glm::normalize(glm::vec3(0.3f, 1.0f, 0.2f)); // towards the sun
    glm::vec3 sunColor{1.0f, 0.95f, 0.85f};
    float sunIntensity = 4.0f;
    // Use the sun irradiance measured in the HDR environment (colour and strength) instead of
    // sunColor * sunIntensity. The direction still comes from the scene / the settings above.
    bool sunFromEnvironment = true;
    // Angular radius of the sun's disc in degrees (the real sun: 0.27). Used by the path tracer
    // and by soft ray-traced shadows; 0 = a point-like sun with hard shadows.
    float sunAngularRadius = 0.27f;

    // Ambient: either the environment's irradiance map or a two-colour hemisphere.
    bool environmentLighting = true;
    float environmentIntensity = 1.0f;
    bool showSky = true;
    glm::vec3 ambientSky{0.30f, 0.36f, 0.46f};
    glm::vec3 ambientGround{0.16f, 0.14f, 0.12f};

    // Scene lights in photometric units. The renderer's units are absolute: 1 unit of irradiance =
    // 5333 lux (top-of-atmosphere sun 24 units ~ 128 klux; the bundled HDR environments deliver the same
    // ~10-25 units at midday), so 1 unit of radiant intensity = 5333 cd and 1 unit of radiance =
    // 5333 cd/m^2 (kLuxPerUnit in weather/astronomy.h).
    //  - lights without an authored intensity (every Sponza lantern, all FBX lights): an isotropic lamp of
    //    'lampLumens' (I = flux / 4 pi). 600 lm ~ a 40-60 W incandescent lantern bulb. The old default
    //    of 6 units/sr was ~32,000 cd per lantern - ~500x a real one, brighter than daylight in the shade.
    //  - glTF KHR_lights_punctual intensities are candela and are converted (scene_loader.cpp).
    //  - attenuation is the inverse square law; a light's range (for lights without an authored one) is
    //    where its illuminance falls to 'lightCutoffLux', far enough that the range window of
    //    pointLightAttenuation() does not bend the inverse square noticeably where the light matters.
    float lampLumens = 600.0f;
    float lightCutoffLux = 0.001f;

    // Post processing.
    float exposureEv = 0.0f; // stops; the linear scale is 2^EV
    Tonemapper tonemapper = Tonemapper::Aces;
    bool fxaa = true;
    CameraOpticsSettings optics;
    VolumetricSettings volumetrics;

    ShadowSettings shadows;
    bool shadowMapPreview = false;

    PathTracerSettings pathTracer;
    HybridSettings hybrid;
    ParallaxSettings parallax;

    glm::vec3 clearColor{0.45f, 0.58f, 0.78f}; // background when no sky is drawn

    // Weather: options, and this frame's simulated state (both must be set for weather to render).
    WeatherRenderOptions weather;
    const weather::WeatherFrame* weatherFrame = nullptr;
    const weather::HydrologyWorker* hydrology = nullptr;
    float sceneGroundLevel = 0.0f; // scene units: height of the main walkable level (cloud altitudes are above it)
    float worldScale = 1.0f;       // scene units per metre

    // Volumetric fire and smoke (fire_renderer.h).
    fire::FireSettings fire;
};

struct RenderStats {
    uint32_t drawCalls = 0;       // scene pass
    uint32_t visibleDraws = 0;
    uint32_t totalDraws = 0;
    uint64_t triangles = 0;       // scene pass
    uint32_t shadowDrawCalls = 0; // all cascades
    uint64_t shadowTriangles = 0;
    // What the last frame actually did (settings can ask for things the device cannot do).
    bool pathTraced = false;
    bool shadowMapsRendered = false;
    bool rayTracedShadows = false;
    bool parallaxMapping = false;
    uint32_t pathTracerSamples = 0;       // accumulated samples per pixel after this frame
    uint32_t pathTracerFrameSamples = 0;  // samples traced this frame (0 once the limit is reached)
};

} // namespace gfx
