// Volumetric fire: the emitter entities, their parameters, the quality presets and the scene files
// they are stored in. Plain CPU data, shared by the UI, the simulation, the streaming and the
// renderer (src/renderer/fire_renderer.h).
//
// Units are the engine's: metres (scaled by the scene's world scale), kelvin, seconds, and optical
// coefficients in 1/m. Emission is absolute: soot at temperature T emits sigma_a * B(T) (Kirchhoff),
// with B the Planck radiance in renderer units (1 unit = 5333 cd/m^2, see fire_blackbody.h).
#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fire {

// Volumes rendered at once (the size of the shaders' volume array, shaders/fire_common.glsl).
constexpr uint32_t kMaxFireVolumes = 8;

enum class FireSource : uint32_t {
    Simulation,  // solved live on the GPU (advection, buoyancy, combustion, pressure projection)
    VdbSequence, // animated OpenVDB / NanoVDB files streamed from disk
    Count
};
const char* fireSourceName(FireSource source);

struct FireEmitter {
    uint32_t id = 0;             // identity within a session (newEmitterId); not saved
    std::string name = "fire";
    bool enabled = true;
    FireSource source = FireSource::Simulation;

    // --- placement ------------------------------------------------------------------------------
    glm::vec3 position{0.0f};    // centre of the base of the volume (m)
    glm::vec3 size{2.0f, 4.0f, 2.0f}; // extent of the simulated box (m); sequences use 'scale' instead
    float yaw = 0.0f;            // degrees about +Y
    float scale = 1.0f;          // uniform scale of the whole volume

    // --- appearance (both sources) --------------------------------------------------------------
    float temperatureScale = 1.0f; // multiplies the field's temperature (K) before Planck's law
    float temperatureOffset = 0.0f; // K added to it
    float densityScale = 1.0f;     // multiplies the smoke density
    float intensity = 1.0f;        // multiplies the emission; 1 = physical
    float sootAbsorption = 6.0f;   // 1/m of luminous soot in the flame at full fuel (Kirchhoff emission)
    float smokeExtinction = 9.0f;  // 1/m of smoke at density 1
    glm::vec3 smokeAlbedo{0.42f, 0.40f, 0.38f}; // single scattering albedo (soot ~0.2, steam ~0.99)
    float anisotropy = 0.45f;      // Henyey-Greenstein g of the forward lobe
    float multipleScattering = 0.6f; // strength of the multiple scattering octaves (0 = single)
    float distortion = 1.0f;       // heat haze strength; 1 = physical refraction of hot air

    // --- animation ------------------------------------------------------------------------------
    float animationSpeed = 1.0f;

    // --- VDB sequence ---------------------------------------------------------------------------
    std::filesystem::path path;  // a .vdb / .nvdb file, or a directory of numbered frames
    float framesPerSecond = 24.0f;
    bool loop = true;
    bool zUp = true;             // Blender is Z up, Houdini Y up
    std::string densityGrid;     // empty: found by name (density, smoke, soot)
    std::string temperatureGrid; // empty: temperature, heat
    std::string flameGrid;       // empty: flame, flames, fuel, burn
    // Field temperature -> kelvin: T = ambient + value * temperatureRange. Solvers store normalised
    // heat (Mantaflow 0..~2, Houdini 0..~1 in shader units); already-kelvin fields are detected.
    float ambientTemperature = 293.0f;
    float temperatureRange = 1650.0f;

    // --- simulation -----------------------------------------------------------------------------
    float burnerRadius = 0.35f;  // m
    float fuelRate = 1.0f;       // burner strength
    float flameTemperature = 1900.0f; // K of complete combustion; sooty flames are ~1500-1900
    float burnRate = 2.4f;       // 1/s at which fuel is consumed (higher = shorter flames)
    float coolingRate = 1.0f;    // radiative cooling multiplier (T^4)
    float smokeYield = 0.9f;     // smoke produced per unit of fuel burned
    float smokeDissipation = 0.12f; // 1/s
    float buoyancy = 1.0f;       // multiplies g * (T - T0) / T0
    float expansion = 0.6f;      // gas expansion (divergence) where fuel burns
    float vorticity = 0.25f;     // vorticity confinement (restores the swirls the grid loses)
    float turbulence = 0.8f;     // curl noise forcing at the burner
    glm::vec3 wind{0.0f};        // m/s
    uint32_t seed = 1;
};

enum class FireQuality : uint32_t { Low, Medium, High, Ultra, Cinematic, Count };
const char* fireQualityName(FireQuality quality);

struct FireSettings {
    bool enabled = true;
    FireQuality quality = FireQuality::High;

    // Set by the quality preset.
    uint32_t renderDivisor = 1;      // 1 full, 2 half resolution ray march
    uint32_t maxSteps = 160;         // ray march budget per pixel (hard bound)
    float stepVoxels = 0.75f;        // step length in voxels inside the medium
    uint32_t lightGrid = 48;         // longest side of the in-scattering grid
    uint32_t lightSteps = 24;        // steps per shadow march of that grid
    uint32_t simResolution = 128;    // longest side of a simulated volume
    uint32_t pressureIterations = 40;
    uint32_t simSubsteps = 1;
    uint32_t shadowRaySteps = 16;    // smoke transmittance march of the path tracer's shadow rays

    // Global controls.
    bool lightScene = true;          // the path tracer samples fires as lights
    bool castSmokeShadows = true;    // smoke attenuates the sun, sky and lamps in the path tracer
    bool temporal = true;
    bool denoise = true;
    bool distortion = true;
    float historyBlend = 0.92f;      // most history a still pixel keeps
    uint32_t streamBudgetMiB = 768;  // device memory for streamed frames
    uint32_t streamAhead = 6;        // frames loaded ahead of playback

    // Not saved: this frame's emitters (owned by the FireSystem) and simulation clock.
    const std::vector<FireEmitter>* emitters = nullptr;
    float deltaTime = 0.0f;
    bool paused = false;
    uint32_t resetCounter = 0;       // bumped to restart every simulation
};
void applyFireQuality(FireSettings& settings, FireQuality quality);

// Starting points for new emitters.
enum class FirePreset : uint32_t { Campfire, Torch, Bonfire, Blaze, Smoke, Count };
const char* firePresetName(FirePreset preset); // also the name on the command line
FireEmitter presetEmitter(FirePreset preset);

// A fresh FireEmitter::id: GPU resources follow the emitter when others are added or removed.
uint32_t newEmitterId();

// Clamps every field to a range the simulation and shaders are safe with (hand-edited files).
void sanitize(FireEmitter& emitter);

// Scene files: one "[emitter]" block per fire, "key = value" lines, '#' comments. Relative paths of
// sequences are resolved against the file's directory.
bool loadEmitters(const std::filesystem::path& file, std::vector<FireEmitter>& out, std::string* error);
bool saveEmitters(const std::filesystem::path& file, const std::vector<FireEmitter>& emitters, std::string* error);

} // namespace fire
