// Surface water: wetting, standing water, runoff, drains and drying on a 2D grid over the scene.
//
// Grid: the scene's XZ bounds divided into square cells (<= 512 x 512). Each cell stores the
// height of the top-most surface rain can reach there (found with one downward ray per cell
// against the collision world): roofs over interiors, the street or the courtyard floor where
// the sky is open. That is the "top" layer; it also gives the renderer its rain occlusion (a
// point well below the top height of its cell is under cover).
//
// Sheltered ground (since 2026-11-15): where the top surface is a cover at least 0.5 m above the
// lowest walkable surface below it (an arcade roof, an awning, a balcony, a hanging banner), the
// cell has a second node for that ground. Sheltered ground is not dry by construction any more:
//   - water flows into it from connected open ground (and out of it) like between open cells
//   - wind-driven rain reaches it up to cover height x wind speed / fall speed from the opening,
//     on the side the wind blows in from; impact spray wets the first ~30 cm under any edge
//   - water falling off a cover's edge lands on the cells below the edge and is recorded as a
//     drip rate there (rendered as drips and impact ripples)
// The first version had only the top layer: everything under a cover stayed dry and the wet/dry
// boundary followed the cover's outline cell by cell.
//
// Per simulated step (fixed 0.1 s of simulated time, 'hydrologyTimeScale' x faster than real time):
//   1. rain       adds depth = intensity (mm/h) * dt to exposed cells (snow adds nothing until melt),
//                 and the wind-driven / splash share of it to sheltered ground
//   2. wetting    porous surfaces absorb the first ~0.4 mm (wetness 0 -> 1) before water stands
//   3. routing    water flows to lower neighbours by the difference in water surface height
//                 (terrain + micro relief + water), a linearised shallow-water / "virtual pipe"
//                 scheme limited so no cell gives more than it has; steep cells shed water fast
//   4. drains     authored drain points remove water within their radius, up to their capacity
//                 (m^3/s); the grid border is an open boundary (water leaving the scene is lost)
//   5. drying     standing water evaporates (faster with sun and wind), then the surface dries
//
// The micro relief - a few millimetres to ~1.5 cm of deterministic noise on flat surfaces - is
// what makes puddles form in irregular patches in real pavement instead of as one even film.
//
// Everything here is CPU only and deterministic; WeatherRenderer uploads the grid as a texture.
#pragma once

#include <glm/glm.hpp>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace weather {

struct DrainPoint {
    enum class Kind : uint32_t { StreetDrain, Gutter, Downspout, Channel, SewerInlet, Count } kind = Kind::StreetDrain;
    glm::vec3 position{0.0f};  // scene units
    float radius = 0.5f;       // metres: catchment of the inlet
    float capacity = 0.004f;   // m^3/s it can swallow (a street gully ~ 4-10 l/s)
    // Runtime (written by the simulation): flow into the drain, m^3/s of simulated time.
    float inflow = 0.0f;
};
const char* drainKindName(DrainPoint::Kind kind);
bool parseDrainKind(const std::string& name, DrainPoint::Kind& kind);

// Text file: one drain per line "<kind> x y z radius_m capacity_l_per_s" (scene units for the
// position); '#' comments. Kinds: street_drain gutter downspout channel sewer_inlet.
bool loadDrains(const std::filesystem::path& file, std::vector<DrainPoint>& out, std::string* error = nullptr);
bool saveDrains(const std::filesystem::path& file, const std::vector<DrainPoint>& drains);

struct HydrologyInputs {
    float rainIntensity = 0.0f;   // mm/h
    float snowIntensity = 0.0f;   // 0..1 (accumulates as snow cover, melts into water when warm)
    float puddleAmount = 1.0f;
    float drainageIntensity = 1.0f;
    float sunIrradiance = 0.0f;   // horizontal, renderer units (drying rate)
    float windSpeed = 0.0f;       // m/s (drying rate)
    float timeScale = 30.0f;      // simulated seconds per real second
    float windX = 0.0f;           // m/s, scene X / Z: direction the wind blows towards (wind-driven
    float windZ = 0.0f;           //   rain under covers)
};

struct HydrologyStats {
    uint32_t width = 0, height = 0;
    float cellSize = 0.0f;           // metres
    uint32_t exposedCells = 0;       // cells rain can reach
    float meanWetness = 0.0f;        // over exposed cells
    float wetArea = 0.0f;            // share of exposed cells with wetness > 0.5
    float puddleArea = 0.0f;         // share of exposed cells with > 1 mm standing water
    float maxDepthMm = 0.0f;
    float totalVolume = 0.0f;        // m^3 standing water
    float rainedVolume = 0.0f;       // m^3 added since the last reset
    float drainedVolume = 0.0f;      // m^3 removed by drains
    float outflowVolume = 0.0f;      // m^3 lost over the border
    float evaporatedVolume = 0.0f;   // m^3
    float drainInflow = 0.0f;        // m^3/s into all drains (current)
    float flowSpeedMax = 0.0f;       // m/s, fastest runoff
    uint32_t shelteredCells = 0;     // cells with ground under a cover
    float shelteredWetArea = 0.0f;   // share of sheltered ground with wetness > 0.5
    float shelteredRainShare = 0.0f; // mean share of the rain reaching sheltered ground (wind, spray)
    float shelteredVolume = 0.0f;    // m^3 standing water on sheltered ground (included in totalVolume)
    float dripRate = 0.0f;           // m^3/s falling off edges (roofs, walls, kerbs > 0.5 m)
    double simulatedSeconds = 0.0;
    double lastStepMs = 0.0;         // CPU time of the last update()
    double buildMs = 0.0;
};

class Hydrology {
public:
    // Height query: top-most surface under (x, z) in scene units: returns false if nothing is
    // there. 'normalY' receives the surface normal's Y component.
    using HeightQuery = std::function<bool(float x, float z, float& y, float& normalY)>;
    // Ground query: up to maxCount up-facing surfaces below the top surface at topY (scene units)
    // and, for each, the height of the surface directly above it (its ceiling: what shelters it);
    // returns how many it found. Optional: without it there is no sheltered layer. Which candidate
    // is the sheltered ground is decided by connectivity (see chooseShelteredGround).
    static constexpr int kMaxGroundCandidates = 4;
    using GroundQuery = std::function<int(float x, float z, float topY, float* heights, float* ceilings, int maxCount)>;

    // Builds the grid over [boundsMin, boundsMax] (scene units). worldScale = scene units per
    // metre. The queries are called once per cell (in parallel: they must be thread-safe).
    // groundLevel: the scene's open ground level (scene units): sheltered ground is found by flooding
    // from open ground near it (-1e30: the lowest exposed top surface).
    void build(const glm::vec3& boundsMin, const glm::vec3& boundsMax, float worldScale, uint32_t maxResolution,
               const HeightQuery& query, const GroundQuery& groundQuery = {}, float groundLevel = -1e30f);
    // Synthetic terrain for tests: heights in metres per cell (y = 0 plane in scene units).
    // 'ground' (optional, metres, NaN = none): the ground under a cover where it is >= 0.5 m below
    // the top height.
    void buildFromHeights(uint32_t width, uint32_t height, float cellSizeMetres, const std::vector<float>& heights,
                          const std::vector<uint8_t>& exposed, const std::vector<float>* ground = nullptr);
    void clear();
    bool valid() const { return m_width > 0; }

    void setDrains(std::vector<DrainPoint> drains);
    std::vector<DrainPoint>& drains() { return m_drains; }
    const std::vector<DrainPoint>& drains() const { return m_drains; }

    // Advances by dt real seconds (several fixed simulation steps).
    void update(float dt, const HydrologyInputs& inputs);
    // Removes all water and wetness.
    void reset();
    // Forces a uniform wetness / water state (developer UI "wetness override").
    void setUniformWetness(float wetness);

    // GPU layout: 2 x width x height texels of 4 x 32 bits (rows 0..height-1 the top layer, rows
    // height..2 height-1 the sheltered ground), per texel: (surface height in scene units as float
    // bits - -1e30 where a cell has no sheltered ground, packHalf2x16(water depth m, drip rate
    // mm/s), packUnorm2x16(wetness, snow cover), packHalf2x16(flow velocity x, z m/s)); NaN-free.
    // Returns the number of nodes whose values were not finite (written as dry instead).
    size_t packTexels(std::vector<float>& out) const;
    static constexpr uint32_t kTexelsPerCell = 2;
    uint64_t version() const { return m_version; }

    uint32_t width() const { return m_width; }
    uint32_t height() const { return m_height; }
    glm::vec2 origin() const { return m_origin; }   // scene units, XZ of cell (0,0)'s corner
    float cellSizeScene() const { return m_cellScene; }
    float worldScale() const { return m_worldScale; }
    const HydrologyStats& stats() const { return m_stats; }

    // Queries (metres / 0..1), scene-unit positions; outside the grid: 0.
    float waterDepthAt(const glm::vec3& p) const;
    float wetnessAt(const glm::vec3& p) const;
    float snowAt(const glm::vec3& p) const;
    float topHeightAt(const glm::vec3& p) const; // scene units; -1e30 outside
    // Whether rain reaches p (p is not more than 'tolerance' scene units below the top surface).
    bool exposedAt(const glm::vec3& p, float tolerance) const;
    // Sheltered ground of the cell containing p (metres / 0..1 / m/s); 0 where there is none.
    bool hasShelteredGround(const glm::vec3& p) const;
    float shelteredWaterAt(const glm::vec3& p) const;
    float shelteredWetnessAt(const glm::vec3& p) const;
    float shelteredRainShareAt(const glm::vec3& p) const; // share of the rain reaching it (last step)
    float dripAt(const glm::vec3& p) const;               // m/s depth rate falling onto the cell's top layer
    // Nearby moving water for audio: summed flow speed * depth within radius (metres).
    float flowNear(const glm::vec3& p, float radiusMetres) const;

private:
    void step(float dt, const HydrologyInputs& inputs);
    int cellIndex(const glm::vec3& p) const;
    void finishBuild();
    void buildLinks();
    void buildShelter();
    void chooseShelteredGround(const std::vector<float>& candidates, const std::vector<float>& ceilings, float groundLevel);
    size_t cellCount() const { return static_cast<size_t>(m_width) * m_height; }

    uint32_t m_width = 0, m_height = 0;
    glm::vec2 m_origin{0.0f};
    float m_cellScene = 1.0f;   // cell size in scene units
    float m_cellMetres = 1.0f;
    float m_worldScale = 1.0f;
    // Nodes: 0..n-1 the top layer of each cell, n..2n-1 its sheltered ground (active where
    // m_hasGround). Per-node arrays have 2n entries.
    std::vector<float> m_terrain;  // metres (surface height / worldScale), incl. micro relief
    std::vector<float> m_topScene; // per cell: top height in scene units, without relief
    std::vector<float> m_groundScene; // per cell: sheltered ground height in scene units (-1e30: none)
    std::vector<uint8_t> m_hasGround; // per cell
    std::vector<float> m_slope;    // per node: 1 - normal.y of the surface
    std::vector<uint8_t> m_exposed; // per cell: the top surface collects rain
    std::vector<int32_t> m_link;   // per node x 4 (+x, -x, +z, -z): neighbouring node, -1 = none
    std::vector<float> m_shelterDistance; // per cell: metres from the sheltered ground to the nearest opening (inf: enclosed)
    std::vector<glm::vec2> m_shelterDirection; // per cell: unit vector towards that opening
    std::vector<float> m_coverHeight; // per cell: metres between the sheltered ground and its ceiling (the cover directly above)
    std::vector<float> m_ceilingScene; // per cell: that ceiling's height in scene units (build only)
    std::vector<float> m_rainShare;   // per cell: share of the rain reaching the sheltered ground (last step)
    std::vector<float> m_water;    // metres
    std::vector<float> m_wetness;  // 0..1
    std::vector<float> m_snow;     // metres water equivalent
    std::vector<glm::vec2> m_velocity; // m/s
    std::vector<float> m_drip;     // per node: m/s depth rate of water falling onto it from an edge
    std::vector<float> m_flux;     // 4 per node: outflow along the links (metres of depth), scratch
    std::vector<float> m_next;
    std::vector<float> m_dripStep; // scratch
    std::vector<DrainPoint> m_drains;
    std::vector<std::vector<uint32_t>> m_drainCells; // node indices
    double m_accumulator = 0.0;
    uint64_t m_version = 0;
    HydrologyStats m_stats;
};

// Runs a Hydrology on its own thread so the simulation never costs render-thread time. The
// render thread submits the frame's inputs (non-blocking) and reads the latest published
// snapshot: packed GPU texels, statistics and drain inflows. Queries read the snapshot too, so
// nothing the worker writes is touched by another thread.
class HydrologyWorker {
public:
    HydrologyWorker();
    ~HydrologyWorker();
    HydrologyWorker(const HydrologyWorker&) = delete;
    HydrologyWorker& operator=(const HydrologyWorker&) = delete;

    // Builds the grid on the worker (the queries must stay valid until built() is true).
    void build(const glm::vec3& boundsMin, const glm::vec3& boundsMax, float worldScale, uint32_t maxResolution,
               Hydrology::HeightQuery query, std::vector<DrainPoint> drains, Hydrology::GroundQuery groundQuery = {},
               float groundLevel = -1e30f);
    void clear();
    bool built() const { return m_built.load(std::memory_order_acquire); }

    void submit(float dt, const HydrologyInputs& inputs);
    void requestReset();
    void requestUniformWetness(float wetness);
    void setDrains(std::vector<DrainPoint> drains);

    struct Snapshot {
        uint64_t version = 0;
        uint32_t width = 0, height = 0;
        glm::vec2 origin{0.0f};
        float cellScene = 1.0f;
        float worldScale = 1.0f;
        std::vector<float> texels;   // Hydrology::packTexels layout
        HydrologyStats stats;
        std::vector<DrainPoint> drains;
    };
    // Copies the snapshot if it is newer than 'version'. Returns whether it copied.
    bool latest(uint64_t version, Snapshot& out) const;
    struct GridInfo {
        uint64_t version = 0;
        uint32_t width = 0, height = 0;
        glm::vec2 origin{0.0f};
        float cellScene = 1.0f;
    };
    GridInfo gridInfo() const;
    // Copies the published texels straight into 'dst' (a mapped staging buffer). False if there is
    // no grid or it does not fit.
    bool copyTexels(void* dst, size_t dstBytes, GridInfo& info) const;
    HydrologyStats stats() const;
    std::vector<DrainPoint> drains() const;
    // Snapshot queries (scene-unit positions).
    float waterDepthAt(const glm::vec3& p) const;
    float wetnessAt(const glm::vec3& p) const;
    bool exposedAt(const glm::vec3& p, float tolerance) const;
    float flowNear(const glm::vec3& p, float radiusMetres) const;

private:
    void run();
    void publish();
    int snapshotCell(const glm::vec3& p) const; // caller holds m_snapshotMutex

    Hydrology m_hydrology;
    std::thread m_thread;
    mutable std::mutex m_mutex;          // pending work
    std::mutex m_workMutex;              // held by the worker while it simulates / builds
    std::condition_variable m_wake;
    bool m_quit = false;
    float m_pendingDt = 0.0f;
    HydrologyInputs m_inputs;
    bool m_resetRequested = false;
    float m_wetnessRequest = -1.0f;
    bool m_drainsChanged = false;
    std::vector<DrainPoint> m_pendingDrains;
    bool m_buildRequested = false;
    glm::vec3 m_buildMin{0.0f}, m_buildMax{0.0f};
    float m_buildScale = 1.0f;
    uint32_t m_buildResolution = 256;
    Hydrology::HeightQuery m_buildQuery;
    Hydrology::GroundQuery m_buildGroundQuery;
    float m_buildGroundLevel = -1e30f;
    std::atomic<bool> m_built{false};
    uint64_t m_generation = 0;           // grids built (folded into the published version)
    uint64_t m_nonFiniteReported = ~0ull; // generation whose non-finite cells were logged
    mutable std::mutex m_snapshotMutex;
    Snapshot m_snapshot;                 // only read or written under m_snapshotMutex
    std::vector<float> m_spareTexels;    // worker only: packing target, exchanged with the snapshot
};

} // namespace weather
