#include "weather/hydrology.h"

#include "core/parallel.h"

#include <glm/gtc/packing.hpp>

#include "core/log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <utility>

namespace weather {

namespace {

constexpr float kStep = 0.5f;               // simulated seconds per fixed step
constexpr float kWettingCapacity = 0.0004f; // metres of water a dry surface absorbs before water stands
constexpr float kFilmRetention = 0.00005f;  // metres held by surface tension: does not flow
constexpr float kSnowPerHour = 0.002f;      // metres water equivalent per hour at snow intensity 1
constexpr float kMinCoverHeight = 0.5f;     // metres: a top surface at least this far above the ground is a cover

float smoothstepF(float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / std::max(e1 - e0, 1e-6f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float hash2(int x, int y) {
    uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return static_cast<float>(h & 0xFFFFFFu) / 16777215.0f;
}

float valueNoise(float x, float y) {
    const int xi = static_cast<int>(std::floor(x));
    const int yi = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(xi);
    const float fy = y - static_cast<float>(yi);
    const float sx = fx * fx * (3.0f - 2.0f * fx);
    const float sy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
    return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy;
}

// Micro relief in metres at a point (metres): pavement irregularities, worn stone, settling.
float microRelief(float xm, float zm) {
    return (valueNoise(xm / 0.7f, zm / 0.7f) - 0.5f) * 0.006f + (valueNoise(xm / 2.6f + 17.0f, zm / 2.6f) - 0.5f) * 0.012f +
           (valueNoise(xm / 9.0f - 5.0f, zm / 9.0f + 3.0f) - 0.5f) * 0.01f;
}

} // namespace

const char* drainKindName(DrainPoint::Kind kind) {
    switch (kind) {
    case DrainPoint::Kind::StreetDrain: return "street_drain";
    case DrainPoint::Kind::Gutter: return "gutter";
    case DrainPoint::Kind::Downspout: return "downspout";
    case DrainPoint::Kind::Channel: return "channel";
    case DrainPoint::Kind::SewerInlet: return "sewer_inlet";
    default: return "unknown";
    }
}

bool parseDrainKind(const std::string& name, DrainPoint::Kind& kind) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(DrainPoint::Kind::Count); ++i) {
        if (name == drainKindName(static_cast<DrainPoint::Kind>(i))) {
            kind = static_cast<DrainPoint::Kind>(i);
            return true;
        }
    }
    return false;
}

bool loadDrains(const std::filesystem::path& file, std::vector<DrainPoint>& out, std::string* error) {
    std::ifstream in(file);
    if (!in) {
        if (error) *error = "cannot open " + file.string();
        return false;
    }
    std::string line;
    int lineNumber = 0;
    while (std::getline(in, line)) {
        ++lineNumber;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream s(line);
        std::string kindName;
        if (!(s >> kindName)) continue;
        DrainPoint d;
        float litres = 4.0f;
        if (!parseDrainKind(kindName, d.kind) || !(s >> d.position.x >> d.position.y >> d.position.z >> d.radius >> litres)) {
            if (error) *error = "line " + std::to_string(lineNumber) + ": expected '<kind> x y z radius_m capacity_l_per_s'";
            return false;
        }
        d.radius = std::max(d.radius, 0.05f);
        d.capacity = std::max(litres, 0.0f) * 0.001f;
        out.push_back(d);
    }
    return true;
}

bool saveDrains(const std::filesystem::path& file, const std::vector<DrainPoint>& drains) {
    std::ofstream out(file);
    if (!out) return false;
    out << "# Were Engine drainage points: <kind> x y z radius_m capacity_l_per_s (scene units for x y z)\n"
           "# kinds: street_drain gutter downspout channel sewer_inlet\n";
    for (const DrainPoint& d : drains)
        out << drainKindName(d.kind) << ' ' << d.position.x << ' ' << d.position.y << ' ' << d.position.z << ' ' << d.radius
            << ' ' << d.capacity * 1000.0f << '\n';
    return static_cast<bool>(out);
}

void Hydrology::clear() {
    *this = Hydrology{};
}

void Hydrology::build(const glm::vec3& boundsMin, const glm::vec3& boundsMax, float worldScale, uint32_t maxResolution,
                      const HeightQuery& query, const GroundQuery& groundQuery, float groundLevel) {
    const auto start = std::chrono::steady_clock::now();
    m_worldScale = worldScale > 0.0f ? worldScale : 1.0f;
    const glm::vec2 extent(boundsMax.x - boundsMin.x, boundsMax.z - boundsMin.z);
    const float longest = std::max(std::max(extent.x, extent.y), 1e-3f);
    // Cells of at least 0.2 m (finer adds cost without visible benefit), at most maxResolution.
    m_cellScene = std::max(longest / static_cast<float>(std::max(maxResolution, 16u)), 0.2f * m_worldScale);
    m_cellMetres = m_cellScene / m_worldScale;
    m_width = std::max(2u, static_cast<uint32_t>(std::ceil(extent.x / m_cellScene)));
    m_height = std::max(2u, static_cast<uint32_t>(std::ceil(extent.y / m_cellScene)));
    m_origin = glm::vec2(boundsMin.x, boundsMin.z);
    const size_t n = cellCount();
    m_terrain.assign(2 * n, 0.0f);
    m_topScene.assign(n, -1e30f);
    m_groundScene.assign(n, -1e30f);
    m_hasGround.assign(n, 0);
    m_slope.assign(2 * n, 0.0f);
    m_exposed.assign(n, 0);
    std::vector<float> candidates(n * kMaxGroundCandidates, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> ceilings(n * kMaxGroundCandidates, std::numeric_limits<float>::quiet_NaN());
    core::parallelFor(m_height, 0, [&](size_t row) {
        for (uint32_t x = 0; x < m_width; ++x) {
            const size_t i = row * m_width + x;
            const float wx = m_origin.x + (static_cast<float>(x) + 0.5f) * m_cellScene;
            const float wz = m_origin.y + (static_cast<float>(row) + 0.5f) * m_cellScene;
            float y = 0.0f, ny = 1.0f;
            if (query(wx, wz, y, ny) && std::isfinite(y) && std::isfinite(ny)) {
                m_topScene[i] = y;
                m_slope[i] = std::clamp(1.0f - std::abs(ny), 0.0f, 1.0f);
                // Only surfaces facing up collect rain; vertical faces at the top are walls.
                m_exposed[i] = ny > 0.25f ? 1 : 0;
                m_terrain[i] = y / m_worldScale;
                if (groundQuery) {
                    float heights[kMaxGroundCandidates], above[kMaxGroundCandidates];
                    const int count = std::min(groundQuery(wx, wz, y, heights, above, kMaxGroundCandidates), kMaxGroundCandidates);
                    for (int k = 0; k < count; ++k)
                        if (std::isfinite(heights[k])) {
                            candidates[i * kMaxGroundCandidates + static_cast<size_t>(k)] = heights[k];
                            ceilings[i * kMaxGroundCandidates + static_cast<size_t>(k)] = std::isfinite(above[k]) ? above[k] : y;
                        }
                }
            } else {
                m_terrain[i] = boundsMin.y / m_worldScale - 10.0f; // a hole: water falls out of the scene
            }
        }
    });
    chooseShelteredGround(candidates, ceilings, groundLevel);
    finishBuild();
    m_stats.buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Which surface below a cover is "the ground" is decided by connectivity, not by depth: flooding
// from open ground near the scene's ground level, a neighbouring cell takes the candidate that
// continues the current height within 0.35 m (kerbs and steps), its top surface if that does (open
// ground), else one of the surfaces below its cover (sheltered ground). Surfaces under floors,
// basements and upper storeys are never reached. (The first version took the LOWEST surface below
// the top: in Sponza that is geometry under the floors, so the arcade ground never connected to the
// courtyard and stayed dry - found with --hydrology-scene.)
void Hydrology::chooseShelteredGround(const std::vector<float>& candidates, const std::vector<float>& ceilings, float groundLevel) {
    const size_t n = cellCount();
    const int w = static_cast<int>(m_width), h = static_cast<int>(m_height);
    if (!(groundLevel > -1e29f)) {
        groundLevel = 1e30f;
        for (size_t i = 0; i < n; ++i)
            if (m_exposed[i]) groundLevel = std::min(groundLevel, m_topScene[i]);
    }
    const float seedBand = 1.0f * m_worldScale, stepTolerance = 0.35f * m_worldScale;
    std::vector<float> chosen(n, std::numeric_limits<float>::quiet_NaN()), chosenCeiling(n, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint32_t> queue;
    for (size_t i = 0; i < n; ++i)
        if (m_exposed[i] && std::abs(m_topScene[i] - groundLevel) <= seedBand) {
            chosen[i] = m_topScene[i];
            queue.push_back(static_cast<uint32_t>(i));
        }
    for (size_t head = 0; head < queue.size(); ++head) {
        const uint32_t i = queue[head];
        const int x = static_cast<int>(i % m_width), z = static_cast<int>(i / m_width);
        const int nx[4] = {x + 1, x - 1, x, x};
        const int nz[4] = {z, z, z + 1, z - 1};
        for (int k = 0; k < 4; ++k) {
            if (nx[k] < 0 || nz[k] < 0 || nx[k] >= w || nz[k] >= h) continue;
            const size_t j = static_cast<size_t>(nz[k]) * w + nx[k];
            if (std::isfinite(chosen[j]) || m_topScene[j] <= -1e29f) continue;
            float best = std::numeric_limits<float>::quiet_NaN(), bestCeiling = best, bestError = stepTolerance;
            if (m_exposed[j] && std::abs(m_topScene[j] - chosen[i]) <= bestError) {
                best = m_topScene[j];
                bestError = std::abs(m_topScene[j] - chosen[i]);
            }
            for (int c = 0; c < kMaxGroundCandidates; ++c) {
                const float y = candidates[j * kMaxGroundCandidates + static_cast<size_t>(c)];
                if (!std::isfinite(y) || m_topScene[j] - y < kMinCoverHeight * m_worldScale) continue;
                const float error = std::abs(y - chosen[i]);
                if (error < bestError) {
                    best = y;
                    bestCeiling = ceilings[j * kMaxGroundCandidates + static_cast<size_t>(c)];
                    bestError = error;
                }
            }
            if (!std::isfinite(best)) continue;
            chosen[j] = best;
            chosenCeiling[j] = bestCeiling;
            queue.push_back(static_cast<uint32_t>(j));
        }
    }
    m_ceilingScene.assign(n, -1e30f);
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(chosen[i]) || m_topScene[i] - chosen[i] < kMinCoverHeight * m_worldScale) continue;
        m_ceilingScene[i] = std::isfinite(chosenCeiling[i]) ? chosenCeiling[i] : m_topScene[i];
        m_groundScene[i] = chosen[i];
        m_hasGround[i] = 1;
        m_terrain[n + i] = chosen[i] / m_worldScale;
        m_slope[n + i] = 0.0f; // floors under covers: treated as level (the micro relief still routes the water)
    }
}

void Hydrology::buildFromHeights(uint32_t width, uint32_t height, float cellSizeMetres, const std::vector<float>& heights,
                                 const std::vector<uint8_t>& exposed, const std::vector<float>* ground) {
    m_worldScale = 1.0f;
    m_width = width;
    m_height = height;
    m_cellMetres = m_cellScene = cellSizeMetres;
    m_origin = glm::vec2(0.0f);
    const size_t n = cellCount();
    m_terrain.assign(2 * n, 0.0f);
    std::copy(heights.begin(), heights.end(), m_terrain.begin());
    m_topScene = heights;
    m_groundScene.assign(n, -1e30f);
    m_hasGround.assign(n, 0);
    m_exposed = exposed;
    m_slope.assign(2 * n, 0.0f);
    std::vector<float> candidates(n * kMaxGroundCandidates, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> ceilings(n * kMaxGroundCandidates, std::numeric_limits<float>::quiet_NaN());
    for (uint32_t z = 0; z < height; ++z)
        for (uint32_t x = 0; x < width; ++x) {
            const size_t i = static_cast<size_t>(z) * width + x;
            const float dx = (heights[z * width + std::min(x + 1, width - 1)] - heights[z * width + (x > 0 ? x - 1 : 0)]) /
                             (2.0f * cellSizeMetres);
            const float dz = (heights[std::min(z + 1, height - 1) * width + x] - heights[(z > 0 ? z - 1 : 0) * width + x]) /
                             (2.0f * cellSizeMetres);
            m_slope[i] = 1.0f - 1.0f / std::sqrt(1.0f + dx * dx + dz * dz);
            if (ground && i < ground->size()) {
                candidates[i * kMaxGroundCandidates] = (*ground)[i];
                ceilings[i * kMaxGroundCandidates] = heights[i]; // the cover is the top surface
            }
        }
    chooseShelteredGround(candidates, ceilings, -1e30f);
    finishBuild();
}

void Hydrology::finishBuild() {
    const size_t n = cellCount();
    // Micro relief on gently sloped surfaces (ramps and roofs shed water anyway), on both layers.
    for (uint32_t z = 0; z < m_height; ++z)
        for (uint32_t x = 0; x < m_width; ++x) {
            const size_t i = static_cast<size_t>(z) * m_width + x;
            const float xm = (m_origin.x / m_worldScale) + (static_cast<float>(x) + 0.5f) * m_cellMetres;
            const float zm = (m_origin.y / m_worldScale) + (static_cast<float>(z) + 0.5f) * m_cellMetres;
            const float relief = microRelief(xm, zm);
            if (m_exposed[i]) m_terrain[i] += relief * std::clamp(1.0f - m_slope[i] * 8.0f, 0.0f, 1.0f);
            if (m_hasGround[i]) m_terrain[n + i] += relief * std::clamp(1.0f - m_slope[n + i] * 8.0f, 0.0f, 1.0f);
        }
    m_water.assign(2 * n, 0.0f);
    m_wetness.assign(2 * n, 0.0f);
    m_snow.assign(2 * n, 0.0f);
    m_velocity.assign(2 * n, glm::vec2(0.0f));
    m_drip.assign(2 * n, 0.0f);
    m_flux.assign(2 * n * 4, 0.0f);
    m_next.assign(2 * n, 0.0f);
    m_dripStep.assign(2 * n, 0.0f);
    m_rainShare.assign(n, 0.0f);
    buildLinks();
    buildShelter();
    m_stats = HydrologyStats{};
    m_stats.width = m_width;
    m_stats.height = m_height;
    m_stats.cellSize = m_cellMetres;
    for (uint8_t e : m_exposed) m_stats.exposedCells += e;
    for (uint8_t g : m_hasGround) m_stats.shelteredCells += g;
    setDrains(m_drains);
    ++m_version;
}

// Links between nodes, per direction (+x, -x, +z, -z). The top layer keeps its own network (roofs
// to roofs, roofs over their edges onto whatever is below, open ground to open ground); open ground
// next to a covered cell connects to the ground under the cover when that is the closer surface;
// sheltered ground connects to sheltered ground and to adjacent open ground.
void Hydrology::buildLinks() {
    const size_t n = cellCount();
    const int w = static_cast<int>(m_width), h = static_cast<int>(m_height);
    m_link.assign(2 * n * 4, -1);
    for (int z = 0; z < h; ++z)
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(z) * w + x;
            const int nx[4] = {x + 1, x - 1, x, x};
            const int nz[4] = {z, z, z + 1, z - 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] < 0 || nz[k] < 0 || nx[k] >= w || nz[k] >= h) continue; // closed border
                const size_t j = static_cast<size_t>(nz[k]) * w + nx[k];
                // Top layer.
                int32_t target = static_cast<int32_t>(j);
                if (!m_hasGround[i] && m_hasGround[j] && m_topScene[i] > -1e29f) {
                    // Open ground beside a cover: whichever of the neighbour's surfaces is closer in height.
                    if (std::abs(m_terrain[n + j] - m_terrain[i]) < std::abs(m_terrain[j] - m_terrain[i]))
                        target = static_cast<int32_t>(n + j);
                }
                m_link[i * 4 + k] = target;
                // Sheltered ground.
                if (m_hasGround[i])
                    m_link[(n + i) * 4 + k] = m_hasGround[j] ? static_cast<int32_t>(n + j) : static_cast<int32_t>(j);
            }
        }
}

// Distance from each sheltered ground cell to the nearest opening (adjacent open ground at about the
// same height), through connected sheltered ground: Dijkstra over the 8-neighbourhood.
void Hydrology::buildShelter() {
    const size_t n = cellCount();
    const int w = static_cast<int>(m_width), h = static_cast<int>(m_height);
    const float inf = std::numeric_limits<float>::infinity();
    m_shelterDistance.assign(n, inf);
    m_shelterDirection.assign(n, glm::vec2(0.0f));
    m_coverHeight.assign(n, 0.0f);
    std::vector<glm::ivec2> source(n, glm::ivec2(-1));
    using Entry = std::pair<float, uint32_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    for (int z = 0; z < h; ++z)
        for (int x = 0; x < w; ++x) {
            const size_t i = static_cast<size_t>(z) * w + x;
            if (!m_hasGround[i]) continue;
            const float ceiling = i < m_ceilingScene.size() && m_ceilingScene[i] > -1e29f ? m_ceilingScene[i] : m_topScene[i];
            m_coverHeight[i] = std::max(ceiling - m_groundScene[i], 0.0f) / m_worldScale;
            for (int dz = -1; dz <= 1; ++dz)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int ox = x + dx, oz = z + dz;
                    if ((dx == 0 && dz == 0) || ox < 0 || oz < 0 || ox >= w || oz >= h) continue;
                    const size_t j = static_cast<size_t>(oz) * w + ox;
                    if (m_hasGround[j] || !m_exposed[j]) continue;
                    // Open ground at about the ground's height (not a roof or a pit next to it).
                    if (std::abs(m_topScene[j] - m_groundScene[i]) > 0.6f * m_worldScale) continue;
                    const float d = 0.5f * m_cellMetres * std::sqrt(static_cast<float>(dx * dx + dz * dz));
                    if (d < m_shelterDistance[i]) {
                        m_shelterDistance[i] = d;
                        source[i] = glm::ivec2(ox, oz);
                    }
                }
            if (std::isfinite(m_shelterDistance[i])) queue.push({m_shelterDistance[i], static_cast<uint32_t>(i)});
        }
    while (!queue.empty()) {
        const auto [d, index] = queue.top();
        queue.pop();
        if (d > m_shelterDistance[index]) continue;
        const int x = static_cast<int>(index % m_width), z = static_cast<int>(index / m_width);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dx = -1; dx <= 1; ++dx) {
                const int ox = x + dx, oz = z + dz;
                if ((dx == 0 && dz == 0) || ox < 0 || oz < 0 || ox >= w || oz >= h) continue;
                const size_t j = static_cast<size_t>(oz) * w + ox;
                if (!m_hasGround[j] || std::abs(m_groundScene[j] - m_groundScene[index]) > 0.3f * m_worldScale) continue;
                const float nd = d + m_cellMetres * std::sqrt(static_cast<float>(dx * dx + dz * dz));
                if (nd < m_shelterDistance[j]) {
                    m_shelterDistance[j] = nd;
                    source[j] = source[index];
                    queue.push({nd, static_cast<uint32_t>(j)});
                }
            }
    }
    for (size_t i = 0; i < n; ++i) {
        if (source[i].x < 0) continue;
        const glm::vec2 cell(static_cast<float>(i % m_width), static_cast<float>(i / m_width));
        const glm::vec2 towards = glm::vec2(source[i]) - cell;
        const float len = glm::length(towards);
        m_shelterDirection[i] = len > 1e-4f ? towards / len : glm::vec2(0.0f);
    }
}

void Hydrology::setDrains(std::vector<DrainPoint> drains) {
    m_drains = std::move(drains);
    m_drainCells.assign(m_drains.size(), {});
    if (!valid()) return;
    const size_t n = cellCount();
    // The node a drain sits on: the cell's top surface, or its sheltered ground if that is closer.
    const auto node = [&](uint32_t cell, float y) -> uint32_t {
        if (m_hasGround[cell] && std::abs(m_groundScene[cell] - y) < std::abs(m_topScene[cell] - y)) return static_cast<uint32_t>(n + cell);
        return cell;
    };
    for (size_t d = 0; d < m_drains.size(); ++d) {
        const DrainPoint& drain = m_drains[d];
        const float radiusScene = drain.radius * m_worldScale;
        const int x0 = static_cast<int>(std::floor((drain.position.x - radiusScene - m_origin.x) / m_cellScene));
        const int x1 = static_cast<int>(std::floor((drain.position.x + radiusScene - m_origin.x) / m_cellScene));
        const int z0 = static_cast<int>(std::floor((drain.position.z - radiusScene - m_origin.y) / m_cellScene));
        const int z1 = static_cast<int>(std::floor((drain.position.z + radiusScene - m_origin.y) / m_cellScene));
        for (int z = std::max(z0, 0); z <= std::min(z1, static_cast<int>(m_height) - 1); ++z)
            for (int x = std::max(x0, 0); x <= std::min(x1, static_cast<int>(m_width) - 1); ++x) {
                const float cx = m_origin.x + (static_cast<float>(x) + 0.5f) * m_cellScene - drain.position.x;
                const float cz = m_origin.y + (static_cast<float>(z) + 0.5f) * m_cellScene - drain.position.z;
                if (cx * cx + cz * cz <= radiusScene * radiusScene + 0.5f * m_cellScene * m_cellScene)
                    m_drainCells[d].push_back(node(static_cast<uint32_t>(z) * m_width + static_cast<uint32_t>(x), drain.position.y));
            }
        // A drain smaller than a cell still owns the cell it sits in.
        if (m_drainCells[d].empty()) {
            const int x = static_cast<int>(std::floor((drain.position.x - m_origin.x) / m_cellScene));
            const int z = static_cast<int>(std::floor((drain.position.z - m_origin.y) / m_cellScene));
            if (x >= 0 && z >= 0 && x < static_cast<int>(m_width) && z < static_cast<int>(m_height))
                m_drainCells[d].push_back(node(static_cast<uint32_t>(z) * m_width + static_cast<uint32_t>(x), drain.position.y));
        }
    }
}

void Hydrology::reset() {
    std::fill(m_water.begin(), m_water.end(), 0.0f);
    std::fill(m_wetness.begin(), m_wetness.end(), 0.0f);
    std::fill(m_snow.begin(), m_snow.end(), 0.0f);
    std::fill(m_velocity.begin(), m_velocity.end(), glm::vec2(0.0f));
    std::fill(m_drip.begin(), m_drip.end(), 0.0f);
    std::fill(m_rainShare.begin(), m_rainShare.end(), 0.0f);
    const auto keep = m_stats;
    m_stats = HydrologyStats{};
    m_stats.width = keep.width;
    m_stats.height = keep.height;
    m_stats.cellSize = keep.cellSize;
    m_stats.exposedCells = keep.exposedCells;
    m_stats.shelteredCells = keep.shelteredCells;
    m_stats.buildMs = keep.buildMs;
    ++m_version;
}

void Hydrology::setUniformWetness(float wetness) {
    wetness = std::clamp(wetness, 0.0f, 1.0f);
    const size_t n = cellCount();
    for (size_t i = 0; i < n; ++i) {
        if (m_exposed[i]) m_wetness[i] = wetness;
        if (m_hasGround[i]) m_wetness[n + i] = wetness;
    }
    ++m_version;
}

void Hydrology::update(float dt, const HydrologyInputs& inputs) {
    if (!valid()) return;
    const auto start = std::chrono::steady_clock::now();
    m_accumulator += static_cast<double>(std::clamp(dt, 0.0f, 0.25f)) * std::clamp(inputs.timeScale, 0.0f, 600.0f);
    // At most 8 steps per call: a hitch never causes a long catch-up stall.
    int steps = 0;
    while (m_accumulator >= kStep && steps < 8) {
        step(kStep, inputs);
        m_accumulator -= kStep;
        ++steps;
    }
    if (m_accumulator > kStep) m_accumulator = 0.0;
    if (steps > 0) {
        ++m_version;
        // Statistics.
        const size_t n = cellCount();
        float wet = 0.0f, wetCells = 0.0f, puddles = 0.0f, maxDepth = 0.0f, volume = 0.0f, vmax = 0.0f;
        float shelteredWet = 0.0f, shelteredShare = 0.0f, shelteredVolume = 0.0f, drip = 0.0f;
        const float area = m_cellMetres * m_cellMetres;
        for (size_t i = 0; i < n; ++i) {
            volume += m_water[i] * area;
            drip += m_drip[i] * area;
            if (m_hasGround[i]) {
                shelteredWet += m_wetness[n + i] > 0.5f ? 1.0f : 0.0f;
                shelteredShare += m_rainShare[i];
                shelteredVolume += m_water[n + i] * area;
                drip += m_drip[n + i] * area;
                maxDepth = std::max(maxDepth, m_water[n + i]);
            }
            if (!m_exposed[i]) continue;
            wet += m_wetness[i];
            wetCells += m_wetness[i] > 0.5f ? 1.0f : 0.0f;
            puddles += m_water[i] > 0.001f ? 1.0f : 0.0f;
            maxDepth = std::max(maxDepth, m_water[i]);
            vmax = std::max(vmax, glm::length(m_velocity[i]));
        }
        const float exposed = std::max(1.0f, static_cast<float>(m_stats.exposedCells));
        const float sheltered = std::max(1.0f, static_cast<float>(m_stats.shelteredCells));
        m_stats.meanWetness = wet / exposed;
        m_stats.wetArea = wetCells / exposed;
        m_stats.puddleArea = puddles / exposed;
        m_stats.maxDepthMm = maxDepth * 1000.0f;
        m_stats.totalVolume = volume + shelteredVolume;
        m_stats.shelteredVolume = shelteredVolume;
        m_stats.shelteredWetArea = shelteredWet / sheltered;
        m_stats.shelteredRainShare = shelteredShare / sheltered;
        m_stats.dripRate = drip;
        m_stats.flowSpeedMax = vmax;
        float inflow = 0.0f;
        for (const DrainPoint& d : m_drains) inflow += d.inflow;
        m_stats.drainInflow = inflow;
    }
    m_stats.lastStepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void Hydrology::step(float dt, const HydrologyInputs& inputs) {
    const size_t n = cellCount();
    const size_t nodes = 2 * n;
    const float area = m_cellMetres * m_cellMetres;
    const float rain = std::max(inputs.rainIntensity, 0.0f) / 1000.0f / 3600.0f * dt; // metres this step
    const float snow = std::clamp(inputs.snowIntensity, 0.0f, 1.0f) * kSnowPerHour / 3600.0f * dt;
    // Potential evaporation (m/s): ~0.5 mm/h in full sun with wind, ~0.05 mm/h at night in calm air.
    const float evaporation = (1.5e-8f + std::max(inputs.sunIrradiance, 0.0f) * 5e-9f + std::max(inputs.windSpeed, 0.0f) * 1.2e-8f) *
                              (rain > 0.0f ? 0.1f : 1.0f);
    // Under cover: no sun, half the wind.
    const float evaporationSheltered = (1.5e-8f + std::max(inputs.windSpeed, 0.0f) * 0.6e-8f) * (rain > 0.0f ? 0.1f : 1.0f);
    const float melt = inputs.snowIntensity <= 0.0f ? (2e-8f + std::max(inputs.sunIrradiance, 0.0f) * 4e-9f) * dt : 0.0f;
    // Wind-driven rain: drops fall at ~6.5 m/s (2-3 mm drops), so a horizontal wind u slants them by
    // u / 6.5 metres per metre of fall: under a cover of height H they reach H u / 6.5 metres in
    // from the opening the wind blows into.
    const glm::vec2 wind(std::isfinite(inputs.windX) ? inputs.windX : 0.0f, std::isfinite(inputs.windZ) ? inputs.windZ : 0.0f);
    const float windSpeed = glm::length(wind);
    const glm::vec2 windDirection = windSpeed > 0.1f ? wind / windSpeed : glm::vec2(0.0f);
    const float slant = std::min(windSpeed / 6.5f, 3.0f);

    const auto wet = [&](size_t node, float water) {
        if (water <= 0.0f) return;
        const float room = (1.0f - m_wetness[node]) * kWettingCapacity;
        const float absorbed = std::min(room, water);
        m_wetness[node] += absorbed / kWettingCapacity;
        m_water[node] += (water - absorbed) * std::max(inputs.puddleAmount, 0.0f);
    };

    // 1-2. Precipitation, wetting, melting.
    float rained = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (m_exposed[i]) {
            m_snow[i] += snow;
            float water = rain;
            if (melt > 0.0f && m_snow[i] > 0.0f) {
                const float m = std::min(m_snow[i], melt);
                m_snow[i] -= m;
                water += m;
            }
            wet(i, water);
            rained += rain;
        }
        if (m_hasGround[i]) {
            float share = 0.0f;
            const float d = m_shelterDistance[i];
            if (std::isfinite(d) && rain > 0.0f) {
                const float facing = std::clamp(glm::dot(windDirection, -m_shelterDirection[i]), 0.0f, 1.0f);
                const float reach = m_coverHeight[i] * slant * facing;
                const float windDriven = reach > 0.01f ? 1.0f - smoothstepF(0.7f * reach, reach + 0.1f, d) : 0.0f;
                const float spray = 0.2f * std::exp(-d / 0.3f); // impact spray from the open ground beside it
                share = std::clamp(std::max(windDriven, spray), 0.0f, 1.0f);
            }
            m_rainShare[i] = share;
            wet(n + i, rain * share);
            rained += rain * share;
        }
    }
    m_stats.rainedVolume += rained * area;

    // 3. Routing: outflow along the links by water surface difference.
    for (size_t a = 0; a < nodes; ++a) {
        float* f = &m_flux[a * 4];
        f[0] = f[1] = f[2] = f[3] = 0.0f;
        if (a >= n && !m_hasGround[a - n]) continue;
        const float mobile = m_water[a] - kFilmRetention;
        if (mobile <= 0.0f) continue;
        const float surface = m_terrain[a] + m_water[a];
        // Flow speed scale: gravity wave speed of the film plus slope.
        const float speed = 0.25f + 6.0f * m_slope[a] + std::sqrt(9.81f * m_water[a]);
        const float rate = std::min(0.24f, dt * speed / m_cellMetres);
        float total = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t b = m_link[a * 4 + k];
            float drop = 0.0f;
            if (b >= 0) {
                drop = surface - (m_terrain[static_cast<size_t>(b)] + m_water[static_cast<size_t>(b)]);
                // A large drop is an edge (kerb, roof edge): the water falls freely.
                drop = std::min(std::max(drop, 0.0f), std::max(mobile, 0.02f));
            }
            f[k] = drop * rate;
            total += f[k];
        }
        if (total > mobile) {
            const float s = mobile / total;
            for (int k = 0; k < 4; ++k) f[k] *= s;
        }
    }
    // Apply fluxes (depths in metres transferred between equal-area cells).
    for (size_t a = 0; a < nodes; ++a) {
        m_next[a] = m_water[a] - (m_flux[a * 4] + m_flux[a * 4 + 1] + m_flux[a * 4 + 2] + m_flux[a * 4 + 3]);
        m_dripStep[a] = 0.0f;
    }
    for (size_t a = 0; a < nodes; ++a) {
        const float* f = &m_flux[a * 4];
        for (int k = 0; k < 4; ++k) {
            if (f[k] <= 0.0f) continue;
            const size_t b = static_cast<size_t>(m_link[a * 4 + k]);
            m_next[b] += f[k];
            // Water leaving over an edge more than 0.5 m high falls: it drips where it lands.
            if (m_terrain[a] - m_terrain[b] > 0.5f) m_dripStep[b] += f[k];
        }
        // Velocity (for rendering the flow and for audio): net flux / depth / time.
        const float depth = std::max(m_water[a], 1e-4f);
        const glm::vec2 net(f[0] - f[1], f[2] - f[3]);
        const glm::vec2 v = net * (m_cellMetres / (depth * dt));
        const float speed = glm::length(v);
        const glm::vec2 clamped = speed > 3.0f ? v * (3.0f / speed) : v;
        m_velocity[a] = m_velocity[a] * 0.7f + clamped * 0.3f;
    }
    m_water.swap(m_next);
    for (size_t a = 0; a < nodes; ++a) m_drip[a] = m_drip[a] * 0.8f + (m_dripStep[a] / dt) * 0.2f;
    // Holes (no surface below) lose their water: it left the modelled surface.
    float outflow = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (m_topScene[i] <= -1e29f && m_water[i] > 0.0f) {
            outflow += m_water[i] * area;
            m_water[i] = 0.0f;
        }
    }
    m_stats.outflowVolume += outflow;

    // 4. Drains.
    const float drainScale = std::max(inputs.drainageIntensity, 0.0f);
    for (size_t d = 0; d < m_drains.size(); ++d) {
        DrainPoint& drain = m_drains[d];
        float capacity = drain.capacity * drainScale * dt; // m^3 this step
        float taken = 0.0f;
        for (uint32_t i : m_drainCells[d]) {
            if (capacity <= 0.0f) break;
            const float available = std::max(m_water[i] - kFilmRetention * 0.5f, 0.0f) * area;
            const float take = std::min(available, capacity);
            m_water[i] -= take / area;
            capacity -= take;
            taken += take;
        }
        drain.inflow = drain.inflow * 0.8f + (taken / dt) * 0.2f;
        m_stats.drainedVolume += taken;
    }

    // 5. Evaporation and drying.
    float evaporated = 0.0f;
    for (size_t a = 0; a < nodes; ++a) {
        if (a >= n && !m_hasGround[a - n]) continue;
        const float e = (a < n ? evaporation : evaporationSheltered) * dt;
        const bool wetting = a < n ? rain > 0.0f : rain * m_rainShare[a - n] > 0.0f;
        if (m_water[a] > 0.0f) {
            const float take = std::min(m_water[a], e);
            m_water[a] -= take;
            evaporated += take * area;
        } else if (m_wetness[a] > 0.0f && !wetting) {
            m_wetness[a] = std::max(0.0f, m_wetness[a] - e / kWettingCapacity);
        }
        if (m_water[a] > 0.0f) m_wetness[a] = 1.0f; // standing water keeps the surface saturated
    }
    m_stats.evaporatedVolume += evaporated;
    m_stats.simulatedSeconds += dt;
}

size_t Hydrology::packTexels(std::vector<float>& out) const {
    const size_t n = cellCount();
    out.resize(n * kTexelsPerCell * 4);
    uint32_t* bits = reinterpret_cast<uint32_t*>(out.data());
    // The shaders turn these values into surface normals and from there into ray directions: a
    // NaN or infinity must never reach the GPU. Non-finite nodes are written as dry and still
    // and counted (HydrologyWorker::publish reports them: they would be a simulation bug).
    size_t nonFinite = 0;
    for (size_t a = 0; a < 2 * n; ++a) {
        const bool sheltered = a >= n;
        const size_t cell = sheltered ? a - n : a;
        const bool active = !sheltered || m_hasGround[cell];
        const float height = sheltered ? (active ? m_groundScene[cell] : -1e30f) : m_topScene[cell];
        float water = active ? m_water[a] : 0.0f;
        float wetness = active ? m_wetness[a] : 0.0f;
        float snow = active ? m_snow[a] : 0.0f;
        float drip = active ? m_drip[a] : 0.0f;
        glm::vec2 velocity = active ? m_velocity[a] : glm::vec2(0.0f);
        if (!std::isfinite(water) || !std::isfinite(wetness) || !std::isfinite(snow) || !std::isfinite(drip) || !std::isfinite(velocity.x) ||
            !std::isfinite(velocity.y)) {
            ++nonFinite;
            water = 0.0f;
            wetness = std::isfinite(wetness) ? wetness : 0.0f;
            snow = 0.0f;
            drip = 0.0f;
            velocity = glm::vec2(0.0f);
        }
        water = std::clamp(water, 0.0f, 100.0f);
        const float dripMmPerSecond = std::clamp(drip * 1000.0f, 0.0f, 1000.0f);
        velocity = glm::clamp(velocity, glm::vec2(-8.0f), glm::vec2(8.0f));
        std::memcpy(&bits[a * 4 + 0], &height, 4);
        bits[a * 4 + 1] = glm::packHalf2x16(glm::vec2(water, dripMmPerSecond));
        const float snowCover = std::clamp(snow / 0.004f, 0.0f, 1.0f); // ~4 mm w.e. covers a surface
        bits[a * 4 + 2] = glm::packUnorm2x16(glm::vec2(std::clamp(wetness, 0.0f, 1.0f), snowCover));
        bits[a * 4 + 3] = glm::packHalf2x16(velocity);
    }
    return nonFinite;
}

int Hydrology::cellIndex(const glm::vec3& p) const {
    if (!valid()) return -1;
    const int x = static_cast<int>(std::floor((p.x - m_origin.x) / m_cellScene));
    const int z = static_cast<int>(std::floor((p.z - m_origin.y) / m_cellScene));
    if (x < 0 || z < 0 || x >= static_cast<int>(m_width) || z >= static_cast<int>(m_height)) return -1;
    return z * static_cast<int>(m_width) + x;
}

float Hydrology::waterDepthAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 ? 0.0f : m_water[static_cast<size_t>(i)];
}
float Hydrology::wetnessAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 ? 0.0f : m_wetness[static_cast<size_t>(i)];
}
float Hydrology::snowAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 ? 0.0f : m_snow[static_cast<size_t>(i)];
}
float Hydrology::topHeightAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 ? -1e30f : m_topScene[static_cast<size_t>(i)];
}
bool Hydrology::exposedAt(const glm::vec3& p, float tolerance) const {
    const int i = cellIndex(p);
    if (i < 0) return true; // outside the modelled area: open sky
    return p.y >= m_topScene[static_cast<size_t>(i)] - tolerance;
}
bool Hydrology::hasShelteredGround(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i >= 0 && m_hasGround[static_cast<size_t>(i)] != 0;
}
float Hydrology::shelteredWaterAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 || !m_hasGround[static_cast<size_t>(i)] ? 0.0f : m_water[cellCount() + static_cast<size_t>(i)];
}
float Hydrology::shelteredWetnessAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 || !m_hasGround[static_cast<size_t>(i)] ? 0.0f : m_wetness[cellCount() + static_cast<size_t>(i)];
}
float Hydrology::shelteredRainShareAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 || !m_hasGround[static_cast<size_t>(i)] ? 0.0f : m_rainShare[static_cast<size_t>(i)];
}
float Hydrology::dripAt(const glm::vec3& p) const {
    const int i = cellIndex(p);
    return i < 0 ? 0.0f : m_drip[static_cast<size_t>(i)];
}

float Hydrology::flowNear(const glm::vec3& p, float radiusMetres) const {
    if (!valid()) return 0.0f;
    const int r = std::max(1, static_cast<int>(radiusMetres / m_cellMetres));
    const int cx = static_cast<int>(std::floor((p.x - m_origin.x) / m_cellScene));
    const int cz = static_cast<int>(std::floor((p.z - m_origin.y) / m_cellScene));
    // Sparse sampling (at most ~15 x 15 cells) keeps this cheap enough for every audio update.
    const int stride = std::max(1, r / 7);
    float sum = 0.0f;
    for (int z = cz - r; z <= cz + r; z += stride)
        for (int x = cx - r; x <= cx + r; x += stride) {
            if (x < 0 || z < 0 || x >= static_cast<int>(m_width) || z >= static_cast<int>(m_height)) continue;
            const size_t i = static_cast<size_t>(z) * m_width + x;
            sum += glm::length(m_velocity[i]) * m_water[i] * static_cast<float>(stride * stride);
        }
    return sum * m_cellMetres; // m^3/s-like discharge measure
}

// ---------------------------------------------------------------------------------------------
// HydrologyWorker
// ---------------------------------------------------------------------------------------------

HydrologyWorker::HydrologyWorker() { m_thread = std::thread([this] { run(); }); }

HydrologyWorker::~HydrologyWorker() {
    {
        std::lock_guard lock(m_mutex);
        m_quit = true;
    }
    m_wake.notify_all();
    if (m_thread.joinable()) m_thread.join();
}

void HydrologyWorker::build(const glm::vec3& boundsMin, const glm::vec3& boundsMax, float worldScale, uint32_t maxResolution,
                            Hydrology::HeightQuery query, std::vector<DrainPoint> drains, Hydrology::GroundQuery groundQuery,
                            float groundLevel) {
    {
        std::lock_guard lock(m_mutex);
        m_buildRequested = true;
        m_buildMin = boundsMin;
        m_buildMax = boundsMax;
        m_buildScale = worldScale;
        m_buildResolution = maxResolution;
        m_buildQuery = std::move(query);
        m_buildGroundQuery = std::move(groundQuery);
        m_buildGroundLevel = groundLevel;
        m_pendingDrains = std::move(drains);
        m_drainsChanged = true;
        m_pendingDt = 0.0f;
        m_built.store(false, std::memory_order_release);
    }
    m_wake.notify_all();
}

void HydrologyWorker::clear() {
    {
        std::lock_guard lock(m_mutex);
        m_buildRequested = false;
        m_buildQuery = nullptr;
        m_buildGroundQuery = nullptr;
    }
    // Waits for in-flight work (a build may be using the query), then drops the grid.
    std::lock_guard work(m_workMutex);
    m_hydrology.clear();
    std::lock_guard snap(m_snapshotMutex);
    m_built.store(false, std::memory_order_release);
    m_snapshot = Snapshot{};
}

void HydrologyWorker::submit(float dt, const HydrologyInputs& inputs) {
    {
        std::lock_guard lock(m_mutex);
        m_pendingDt = std::min(m_pendingDt + dt, 0.5f);
        m_inputs = inputs;
    }
    m_wake.notify_one();
}

void HydrologyWorker::requestReset() {
    std::lock_guard lock(m_mutex);
    m_resetRequested = true;
}

void HydrologyWorker::requestUniformWetness(float wetness) {
    std::lock_guard lock(m_mutex);
    m_wetnessRequest = wetness;
}

void HydrologyWorker::setDrains(std::vector<DrainPoint> drains) {
    std::lock_guard lock(m_mutex);
    m_pendingDrains = std::move(drains);
    m_drainsChanged = true;
}

void HydrologyWorker::run() {
    for (;;) {
        float dt = 0.0f;
        HydrologyInputs inputs;
        bool reset = false, rebuild = false, drainsChanged = false;
        float wetness = -1.0f;
        std::vector<DrainPoint> drains;
        glm::vec3 bmin, bmax;
        float scale = 1.0f;
        uint32_t resolution = 256;
        Hydrology::HeightQuery query;
        Hydrology::GroundQuery groundQuery;
        float groundLevel = -1e30f;
        {
            std::unique_lock lock(m_mutex);
            m_wake.wait(lock, [&] {
                return m_quit || m_buildRequested || m_pendingDt > 0.0f || m_resetRequested || m_wetnessRequest >= 0.0f || m_drainsChanged;
            });
            if (m_quit) return;
            dt = m_pendingDt;
            m_pendingDt = 0.0f;
            inputs = m_inputs;
            reset = std::exchange(m_resetRequested, false);
            wetness = std::exchange(m_wetnessRequest, -1.0f);
            if (m_buildRequested) {
                rebuild = true;
                m_buildRequested = false;
                bmin = m_buildMin;
                bmax = m_buildMax;
                scale = m_buildScale;
                resolution = m_buildResolution;
                query = m_buildQuery;
                groundQuery = m_buildGroundQuery;
                groundLevel = m_buildGroundLevel;
            }
            if (m_drainsChanged) {
                drainsChanged = true;
                m_drainsChanged = false;
                drains = m_pendingDrains;
            }
        }
        std::lock_guard work(m_workMutex);
        if (rebuild && query) {
            ++m_generation;
            m_hydrology.clear();
            m_hydrology.build(bmin, bmax, scale, resolution, query, groundQuery, groundLevel);
        }
        if (drainsChanged) m_hydrology.setDrains(drains);
        if (!m_hydrology.valid()) continue;
        if (reset) m_hydrology.reset();
        if (wetness >= 0.0f) m_hydrology.setUniformWetness(wetness);
        if (dt > 0.0f) m_hydrology.update(dt, inputs);
        publish();
        if (rebuild) m_built.store(true, std::memory_order_release);
    }
}

void HydrologyWorker::publish() {
    Snapshot next;
    // A new grid restarts the simulation's counter: the generation keeps versions unique.
    next.version = m_hydrology.version() + (m_generation << 40);
    {
        std::lock_guard snap(m_snapshotMutex);
        if (m_snapshot.version == next.version && m_snapshot.width == m_hydrology.width()) return;
    }
    // The published snapshot is never touched outside its mutex: an earlier version borrowed its
    // texel array here "to reuse the allocation", which left a snapshot with a size but no texels
    // for the duration of the packing - readers on the main thread (waterDepthAt for the audio)
    // then read through a null pointer (four crashes on 2026-11-14). The worker packs into its
    // own spare array instead and the two are exchanged under the lock.
    next.texels.swap(m_spareTexels);
    next.width = m_hydrology.width();
    next.height = m_hydrology.height();
    next.origin = m_hydrology.origin();
    next.cellScene = m_hydrology.cellSizeScene();
    next.worldScale = m_hydrology.worldScale();
    const size_t nonFinite = m_hydrology.packTexels(next.texels);
    if (nonFinite > 0 && m_nonFiniteReported != m_generation) {
        m_nonFiniteReported = m_generation;
        LOG_ERROR("weather", "Hydrology: {} cells held non-finite water / wetness / flow values; they were published as dry "
                  "(simulation bug - please report). Reported once per grid.", nonFinite);
    }
    next.stats = m_hydrology.stats();
    next.drains = m_hydrology.drains();
    std::lock_guard snap(m_snapshotMutex);
    std::swap(m_snapshot, next);
    m_spareTexels.swap(next.texels); // the previous snapshot's array is the next spare
}

bool HydrologyWorker::latest(uint64_t version, Snapshot& out) const {
    std::lock_guard snap(m_snapshotMutex);
    if (m_snapshot.version == version || m_snapshot.width == 0) return false;
    out = m_snapshot;
    return true;
}

HydrologyWorker::GridInfo HydrologyWorker::gridInfo() const {
    std::lock_guard snap(m_snapshotMutex);
    GridInfo info;
    info.version = m_snapshot.version;
    info.width = m_snapshot.width;
    info.height = m_snapshot.height;
    info.origin = m_snapshot.origin;
    info.cellScene = m_snapshot.cellScene;
    return info;
}

bool HydrologyWorker::copyTexels(void* dst, size_t dstBytes, GridInfo& info) const {
    std::lock_guard snap(m_snapshotMutex);
    const size_t bytes = m_snapshot.texels.size() * sizeof(float);
    if (m_snapshot.width == 0 || bytes == 0 || bytes > dstBytes || !dst) return false;
    if (bytes != static_cast<size_t>(m_snapshot.width) * m_snapshot.height * 16 * Hydrology::kTexelsPerCell) return false;
    std::memcpy(dst, m_snapshot.texels.data(), bytes);
    info.version = m_snapshot.version;
    info.width = m_snapshot.width;
    info.height = m_snapshot.height;
    info.origin = m_snapshot.origin;
    info.cellScene = m_snapshot.cellScene;
    return true;
}

HydrologyStats HydrologyWorker::stats() const {
    std::lock_guard snap(m_snapshotMutex);
    return m_snapshot.stats;
}

std::vector<DrainPoint> HydrologyWorker::drains() const {
    std::lock_guard snap(m_snapshotMutex);
    return m_snapshot.drains;
}

int HydrologyWorker::snapshotCell(const glm::vec3& p) const {
    const Snapshot& s = m_snapshot;
    // Size and texel array must agree (defence in depth: never index a short array).
    if (s.width == 0 || s.texels.size() < static_cast<size_t>(s.width) * s.height * 4 * Hydrology::kTexelsPerCell) return -1;
    if (!(s.cellScene > 0.0f) || !std::isfinite(p.x) || !std::isfinite(p.z)) return -1;
    const int x = static_cast<int>(std::floor((p.x - s.origin.x) / s.cellScene));
    const int z = static_cast<int>(std::floor((p.z - s.origin.y) / s.cellScene));
    if (x < 0 || z < 0 || x >= static_cast<int>(s.width) || z >= static_cast<int>(s.height)) return -1;
    return z * static_cast<int>(s.width) + x;
}

float HydrologyWorker::waterDepthAt(const glm::vec3& p) const {
    std::lock_guard snap(m_snapshotMutex);
    const int i = snapshotCell(p);
    if (i < 0) return 0.0f;
    uint32_t bits; // packHalf2x16(water, drip)
    std::memcpy(&bits, &m_snapshot.texels[static_cast<size_t>(i) * 4 + 1], 4);
    return glm::unpackHalf2x16(bits).x;
}

float HydrologyWorker::wetnessAt(const glm::vec3& p) const {
    std::lock_guard snap(m_snapshotMutex);
    const int i = snapshotCell(p);
    if (i < 0) return 0.0f;
    uint32_t bits;
    std::memcpy(&bits, &m_snapshot.texels[static_cast<size_t>(i) * 4 + 2], 4);
    return glm::unpackUnorm2x16(bits).x;
}

bool HydrologyWorker::exposedAt(const glm::vec3& p, float tolerance) const {
    std::lock_guard snap(m_snapshotMutex);
    const int i = snapshotCell(p);
    if (i < 0) return true;
    float top;
    std::memcpy(&top, &m_snapshot.texels[static_cast<size_t>(i) * 4], 4);
    return p.y >= top - tolerance;
}

float HydrologyWorker::flowNear(const glm::vec3& p, float radiusMetres) const {
    std::lock_guard snap(m_snapshotMutex);
    const Snapshot& s = m_snapshot;
    if (s.width == 0 || s.texels.size() < static_cast<size_t>(s.width) * s.height * 4 * Hydrology::kTexelsPerCell) return 0.0f;
    if (!(s.cellScene > 0.0f) || !(s.worldScale > 0.0f) || !std::isfinite(p.x) || !std::isfinite(p.z)) return 0.0f;
    const float cellMetres = s.cellScene / s.worldScale;
    const int r = std::max(1, static_cast<int>(radiusMetres / cellMetres));
    const int cx = static_cast<int>(std::floor((p.x - s.origin.x) / s.cellScene));
    const int cz = static_cast<int>(std::floor((p.z - s.origin.y) / s.cellScene));
    const int stride = std::max(1, r / 7);
    float sum = 0.0f;
    for (int z = cz - r; z <= cz + r; z += stride)
        for (int x = cx - r; x <= cx + r; x += stride) {
            if (x < 0 || z < 0 || x >= static_cast<int>(s.width) || z >= static_cast<int>(s.height)) continue;
            const size_t i = (static_cast<size_t>(z) * s.width + x) * 4;
            uint32_t waterBits, flow;
            std::memcpy(&waterBits, &s.texels[i + 1], 4);
            std::memcpy(&flow, &s.texels[i + 3], 4);
            sum += glm::length(glm::unpackHalf2x16(flow)) * glm::unpackHalf2x16(waterBits).x * static_cast<float>(stride * stride);
        }
    return sum * cellMetres;
}

} // namespace weather
