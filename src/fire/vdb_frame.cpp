#include "fire/vdb_frame.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <format>
#include <mutex>

#if WERE_HAS_OPENVDB
#if defined(_MSC_VER)
#pragma warning(push, 0)
#pragma warning(disable : 4702)
#endif
#include <openvdb/openvdb.h>
#include <openvdb/tools/GridTransformer.h>
#include <openvdb/tools/Interpolation.h>
#include <openvdb/tools/Prune.h>

#define NANOVDB_USE_OPENVDB
#include <nanovdb/NanoVDB.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/CreateNanoGrid.h>
#include <nanovdb/tools/NanoToOpenVDB.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif

namespace fire {

namespace {

std::string lower(std::string text) {
    for (char& c : text) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return text;
}

// Splits "fire_0042" into ("fire_", 42); names without a trailing number get -1.
std::pair<std::string, long long> frameKey(const std::filesystem::path& file) {
    const std::u8string u8 = file.stem().u8string();
    std::string stem(reinterpret_cast<const char*>(u8.data()), u8.size());
    size_t digits = stem.size();
    while (digits > 0 && std::isdigit(static_cast<unsigned char>(stem[digits - 1]))) --digits;
    if (digits == stem.size() || stem.size() - digits > 15) return {stem, -1};
    return {stem.substr(0, digits), std::stoll(stem.substr(digits))};
}

} // namespace

std::vector<std::filesystem::path> listVdbFrames(const std::filesystem::path& path) {
    std::vector<std::filesystem::path> frames;
    std::error_code ec;
    const auto isVolume = [](const std::filesystem::path& p) {
        const std::string extension = lower(p.extension().string());
        return extension == ".vdb" || extension == ".nvdb";
    };
    if (std::filesystem::is_regular_file(path, ec)) {
        if (isVolume(path)) frames.push_back(path);
        return frames;
    }
    for (std::filesystem::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fileError;
        if (it->is_regular_file(fileError) && isVolume(it->path())) frames.push_back(it->path());
    }
    std::sort(frames.begin(), frames.end(), [](const auto& a, const auto& b) { return frameKey(a) < frameKey(b); });
    return frames;
}

#if !WERE_HAS_OPENVDB

bool vdbSupported() { return false; }
bool loadVdbFrame(const std::filesystem::path&, const FireEmitter&, VdbFrame&, std::string& error) {
    error = "this build has no OpenVDB support (configure with the openvdb package)";
    return false;
}
bool writeVdbFrame(const std::filesystem::path&, const glm::ivec3&, float, const glm::vec3&, const std::vector<glm::vec3>&, float,
                   std::string& error) {
    error = "this build has no OpenVDB support (configure with the openvdb package)";
    return false;
}

#else

namespace {

// Larger frames are refused: they could not be streamed within any sensible memory budget.
constexpr uint64_t kMaxActiveVoxels = 48'000'000;

void initOpenVdb() {
    static std::once_flag once;
    std::call_once(once, [] { openvdb::initialize(); });
}

std::string fileName(const std::filesystem::path& path) {
#ifdef _WIN32
    // OpenVDB opens narrow names; the 8.3-safe ANSI conversion fails for names outside the code page,
    // which is reported like any other unreadable file.
    return path.string();
#else
    return path.native();
#endif
}

using FloatGrids = std::vector<openvdb::FloatGrid::Ptr>;

FloatGrids readOpenVdb(const std::filesystem::path& file) {
    FloatGrids grids;
    openvdb::io::File vdb(fileName(file));
    vdb.open(false); // no delayed loading: the file is read here, on the streaming thread
    for (auto name = vdb.beginName(); name != vdb.endName(); ++name) {
        // Metadata first: velocity and other non-float grids are never read from disk.
        const openvdb::GridBase::Ptr info = vdb.readGridMetadata(name.gridName());
        if (!info || !info->isType<openvdb::FloatGrid>()) continue;
        auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(vdb.readGrid(name.gridName()));
        if (grid) {
            grid->setName(name.gridName());
            grids.push_back(grid);
        }
    }
    vdb.close();
    return grids;
}

FloatGrids readNanoVdb(const std::filesystem::path& file) {
    FloatGrids grids;
    auto handles = nanovdb::io::readGrids(fileName(file));
    for (auto& handle : handles) {
        const nanovdb::NanoGrid<float>* nano = handle.grid<float>();
        if (!nano) continue;
        auto grid = openvdb::gridPtrCast<openvdb::FloatGrid>(nanovdb::tools::nanoToOpenVDB(*nano));
        if (grid) {
            grid->setName(nano->gridName());
            grids.push_back(grid);
        }
    }
    return grids;
}

// A grid by explicit name, else by the first match of the usual names (exact, then as a prefix:
// Mantaflow writes 'density_noise', Houdini 'density').
openvdb::FloatGrid::Ptr findGrid(const FloatGrids& grids, const std::string& wanted, std::initializer_list<const char*> names) {
    if (!wanted.empty()) {
        for (const auto& grid : grids)
            if (grid->getName() == wanted) return grid;
        return nullptr;
    }
    for (const char* name : names)
        for (const auto& grid : grids)
            if (lower(grid->getName()) == name) return grid;
    for (const char* name : names)
        for (const auto& grid : grids)
            if (lower(grid->getName()).rfind(name, 0) == 0) return grid;
    return nullptr;
}

} // namespace

bool vdbSupported() { return true; }

bool loadVdbFrame(const std::filesystem::path& file, const FireEmitter& emitter, VdbFrame& out, std::string& error) {
    try {
        initOpenVdb();
        const FloatGrids grids = lower(file.extension().string()) == ".nvdb" ? readNanoVdb(file) : readOpenVdb(file);
        openvdb::FloatGrid::Ptr density = findGrid(grids, emitter.densityGrid, {"density", "smoke", "soot"});
        openvdb::FloatGrid::Ptr temperature = findGrid(grids, emitter.temperatureGrid, {"temperature", "heat"});
        openvdb::FloatGrid::Ptr flame = findGrid(grids, emitter.flameGrid, {"flame", "flames", "burn", "fire", "fuel"});
        if (!density && !flame && !temperature) {
            error = "no density, temperature or flame grid (float) in the file";
            return false;
        }
        for (const auto& grid : {density, temperature, flame})
            if (grid && !grid->transform().isLinear()) {
                error = std::format("grid '{}' has a non-linear (frustum) transform", grid->getName());
                return false;
            }

        // --- one common voxel grid: the finest of the three ----------------------------------------
        openvdb::FloatGrid::Ptr reference;
        for (const auto& grid : {density, flame, temperature})
            if (grid && !grid->empty() && (!reference || grid->voxelSize()[0] < 0.999 * reference->voxelSize()[0])) reference = grid;
        if (!reference) {
            error = "the frame is empty";
            return false;
        }
        const auto match = [&](openvdb::FloatGrid::Ptr& grid) {
            if (!grid || grid->transform() == reference->transform()) return;
            openvdb::FloatGrid::Ptr resampled = openvdb::FloatGrid::create(grid->background());
            resampled->setTransform(reference->transform().copy());
            openvdb::tools::resampleToMatch<openvdb::tools::BoxSampler>(*grid, *resampled);
            grid = resampled;
        };
        match(density);
        match(temperature);
        match(flame);

        // Temperature units: a field that exceeds 400 anywhere is in kelvin already.
        float temperatureMax = 0.0f;
        if (temperature)
            for (auto it = temperature->cbeginValueOn(); it; ++it) temperatureMax = std::max(temperatureMax, *it);
        const bool kelvin = temperatureMax > 400.0f;
        const auto toKelvin = [&](float v) {
            return kelvin ? std::max(v, emitter.ambientTemperature) : emitter.ambientTemperature + std::max(v, 0.0f) * emitter.temperatureRange;
        };

        // --- merge ------------------------------------------------------------------------------------
        openvdb::MaskTree mask(false);
        for (const auto& grid : {density, flame, temperature})
            if (grid) {
                openvdb::MaskTree topology(grid->tree(), false, true, openvdb::TopologyCopy());
                mask.topologyUnion(topology);
            }
        if (mask.activeVoxelCount() > kMaxActiveVoxels) {
            error = std::format("{} active voxels (the limit is {})", mask.activeVoxelCount(), kMaxActiveVoxels);
            return false;
        }
        mask.voxelizeActiveTiles();

        const openvdb::Vec3s background(0.0f, emitter.ambientTemperature, 0.0f);
        openvdb::Vec3SGrid::Ptr merged = openvdb::Vec3SGrid::create(background);
        merged->setTransform(reference->transform().copy());
        merged->tree().topologyUnion(mask);

        VdbFrame frame;
        const auto accessorOf = [](const openvdb::FloatGrid::Ptr& g) { return g ? std::make_unique<openvdb::FloatGrid::ConstAccessor>(g->getConstAccessor()) : nullptr; };
        const auto d = accessorOf(density), t = accessorOf(temperature), f = accessorOf(flame);
        for (auto leaf = merged->tree().beginLeaf(); leaf; ++leaf) {
            for (auto it = leaf->beginValueOn(); it; ++it) {
                const openvdb::Coord c = it.getCoord();
                const auto finite = [](float v) { return std::isfinite(v) ? v : 0.0f; };
                float smoke = d ? std::max(finite(d->getValue(c)), 0.0f) : 0.0f;
                float flames = f ? std::clamp(finite(f->getValue(c)), 0.0f, 16.0f) : 0.0f;
                float heat = t ? toKelvin(finite(t->getValue(c))) : emitter.ambientTemperature;
                // Files without a temperature grid: flames burn between 1150 and 1850 K; without a
                // flame grid: gas hot enough to glow carries luminous soot.
                if (!t && f) heat += (1150.0f + 700.0f * std::min(flames, 1.0f) - heat) * std::min(flames * 8.0f, 1.0f);
                if (!f && t) flames = std::clamp((heat - 850.0f) / 700.0f, 0.0f, 1.0f);
                heat = std::min(heat, 6000.0f);
                if (smoke < 1e-4f && flames < 1e-4f && heat < emitter.ambientTemperature + 20.0f) {
                    it.setValue(background);
                    leaf->setValueOff(it.pos());
                    continue;
                }
                it.setValue(openvdb::Vec3s(smoke, heat, flames));
                frame.maxDensity = std::max(frame.maxDensity, smoke);
                frame.maxTemperature = std::max(frame.maxTemperature, heat);
                frame.maxFlame = std::max(frame.maxFlame, flames);
            }
        }
        openvdb::tools::pruneInactive(merged->tree());
        const openvdb::CoordBBox box = merged->evalActiveVoxelBoundingBox();
        if (merged->empty() || box.empty()) {
            error = "the frame is empty";
            return false;
        }
        frame.activeVoxels = merged->activeVoxelCount();
        frame.indexMin = glm::ivec3(box.min().x(), box.min().y(), box.min().z());
        frame.indexMax = glm::ivec3(box.max().x(), box.max().y(), box.max().z());

        // OpenVDB multiplies row vectors from the left: its rows are this matrix' columns.
        const openvdb::Mat4d m = merged->transform().baseMap()->getAffineMap()->getMat4();
        glm::mat4 indexToFile(1.0f);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) indexToFile[i][j] = static_cast<float>(m(i, j));
        // Z up (Blender) -> Y up: (x, y, z) -> (x, z, -y).
        glm::mat4 up(1.0f);
        if (emitter.zUp) up = glm::mat4(glm::vec4(1, 0, 0, 0), glm::vec4(0, 0, -1, 0), glm::vec4(0, 1, 0, 0), glm::vec4(0, 0, 0, 1));
        frame.indexToLocal = up * indexToFile;
        frame.voxelSize = static_cast<float>(merged->voxelSize()[0]);
        if (!(std::abs(glm::determinant(frame.indexToLocal)) > 1e-18f) || !(frame.voxelSize > 0.0f)) {
            error = "the grid transform is singular";
            return false;
        }

        // --- NanoVDB ------------------------------------------------------------------------------------
        auto handle = nanovdb::tools::createNanoGrid<openvdb::Vec3SGrid, nanovdb::Vec3f>(*merged, nanovdb::tools::StatsMode::BBox,
                                                                                       nanovdb::CheckMode::Disable);
        const size_t bytes = handle.bufferSize();
        if (!handle.grid<nanovdb::Vec3f>() || bytes == 0 || bytes % sizeof(uint32_t) != 0) {
            error = "NanoVDB conversion failed";
            return false;
        }
        frame.words.resize(bytes / sizeof(uint32_t));
        std::memcpy(frame.words.data(), handle.data(), bytes);
        out = std::move(frame);
        return true;
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown error";
    }
    return false;
}

bool writeVdbFrame(const std::filesystem::path& file, const glm::ivec3& dims, float voxelSize, const glm::vec3& origin,
                   const std::vector<glm::vec3>& data, float ambientTemperature, std::string& error) {
    try {
        initOpenVdb();
        if (data.size() != static_cast<size_t>(dims.x) * dims.y * dims.z) {
            error = "field size mismatch";
            return false;
        }
        openvdb::GridPtrVec grids;
        const char* names[3] = {"density", "temperature", "flame"};
        const float backgrounds[3] = {0.0f, ambientTemperature, 0.0f};
        const float thresholds[3] = {1e-3f, 2.0f, 1e-3f};
        for (int channel = 0; channel < 3; ++channel) {
            auto grid = openvdb::FloatGrid::create(backgrounds[channel]);
            grid->setName(names[channel]);
            grid->setGridClass(openvdb::GRID_FOG_VOLUME);
            auto transform = openvdb::math::Transform::createLinearTransform(voxelSize);
            transform->postTranslate(openvdb::Vec3d(origin.x, origin.y, origin.z));
            grid->setTransform(transform);
            grid->setSaveFloatAsHalf(true);
            auto accessor = grid->getAccessor();
            size_t i = 0;
            for (int z = 0; z < dims.z; ++z)
                for (int y = 0; y < dims.y; ++y)
                    for (int x = 0; x < dims.x; ++x, ++i) {
                        const float v = data[i][channel];
                        if (std::abs(v - backgrounds[channel]) > thresholds[channel]) accessor.setValue(openvdb::Coord(x, y, z), v);
                    }
            grids.push_back(grid);
        }
        openvdb::io::File out(fileName(file));
        out.setCompression(openvdb::io::COMPRESS_BLOSC | openvdb::io::COMPRESS_ACTIVE_MASK);
        out.write(grids);
        out.close();
        return true;
    } catch (const std::exception& e) {
        error = e.what();
    }
    return false;
}

#endif // WERE_HAS_OPENVDB

} // namespace fire
