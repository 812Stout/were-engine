// --fire-test: CPU-only checks of the volumetric fire's data paths: blackbody emission against the
// candela's definition, emitter files, presets, and an OpenVDB write -> read -> NanoVDB round trip
// (when the build has OpenVDB). Creates no window and no Vulkan device.
#include "fire/fire_test.h"

#include "fire/fire_blackbody.h"
#include "fire/fire_params.h"
#include "fire/vdb_frame.h"
#include "fire/vdb_stream.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fire {

namespace {

int g_failures = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    std::printf("FIRE CHECK %s: %s %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
    if (!ok) ++g_failures;
}

void testBlackbody() {
    // The candela was defined by a black body at the freezing point of platinum: 60 cd/cm^2.
    const double platinum = blackbodyLuminance(2041.4);
    check(std::abs(platinum - 6.0e5) < 0.02 * 6.0e5, "blackbody luminance at 2041.4 K is 6.0e5 cd/m^2", std::to_string(platinum));
    bool rising = true;
    for (double k = 600.0; k < 4400.0; k += 100.0) rising = rising && blackbodyLuminance(k + 100.0) > blackbodyLuminance(k);
    check(rising, "luminance rises with temperature");
    const glm::dvec3 warm = blackbodyRadiance(1500.0), hot = blackbodyRadiance(4000.0);
    check(warm.r > warm.g && warm.g > warm.b && hot.b / hot.r > warm.b / warm.r, "cooler flames are redder");
    // The table the shaders interpolate (log2), read between its entries.
    const std::vector<glm::vec4> lut = buildBlackbodyLut();
    double worst = 0.0;
    for (double k = 1000.0; k < 3000.0; k += 37.0) {
        const double x = (k - kBlackbodyMinKelvin) / (kBlackbodyMaxKelvin - kBlackbodyMinKelvin) * (kBlackbodyLutSize - 1);
        const auto i = static_cast<size_t>(x);
        const double f = x - static_cast<double>(i);
        const double value = std::exp2(lut[i].r * (1.0 - f) + lut[i + 1].r * f), exact = blackbodyRadiance(k).r;
        worst = std::max(worst, std::abs(value - exact) / exact);
    }
    check(worst < 0.01, "lookup table within 1 % of Planck's law", std::to_string(worst));
}

void testEmitters(const std::filesystem::path& directory) {
    std::vector<FireEmitter> emitters(2);
    emitters[0].name = "camp fire";
    emitters[0].position = {1.5f, -0.25f, 3.0f};
    emitters[0].flameTemperature = 1725.0f;
    emitters[0].wind = {0.5f, 0.0f, -0.25f};
    emitters[1].source = FireSource::VdbSequence;
    emitters[1].path = "sequence/fire_0001.vdb";
    emitters[1].loop = false;
    std::string error;
    const std::filesystem::path file = directory / "test.fire";
    check(saveEmitters(file, emitters, &error), "emitter file written", error);
    std::vector<FireEmitter> loaded;
    check(loadEmitters(file, loaded, &error) && loaded.size() == 2, "emitter file read", error);
    if (loaded.size() == 2) {
        check(loaded[0].name == "camp fire" && loaded[0].position == emitters[0].position && loaded[0].wind == emitters[0].wind &&
                  loaded[0].flameTemperature == 1725.0f && loaded[0].source == FireSource::Simulation,
              "simulated emitter round trip");
        check(loaded[1].source == FireSource::VdbSequence && !loaded[1].loop &&
                  loaded[1].path.lexically_normal() == (directory / emitters[1].path).lexically_normal(),
              "sequence emitter round trip (path resolved against the file)", loaded[1].path.string());
        check(loaded[0].id != 0 && loaded[0].id != loaded[1].id, "emitters have distinct identities");
    }
    std::ofstream(file) << "[emitter]\nburner_radius = nan\nscale = 1e9\nnonsense = 1\nsize = 2\n";
    loaded.clear();
    check(loadEmitters(file, loaded, &error) && loaded.size() == 1 && loaded[0].scale <= 100.0f && std::isfinite(loaded[0].burnerRadius),
          "a damaged emitter file is clamped to safe values");
    check(!loadEmitters(directory / "missing.fire", loaded, &error), "a missing emitter file is reported", error);
    for (uint32_t i = 0; i < static_cast<uint32_t>(FirePreset::Count); ++i) {
        FireEmitter preset = presetEmitter(static_cast<FirePreset>(i)), safe = preset;
        sanitize(safe);
        check(safe.size == preset.size && safe.flameTemperature == preset.flameTemperature && safe.burnerRadius == preset.burnerRadius,
              "preset is within its limits", preset.name);
    }
}

void testVdb(const std::filesystem::path& directory) {
    if (!vdbSupported()) {
        std::printf("FIRE CHECK SKIP: this build has no OpenVDB; .vdb sequences are not supported\n");
        return;
    }
    const glm::ivec3 dims(16, 24, 12);
    std::vector<glm::vec3> data(static_cast<size_t>(dims.x) * dims.y * dims.z, glm::vec3(0.0f, 293.0f, 0.0f));
    for (int z = 2; z < 10; ++z)
        for (int y = 1; y < 20; ++y)
            for (int x = 3; x < 13; ++x)
                data[static_cast<size_t>(x + dims.x * (y + dims.y * z))] = glm::vec3(0.5f, 1500.0f, y < 8 ? 1.0f : 0.0f);
    std::string error;
    bool wrote = true;
    for (int frame : {1, 2, 10})
        wrote = wrote && writeVdbFrame(directory / ("seq_" + std::to_string(frame) + ".vdb"), dims, 0.1f, glm::vec3(-0.8f, 0.0f, -0.6f), data,
                                       293.0f, error);
    check(wrote, "VDB frames written", error);
    const auto files = listVdbFrames(directory);
    check(files.size() == 3 && files[2].filename() == "seq_10.vdb", "sequence sorted by frame number");
    FireEmitter emitter;
    emitter.source = FireSource::VdbSequence;
    emitter.zUp = false;
    emitter.path = directory;
    VdbFrame frame;
    check(loadVdbFrame(directory / "seq_1.vdb", emitter, frame, error), "VDB frame read", error);
    check(std::abs(frame.maxDensity - 0.5f) < 1e-3f && std::abs(frame.maxTemperature - 1500.0f) < 1.0f && std::abs(frame.maxFlame - 1.0f) < 1e-3f,
          "fields survive the conversion");
    check(frame.indexMax - frame.indexMin == glm::ivec3(9, 18, 7) && std::abs(frame.voxelSize - 0.1f) < 1e-5f, "bounds and voxel size");
    check(!loadVdbFrame(directory / "test.fire", emitter, frame, error), "a file that is not VDB is refused", error);

    // The background loader: the same frame arrives through a worker thread.
    VdbStream stream;
    const VdbKey key{vdbSequenceHash(emitter), 2};
    stream.want({{key, files.empty() ? std::filesystem::path() : files.back(), emitter}});
    VdbStream::Result result;
    bool arrived = false;
    for (int i = 0; i < 200 && !arrived; ++i) {
        arrived = stream.take(key, result);
        if (!arrived) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check(arrived && result.frame && result.frame->activeVoxels > 0, "background streaming", result.error);
}

} // namespace

int runFireTest() {
    g_failures = 0;
    std::error_code ec;
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path(ec) /
        ("were_fire_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        check(false, "temporary directory", ec.message());
        return 1;
    }
    testBlackbody();
    testEmitters(directory);
    testVdb(directory);
    std::filesystem::remove_all(directory, ec);
    std::printf("FIRE TEST: %s (%d failure(s))\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}

} // namespace fire
