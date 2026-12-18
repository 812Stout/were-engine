// One frame of a fire volume on disk, converted for the GPU.
//
// OpenVDB files (Blender Mantaflow, Houdini Pyro, ...) hold separate float grids under various names,
// possibly at different resolutions. They are resampled to the finest one and merged into a single
// NanoVDB Vec3f grid, so that one tree traversal in the shader fetches everything:
//     x = smoke density, y = temperature (K), z = flame (luminous soot, ~0..1)
#pragma once

#include "fire/fire_params.h"

#include <glm/glm.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace fire {

// Whether this build can read .vdb / .nvdb files (OpenVDB found at configure time).
bool vdbSupported();

struct VdbFrame {
    std::vector<uint32_t> words;  // the NanoVDB grid, as uploaded (a multiple of 32 bytes)
    glm::mat4 indexToLocal{1.0f}; // voxel index space -> metres, Y up, before the emitter's placement
    glm::ivec3 indexMin{0};       // active voxels, inclusive
    glm::ivec3 indexMax{0};
    float voxelSize = 0.1f;       // metres
    float maxDensity = 0.0f;
    float maxTemperature = 0.0f;  // kelvin
    float maxFlame = 0.0f;
    uint64_t activeVoxels = 0;
    size_t bytes() const { return words.size() * sizeof(uint32_t); }
};

// Reads and converts one file. Never throws: a damaged or unsupported file returns false and says why.
// Safe to call from several threads.
bool loadVdbFrame(const std::filesystem::path& file, const FireEmitter& emitter, VdbFrame& out, std::string& error);

// The frames of a sequence in playback order: 'path' itself, or every .vdb / .nvdb file in it, sorted
// by the number at the end of the name (so frame_2 comes before frame_10).
std::vector<std::filesystem::path> listVdbFrames(const std::filesystem::path& path);

// Writes the three fields as an OpenVDB file with Mantaflow's grid names (density, temperature, flame),
// temperature in kelvin, Y up. 'data' is x-fastest, dims.x * dims.y * dims.z. Used by --fire-export.
bool writeVdbFrame(const std::filesystem::path& file, const glm::ivec3& dims, float voxelSize, const glm::vec3& origin,
                   const std::vector<glm::vec3>& data, float ambientTemperature, std::string& error);

} // namespace fire
