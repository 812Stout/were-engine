// CPU-only validation of the scene data the GPU consumes (--scene-validate): every index the
// renderer's shaders and acceleration structure builds follow, checked against the bounds the
// GPU side assumes. Written for the Bistro GPU-timeout investigation (2026-11-15).
#pragma once

#include <filesystem>

namespace dbg {

// Loads the scene with the engine's own loader (no GPU), validates it and prints a report.
// Returns 0 when no invalid data was found, 1 when something the GPU would read out of bounds
// (or a non-finite value it would turn into a ray) was found, 2 if the scene failed to load.
// inferTransmission = false: as with --glass off (FBX glass / bottles stay opaque).
int runSceneValidation(const std::filesystem::path& scenePath, bool inferTransmission = true);

} // namespace dbg
