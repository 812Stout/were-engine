#pragma once

#include <filesystem>

namespace weather {
// CPU-only weather simulation checks (no window, no GPU). Returns the process exit code.
int runWeatherTest();
// CPU-only hydrology run on a real scene's geometry (no window, no GPU): sheltered ground, wind-driven
// rain, drips; prints statistics and writes top-down maps. Returns the process exit code.
int runHydrologySceneTest(const std::filesystem::path& scenePath, float worldScale);
} // namespace weather
