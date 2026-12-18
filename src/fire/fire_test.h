#pragma once

namespace fire {
// CPU-only checks of the fire data paths (no window, no GPU). Returns the process exit code.
int runFireTest();
} // namespace fire
