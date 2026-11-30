// GPU validation of the BRDF in shaders/pbr_brdf.glsl.
//
// Runs brdf_validate.comp (which includes the real BRDF file) once and checks its measurements:
// normalization of the GGX distribution, range and symmetry of the Smith term, Fresnel end
// points, energy conservation of the specular lobe and of specular + diffuse, and the absence
// of NaN/infinity. Used by --validate-brdf and the self-test.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace gfx {

class VulkanContext;

struct BrdfCheck {
    std::string name;
    float value = 0.0f;
    float expectedMin = 0.0f;
    float expectedMax = 0.0f;
    bool passed = false;
};

struct BrdfValidationReport {
    std::vector<BrdfCheck> checks;
    bool passed = false;
    double milliseconds = 0.0;
};

// Throws on Vulkan errors; returns the report (also written to the log).
BrdfValidationReport validateBrdf(VulkanContext& context, const std::filesystem::path& shaderDirectory);

} // namespace gfx
