// Runtime material overrides for parallax occlusion mapping.
//
// glTF has no height map slot and Intel Sponza ships none, so height data only ever enters the
// renderer through an explicit assignment made here:
//
//   - an external greyscale image assigned to a material by name (command line, sidecar file
//     or the developer UI), or
//   - the built-in procedural test material (paving stones) whose base colour, normal map and
//     height map are generated from one height field, applied to a chosen material.
//
// Normal maps are never interpreted as height maps: loadHeightMapImage() rejects images that
// look like tangent-space normal maps.
//
// Nothing on disk is modified. applyMaterialOverrides() first restores the scene's materials
// and textures to the state captured right after loading and then appends the override
// textures, so it can be called any number of times.
#pragma once

#include "scene/scene.h"

#include <filesystem>
#include <string>
#include <vector>

namespace scene {

struct HeightMapAssignment {
    std::string material;        // material name as in the glTF file
    std::filesystem::path path;  // image file: white = high, black = low
    float scale = 1.0f;          // multiplies the global height scale for this material
};

// Parses a sidecar text file with one assignment per line:
//     <material name> = <image path> [scale]
// '#' starts a comment. Relative paths are resolved against the file's directory.
std::vector<HeightMapAssignment> loadHeightMapSidecar(const std::filesystem::path& file);

// Parses "material=path[,scale]" (the --height-map command line form).
bool parseHeightMapAssignment(const std::string& text, HeightMapAssignment& out);

// The scene's materials and texture counts as loaded, before any override.
struct MaterialBaseState {
    std::vector<Material> materials;
    size_t imageCount = 0;
    size_t textureCount = 0;
};
MaterialBaseState captureMaterialBaseState(const Scene& scene);

struct MaterialOverrideOptions {
    std::vector<HeightMapAssignment> heightMaps;
    int testMaterial = -1;            // material index that becomes the procedural test material, -1 = none
    uint32_t testTextureSize = 1024;
    float referenceHeight = 0.03f;    // metres of relief the generated normal map is consistent with
    uint32_t maxTextureSize = 2048;   // size cap for external height maps, 0 = none
};

struct MaterialOverrideResult {
    uint32_t heightMapsAssigned = 0;
    bool testMaterialApplied = false;
    std::vector<std::string> errors; // assignments that were refused, with the reason
};

MaterialOverrideResult applyMaterialOverrides(Scene& scene, const MaterialBaseState& base,
                                              const MaterialOverrideOptions& options);

// Decodes a height map into an RGBA8 image with mips (height in every colour channel).
// Fails, with a reason, for unreadable files and for images that look like normal maps.
bool loadHeightMapImage(const std::filesystem::path& path, uint32_t maxSize, Image& out, std::string& error);

// Procedural paving stones. 'slopeScale' is the relief's height divided by the world size of
// one UV unit (so the normal map matches the height map's real slopes); 'bitangentSign' is +1
// if the material's bitangent follows increasing v, -1 if it runs against it.
void generateTestMaterial(uint32_t size, float slopeScale, float bitangentSign, Image& baseColor, Image& normal,
                          Image& height);

} // namespace scene
