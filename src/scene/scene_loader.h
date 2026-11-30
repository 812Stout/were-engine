// Scene loading: glTF 2.0 (cgltf for parsing, stb_image for texture decoding) and FBX
// (OpenFBX; written for the Amazon Lumberyard Bistro, see fbx_loader.cpp).
#pragma once

#include "scene/scene.h"
#include "scene/texture_processing.h"

#include <filesystem>
#include <memory>

namespace scene {

struct SceneLoadOptions {
    TextureLoadOptions textures;
    // FBX: infer thin glass / liquid transmission from material names (FBX has no transmission
    // data). --glass off keeps those materials opaque, as authored (diagnostic A/B runs).
    bool inferTransmission = true;
};

// Throws std::runtime_error when the file cannot be loaded. Individual textures that fail to
// decode are reported and replaced by defaults by the renderer.
std::unique_ptr<Scene> loadGltfScene(const std::filesystem::path& path, const SceneLoadOptions& options);
std::unique_ptr<Scene> loadFbxScene(const std::filesystem::path& path, const SceneLoadOptions& options);
// By extension: .fbx -> FBX, anything else -> glTF.
std::unique_ptr<Scene> loadScene(const std::filesystem::path& path, const SceneLoadOptions& options);

// Metres per UV unit and bitangent handedness of every material, from the geometry (used by
// parallax mapping). Called by the loaders once instances exist.
void computeMaterialUvScale(Scene& scene);

} // namespace scene
