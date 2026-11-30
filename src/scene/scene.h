// CPU-side scene description: geometry, materials, textures, instances, cameras and lights.
// Independent of Vulkan so that the rasterizer today and a ray tracer later can both consume it.
#pragma once

#include "core/math.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace scene {

struct Vertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec4 tangent; // xyz = tangent, w = bitangent sign; all zero when the mesh has none
    glm::vec2 uv;
    uint32_t color;    // RGBA8, white when the mesh has no vertex colours
};
static_assert(sizeof(Vertex) == 52, "Vertex layout is mirrored by the mesh pipeline");

enum class AlphaMode : uint8_t { Opaque, Mask, Blend };

struct Material {
    std::string name;
    glm::vec4 baseColorFactor{1.0f};
    glm::vec3 emissiveFactor{0.0f};
    float metallicFactor = 1.0f;
    float roughnessFactor = 1.0f;
    float normalScale = 1.0f;
    float occlusionStrength = 1.0f;
    float emissiveStrength = 1.0f; // KHR_materials_emissive_strength
    float alphaCutoff = 0.5f;
    AlphaMode alphaMode = AlphaMode::Opaque;
    bool doubleSided = false;
    // Indices into Scene::textures, -1 = none.
    int baseColorTexture = -1;
    int normalTexture = -1;
    int metallicRoughnessTexture = -1;
    int emissiveTexture = -1;
    int occlusionTexture = -1;
    // Parallax occlusion mapping. glTF has no height map slot, so this is only ever set by an
    // explicit assignment (see material_overrides.h) - never guessed from normal maps.
    int heightTexture = -1;
    float heightScale = 1.0f;  // per-material multiplier of the global height scale
    // Transmission (KHR_materials_transmission / _ior / _volume). transmission = 0: opaque.
    float transmission = 0.0f;           // fraction of light passing through (the rest: base BRDF)
    float ior = 1.5f;                    // index of refraction
    bool thinWalled = true;              // no volume: a thin shell (window pane); false = refracting volume
    float thickness = 0.0f;              // KHR_materials_volume thicknessFactor (> 0 = volume)
    glm::vec3 attenuationColor{1.0f};    // Beer-Lambert: colour after travelling attenuationDistance
    float attenuationDistance = 0.0f;    // 0 = no absorption
    // Average size of one UV unit on this material's surfaces, in metres (from the geometry).
    // Converts a height in metres into the UV offset parallax mapping needs.
    float uvWorldScale = 1.0f;
    // +1 if the bitangent of this material's tangent frames (cross(n, t) * t.w) points towards
    // increasing v, -1 if towards decreasing v (the usual case for glTF). From the geometry.
    float bitangentSign = -1.0f;
};

enum class WrapMode : uint8_t { Repeat, MirroredRepeat, ClampToEdge };

struct SamplerDesc {
    WrapMode wrapU = WrapMode::Repeat;
    WrapMode wrapV = WrapMode::Repeat;
    bool nearestMag = false;
    bool operator==(const SamplerDesc&) const = default;
};

enum class TextureFormat : uint8_t {
    RGBA8, // uncompressed
    BC7,   // block compressed colour/data, 8 bits per pixel
    BC5,   // block compressed two-channel normal map, 8 bits per pixel
    BC1,   // block compressed RGB (+1-bit alpha), 4 bits per pixel - only from .dds files
    BC3,   // block compressed RGBA (interpolated alpha), 8 bits per pixel - only from .dds files
};

struct MipLevel {
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t offset = 0; // into Image::data
    uint64_t size = 0;
};

// A texture image with its full mip chain, ready for upload (see texture_processing.h).
struct Image {
    std::string name;
    std::filesystem::path path;
    uint32_t width = 0;         // top mip
    uint32_t height = 0;
    uint32_t sourceWidth = 0;   // before the load-time size cap
    uint32_t sourceHeight = 0;
    bool srgb = false;          // colour data (base colour, emissive) vs linear data
    bool normalMap = false;     // tangent-space normal map (x, y stored; z reconstructed)
    bool used = false;          // referenced by at least one material
    bool loaded = false;
    TextureFormat format = TextureFormat::RGBA8;
    float psnr = 0.0f;          // BC7 quality of the top mip in dB, 0 = not measured
    std::vector<MipLevel> mips;
    std::vector<uint8_t> data;  // all mip levels, largest first
};

// An image + how to sample it (glTF "texture").
struct Texture {
    std::string name;
    int image = -1;
    SamplerDesc sampler;
};

// A range of the shared vertex/index arrays drawn with one material.
struct Primitive {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t vertexOffset = 0;
    uint32_t vertexCount = 0;
    int material = -1;
    core::AABB bounds; // object space
};

struct Mesh {
    std::string name;
    uint32_t firstPrimitive = 0;
    uint32_t primitiveCount = 0;
};

// One primitive placed in the world.
struct Instance {
    uint32_t primitive = 0;
    uint32_t mesh = 0;
    glm::mat4 world{1.0f};
    core::AABB worldBounds;
    bool flipWinding = false; // mirrored transform (negative determinant)
};

// A mesh placed in the world by one scene-graph node. This is the natural instance unit for
// ray tracing: one bottom-level acceleration structure per mesh (a geometry per primitive),
// one top-level instance per node. 'Instance' above is the same data flattened per primitive
// for the rasterizer's draw list.
struct MeshInstance {
    uint32_t mesh = 0;
    glm::mat4 world{1.0f};
    std::string name;
};

struct Camera {
    std::string name;
    glm::mat4 world{1.0f};
    float yfov = glm::radians(60.0f);
    float aspect = 0.0f; // 0 = unspecified
    float znear = 0.1f;
    float zfar = 1000.0f;
};

enum class LightType : uint8_t { Directional, Point, Spot };

struct Light {
    std::string name;
    LightType type = LightType::Point;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, -1.0f, 0.0f};
    glm::vec3 color{1.0f};
    float intensity = 0.0f; // as authored; Sponza's export has 0 everywhere
    float range = 0.0f;     // 0 = unlimited
};

struct Scene {
    std::filesystem::path sourcePath;

    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<Primitive> primitives;
    std::vector<Mesh> meshes;
    std::vector<Material> materials;
    std::vector<Texture> textures;
    std::vector<Image> images;
    std::vector<Instance> instances;
    std::vector<MeshInstance> meshInstances;
    std::vector<Camera> cameras;
    std::vector<Light> lights;
    core::AABB bounds; // world space, all instances

    uint64_t triangleCount() const { return indices.size() / 3; }
    uint32_t loadedImageCount() const {
        uint32_t n = 0;
        for (const Image& image : images) n += image.loaded ? 1 : 0;
        return n;
    }
    // Triangles actually placed in the world (instances may share primitives).
    uint64_t instancedTriangleCount() const {
        uint64_t n = 0;
        for (const Instance& inst : instances) n += primitives[inst.primitive].indexCount / 3;
        return n;
    }
};

} // namespace scene
