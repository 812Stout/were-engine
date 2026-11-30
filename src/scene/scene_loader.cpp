#include "scene/scene_loader.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/parallel.h"
#include "debug/cpu_profiler.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <glm/gtc/type_ptr.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace scene {

namespace {

using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

const char* cgltfResultName(cgltf_result result) {
    switch (result) {
    case cgltf_result_success: return "success";
    case cgltf_result_data_too_short: return "data too short";
    case cgltf_result_unknown_format: return "unknown format";
    case cgltf_result_invalid_json: return "invalid JSON";
    case cgltf_result_invalid_gltf: return "invalid glTF";
    case cgltf_result_invalid_options: return "invalid options";
    case cgltf_result_file_not_found: return "file not found";
    case cgltf_result_io_error: return "I/O error";
    case cgltf_result_out_of_memory: return "out of memory";
    case cgltf_result_legacy_gltf: return "legacy glTF 1.0";
    default: return "unknown error";
    }
}

WrapMode toWrapMode(int glValue) {
    switch (glValue) {
    case 33071: return WrapMode::ClampToEdge;
    case 33648: return WrapMode::MirroredRepeat;
    default: return WrapMode::Repeat;
    }
}

// ---------------------------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------------------------

const cgltf_accessor* findAttribute(const cgltf_primitive& prim, cgltf_attribute_type type, int index) {
    for (cgltf_size i = 0; i < prim.attributes_count; ++i)
        if (prim.attributes[i].type == type && prim.attributes[i].index == index) return prim.attributes[i].data;
    return nullptr;
}

uint32_t packColor(const float* rgba) {
    const auto toByte = [](float v) {
        return static_cast<uint32_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
    };
    return toByte(rgba[0]) | (toByte(rgba[1]) << 8) | (toByte(rgba[2]) << 16) | (toByte(rgba[3]) << 24);
}

// Area-weighted smooth normals for meshes that come without any.
void generateNormals(Scene& scene, const Primitive& prim) {
    Vertex* verts = scene.vertices.data() + prim.vertexOffset;
    const uint32_t* idx = scene.indices.data() + prim.firstIndex;
    for (uint32_t i = 0; i + 2 < prim.indexCount; i += 3) {
        Vertex& a = verts[idx[i]];
        Vertex& b = verts[idx[i + 1]];
        Vertex& c = verts[idx[i + 2]];
        const glm::vec3 n = glm::cross(b.position - a.position, c.position - a.position);
        a.normal += n;
        b.normal += n;
        c.normal += n;
    }
    for (uint32_t i = 0; i < prim.vertexCount; ++i) {
        const float len = glm::length(verts[i].normal);
        verts[i].normal = len > 0.0f ? verts[i].normal / len : glm::vec3(0.0f, 1.0f, 0.0f);
    }
}

// Appends one glTF primitive to the shared vertex/index arrays. Returns false if unsupported.
bool appendPrimitive(Scene& scene, const cgltf_data* data, const cgltf_primitive& src, const std::string& meshName,
                     std::vector<float>& scratch) {
    if (src.type != cgltf_primitive_type_triangles) {
        LOG_WARN("scene", "Mesh '{}': skipping primitive with unsupported topology {}", meshName,
                 static_cast<int>(src.type));
        return false;
    }
    const cgltf_accessor* positions = findAttribute(src, cgltf_attribute_type_position, 0);
    if (!positions || positions->count == 0) {
        LOG_WARN("scene", "Mesh '{}': skipping primitive without POSITION", meshName);
        return false;
    }
    const cgltf_accessor* normals = findAttribute(src, cgltf_attribute_type_normal, 0);
    const cgltf_accessor* tangents = findAttribute(src, cgltf_attribute_type_tangent, 0);
    const cgltf_accessor* uvs = findAttribute(src, cgltf_attribute_type_texcoord, 0);
    const cgltf_accessor* colors = findAttribute(src, cgltf_attribute_type_color, 0);

    const size_t vertexCount = positions->count;
    Primitive prim;
    prim.vertexOffset = static_cast<uint32_t>(scene.vertices.size());
    prim.vertexCount = static_cast<uint32_t>(vertexCount);
    prim.firstIndex = static_cast<uint32_t>(scene.indices.size());
    prim.material = src.material ? static_cast<int>(src.material - data->materials) : -1;

    scene.vertices.resize(scene.vertices.size() + vertexCount);
    Vertex* verts = scene.vertices.data() + prim.vertexOffset;

    // Reads an accessor as floats into 'scratch'; returns the component count per element.
    const auto unpack = [&scratch, vertexCount](const cgltf_accessor* accessor) -> size_t {
        if (!accessor || accessor->count != vertexCount) return 0;
        const size_t components = cgltf_num_components(accessor->type);
        scratch.resize(vertexCount * components);
        cgltf_accessor_unpack_floats(accessor, scratch.data(), scratch.size());
        return components;
    };

    unpack(positions);
    for (size_t i = 0; i < vertexCount; ++i) {
        Vertex& v = verts[i];
        v.position = glm::vec3(scratch[i * 3], scratch[i * 3 + 1], scratch[i * 3 + 2]);
        v.normal = glm::vec3(0.0f);
        v.tangent = glm::vec4(0.0f);
        v.uv = glm::vec2(0.0f);
        v.color = 0xffffffffu;
        prim.bounds.expand(v.position);
    }
    if (unpack(normals) == 3)
        for (size_t i = 0; i < vertexCount; ++i)
            verts[i].normal = glm::vec3(scratch[i * 3], scratch[i * 3 + 1], scratch[i * 3 + 2]);
    if (unpack(tangents) == 4)
        for (size_t i = 0; i < vertexCount; ++i)
            verts[i].tangent = glm::vec4(scratch[i * 4], scratch[i * 4 + 1], scratch[i * 4 + 2], scratch[i * 4 + 3]);
    if (unpack(uvs) == 2)
        for (size_t i = 0; i < vertexCount; ++i) verts[i].uv = glm::vec2(scratch[i * 2], scratch[i * 2 + 1]);
    if (const size_t components = unpack(colors); components == 3 || components == 4) {
        for (size_t i = 0; i < vertexCount; ++i) {
            float rgba[4] = {scratch[i * components], scratch[i * components + 1], scratch[i * components + 2], 1.0f};
            if (components == 4) rgba[3] = scratch[i * components + 3];
            verts[i].color = packColor(rgba);
        }
    }

    if (src.indices) {
        prim.indexCount = static_cast<uint32_t>(src.indices->count);
        scene.indices.resize(scene.indices.size() + prim.indexCount);
        uint32_t* out = scene.indices.data() + prim.firstIndex;
        for (cgltf_size i = 0; i < src.indices->count; ++i) {
            const cgltf_size index = cgltf_accessor_read_index(src.indices, i);
            out[i] = index < vertexCount ? static_cast<uint32_t>(index) : 0u; // guard against bad files
        }
    } else {
        prim.indexCount = static_cast<uint32_t>(vertexCount);
        scene.indices.resize(scene.indices.size() + prim.indexCount);
        for (uint32_t i = 0; i < prim.indexCount; ++i) scene.indices[prim.firstIndex + i] = i;
    }
    prim.indexCount -= prim.indexCount % 3;

    if (!normals) generateNormals(scene, prim);

    scene.primitives.push_back(prim);
    return true;
}

void visitNode(Scene& scene, const cgltf_data* data, const cgltf_node* node) {
    float matrix[16];
    cgltf_node_transform_world(node, matrix);
    const glm::mat4 world = glm::make_mat4(matrix);

    if (node->mesh) {
        const uint32_t meshIndex = static_cast<uint32_t>(node->mesh - data->meshes);
        const Mesh& mesh = scene.meshes[meshIndex];
        const bool mirrored = glm::determinant(glm::mat3(world)) < 0.0f;
        scene.meshInstances.push_back({meshIndex, world, node->name ? node->name : mesh.name});
        for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
            Instance inst;
            inst.primitive = mesh.firstPrimitive + p;
            inst.mesh = meshIndex;
            inst.world = world;
            inst.flipWinding = mirrored;
            inst.worldBounds = scene.primitives[inst.primitive].bounds.transformed(world);
            scene.bounds.expand(inst.worldBounds);
            scene.instances.push_back(inst);
        }
    }

    if (node->camera && node->camera->type == cgltf_camera_type_perspective) {
        const cgltf_camera_perspective& p = node->camera->data.perspective;
        Camera camera;
        camera.name = node->camera->name ? node->camera->name : (node->name ? node->name : "camera");
        camera.world = world;
        camera.yfov = p.yfov;
        camera.aspect = p.has_aspect_ratio ? p.aspect_ratio : 0.0f;
        camera.znear = p.znear;
        camera.zfar = p.has_zfar ? p.zfar : 1000.0f;
        scene.cameras.push_back(camera);
    }

    if (node->light) {
        const cgltf_light& src = *node->light;
        Light light;
        light.name = src.name ? src.name : (node->name ? node->name : "light");
        light.type = src.type == cgltf_light_type_directional ? LightType::Directional
                     : src.type == cgltf_light_type_spot      ? LightType::Spot
                                                               : LightType::Point;
        light.position = glm::vec3(world[3]);
        light.direction = -glm::normalize(glm::vec3(world[2]));
        light.color = glm::vec3(src.color[0], src.color[1], src.color[2]);
        // KHR_lights_punctual: point / spot intensity in candela, directional in lux -> renderer units
        // (1 unit = 5333 cd resp. lux; RenderSettings).
        light.intensity = src.intensity / (128000.0f / 24.0f);
        light.range = src.range;
        scene.lights.push_back(light);
    }

    for (cgltf_size i = 0; i < node->children_count; ++i) visitNode(scene, data, node->children[i]);
}

} // namespace

// Metres per UV unit of every material, averaged over the triangles that use it (area
// weighted, in world space). Parallax mapping needs it to turn a height into a UV offset.
void computeMaterialUvScale(Scene& scene) {
    // Per instance (in parallel), then summed per material. The normal matrix is per instance.
    struct Sums {
        double worldArea = 0.0, uvArea = 0.0, handedness = 0.0;
    };
    std::vector<Sums> perInstance(scene.instances.size());
    core::parallelFor(scene.instances.size(), 0, [&](size_t index) {
        const Instance& inst = scene.instances[index];
        const Primitive& prim = scene.primitives[inst.primitive];
        if (prim.material < 0) return;
        const glm::mat3 linear(inst.world);
        const glm::mat3 normalMatrix = glm::transpose(glm::inverse(linear));
        Sums sums;
        for (uint32_t i = 0; i + 2 < prim.indexCount; i += 3) {
            const Vertex& a = scene.vertices[prim.vertexOffset + scene.indices[prim.firstIndex + i]];
            const Vertex& b = scene.vertices[prim.vertexOffset + scene.indices[prim.firstIndex + i + 1]];
            const Vertex& c = scene.vertices[prim.vertexOffset + scene.indices[prim.firstIndex + i + 2]];
            const glm::vec3 edge1 = linear * (b.position - a.position), edge2 = linear * (c.position - a.position);
            const float twiceArea = glm::length(glm::cross(edge1, edge2));
            sums.worldArea += twiceArea;
            const glm::vec2 e1 = b.uv - a.uv, e2 = c.uv - a.uv;
            const float det = e1.x * e2.y - e2.x * e1.y;
            sums.uvArea += std::abs(det);

            // Does the vertex bitangent (as the shaders build it) run along +v or -v?
            if (std::abs(det) > 1e-12f && glm::dot(glm::vec3(a.tangent), glm::vec3(a.tangent)) > 1e-6f) {
                const glm::vec3 dPdv = (edge2 * e1.x - edge1 * e2.x) / det;
                const glm::vec3 normal = normalMatrix * a.normal;
                const glm::vec3 bitangent = glm::cross(normal, linear * glm::vec3(a.tangent)) * a.tangent.w;
                const float alignment = glm::dot(bitangent, dPdv);
                sums.handedness += (alignment > 0.0f ? 1.0 : alignment < 0.0f ? -1.0 : 0.0) * static_cast<double>(twiceArea);
            }
        }
        perInstance[index] = sums;
    });
    core::setCurrentThreadName("main");
    std::vector<double> worldArea(scene.materials.size(), 0.0);
    std::vector<double> uvArea(scene.materials.size(), 0.0);
    std::vector<double> handedness(scene.materials.size(), 0.0);
    for (size_t index = 0; index < scene.instances.size(); ++index) {
        const int material = scene.primitives[scene.instances[index].primitive].material;
        if (material < 0) continue;
        worldArea[material] += perInstance[index].worldArea;
        uvArea[material] += perInstance[index].uvArea;
        handedness[material] += perInstance[index].handedness;
    }
    uint32_t positive = 0, negative = 0;
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        if (worldArea[i] > 0.0 && uvArea[i] > 1e-12)
            scene.materials[i].uvWorldScale = static_cast<float>(std::sqrt(worldArea[i] / uvArea[i]));
        if (handedness[i] != 0.0) {
            scene.materials[i].bitangentSign = handedness[i] > 0.0 ? 1.0f : -1.0f;
            ++(handedness[i] > 0.0 ? positive : negative);
        }
    }
    LOG_INFO("scene", "Tangent frames: bitangent follows +v on {} materials, -v on {}", positive, negative);
}

std::unique_ptr<Scene> loadGltfScene(const std::filesystem::path& path, const SceneLoadOptions& options) {
    const Clock::time_point startTotal = Clock::now();
    LOG_INFO("scene", "Loading '{}'", path.string());

    if (!std::filesystem::exists(path)) SPZ_FATAL("Scene file not found: '{}'", path.string());

    // --- parse ------------------------------------------------------------------------------
    Clock::time_point start = Clock::now();
    cgltf_options parseOptions{};
    cgltf_data* data = nullptr;
    cgltf_result result = cgltf_result_success;
    {
        CPU_PROFILE_SCOPE("Parse glTF JSON");
        result = cgltf_parse_file(&parseOptions, path.string().c_str(), &data);
    }
    if (result != cgltf_result_success)
        SPZ_FATAL("Failed to parse '{}': {}", path.string(), cgltfResultName(result));
    struct DataGuard {
        cgltf_data* data;
        ~DataGuard() { cgltf_free(data); }
    } guard{data};

    {
        CPU_PROFILE_SCOPE("Load glTF Buffers");
        result = cgltf_load_buffers(&parseOptions, data, path.string().c_str());
    }
    if (result != cgltf_result_success)
        SPZ_FATAL("Failed to load the buffers of '{}': {}", path.string(), cgltfResultName(result));
    if (cgltf_validate(data) != cgltf_result_success)
        LOG_WARN("scene", "glTF validation reported problems in '{}'; loading anyway", path.string());
    for (cgltf_size i = 0; i < data->extensions_required_count; ++i)
        LOG_WARN("scene", "Required glTF extension '{}' is not supported", data->extensions_required[i]);
    LOG_INFO("scene", "Parsed glTF and loaded buffers in {:.2f} s", secondsSince(start));

    auto scene = std::make_unique<Scene>();
    scene->sourcePath = path;
    const std::filesystem::path baseDir = path.parent_path();

    // --- images, textures, materials -------------------------------------------------------
    scene->images.resize(data->images_count);
    for (cgltf_size i = 0; i < data->images_count; ++i) {
        const cgltf_image& src = data->images[i];
        Image& image = scene->images[i];
        if (src.uri && std::strncmp(src.uri, "data:", 5) != 0) {
            std::string uri = src.uri;
            cgltf_decode_uri(uri.data());
            uri.resize(std::strlen(uri.c_str()));
            image.path = baseDir / std::filesystem::path(uri);
            image.name = image.path.filename().string();
        } else {
            image.name = src.name ? src.name : std::format("image_{}", i);
            LOG_WARN("scene", "Image '{}' is embedded (data URI / buffer view), which is not supported", image.name);
        }
    }

    scene->textures.resize(data->textures_count);
    for (cgltf_size i = 0; i < data->textures_count; ++i) {
        const cgltf_texture& src = data->textures[i];
        Texture& texture = scene->textures[i];
        texture.name = src.name ? src.name : std::format("texture_{}", i);
        texture.image = src.image ? static_cast<int>(src.image - data->images) : -1;
        if (src.sampler) {
            texture.sampler.wrapU = toWrapMode(static_cast<int>(src.sampler->wrap_s));
            texture.sampler.wrapV = toWrapMode(static_cast<int>(src.sampler->wrap_t));
            texture.sampler.nearestMag = static_cast<int>(src.sampler->mag_filter) == 9728;
        }
    }

    const auto textureIndex = [&](const cgltf_texture_view& view, const char* materialName, const char* slot) {
        if (!view.texture) return -1;
        if (view.texcoord != 0)
            LOG_WARN("scene", "Material '{}': {} uses TEXCOORD_{}, only TEXCOORD_0 is supported", materialName, slot,
                     view.texcoord);
        return static_cast<int>(view.texture - data->textures);
    };
    const auto markImage = [&](int texture, bool srgb) {
        if (texture < 0) return;
        const int imageIndex = scene->textures[texture].image;
        if (imageIndex < 0) return;
        Image& image = scene->images[imageIndex];
        if (image.used && image.srgb != srgb)
            LOG_WARN("scene", "Image '{}' is used as both colour and data; treating it as {}", image.name,
                     image.srgb ? "sRGB" : "linear");
        else
            image.srgb = srgb;
        image.used = true;
    };

    scene->materials.resize(data->materials_count);
    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& src = data->materials[i];
        Material& material = scene->materials[i];
        material.name = src.name ? src.name : std::format("material_{}", i);
        const char* name = material.name.c_str();
        if (src.has_pbr_metallic_roughness) {
            const cgltf_pbr_metallic_roughness& pbr = src.pbr_metallic_roughness;
            material.baseColorFactor = glm::make_vec4(pbr.base_color_factor);
            material.metallicFactor = pbr.metallic_factor;
            material.roughnessFactor = pbr.roughness_factor;
            material.baseColorTexture = textureIndex(pbr.base_color_texture, name, "base colour");
            material.metallicRoughnessTexture = textureIndex(pbr.metallic_roughness_texture, name, "metal/rough");
        } else {
            LOG_WARN("scene", "Material '{}' has no metallic-roughness data; using defaults", material.name);
        }
        material.normalTexture = textureIndex(src.normal_texture, name, "normal");
        if (src.normal_texture.texture) material.normalScale = src.normal_texture.scale;
        if (src.occlusion_texture.texture) material.occlusionStrength = src.occlusion_texture.scale;
        if (src.has_emissive_strength) material.emissiveStrength = src.emissive_strength.emissive_strength;
        material.emissiveTexture = textureIndex(src.emissive_texture, name, "emissive");
        material.occlusionTexture = textureIndex(src.occlusion_texture, name, "occlusion");
        material.emissiveFactor = glm::make_vec3(src.emissive_factor);
        material.alphaCutoff = src.alpha_cutoff;
        material.doubleSided = src.double_sided != 0;
        // Transmission, index of refraction, volume (thin when there is no volume extension).
        if (src.has_transmission) {
            material.transmission = src.transmission.transmission_factor;
            if (src.transmission.transmission_texture.texture)
                LOG_WARN("scene", "Material '{}': transmission texture not supported, using the factor {:.2f}", material.name,
                         material.transmission);
        }
        if (src.has_ior) material.ior = src.ior.ior;
        if (src.has_volume) {
            material.thickness = src.volume.thickness_factor;
            material.thinWalled = src.volume.thickness_factor <= 0.0f;
            material.attenuationColor = glm::make_vec3(src.volume.attenuation_color);
            material.attenuationDistance = std::isfinite(src.volume.attenuation_distance) ? src.volume.attenuation_distance : 0.0f;
        }
        material.alphaMode = src.alpha_mode == cgltf_alpha_mode_mask    ? AlphaMode::Mask
                             : src.alpha_mode == cgltf_alpha_mode_blend ? AlphaMode::Blend
                                                                        : AlphaMode::Opaque;

        markImage(material.baseColorTexture, true);
        markImage(material.emissiveTexture, true);
        markImage(material.normalTexture, false);
        if (material.normalTexture >= 0 && scene->textures[material.normalTexture].image >= 0)
            scene->images[scene->textures[material.normalTexture].image].normalMap = true;
        markImage(material.metallicRoughnessTexture, false);
        markImage(material.occlusionTexture, false);
    }

    // --- geometry ---------------------------------------------------------------------------
    start = Clock::now();
    size_t totalVertices = 0, totalIndices = 0;
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        for (cgltf_size p = 0; p < data->meshes[m].primitives_count; ++p) {
            const cgltf_primitive& prim = data->meshes[m].primitives[p];
            if (const cgltf_accessor* pos = findAttribute(prim, cgltf_attribute_type_position, 0)) {
                totalVertices += pos->count;
                totalIndices += prim.indices ? prim.indices->count : pos->count;
            }
        }
    }
    scene->vertices.reserve(totalVertices);
    scene->indices.reserve(totalIndices);

    std::vector<float> scratch;
    scene->meshes.resize(data->meshes_count);
    uint32_t skippedPrimitives = 0;
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        CPU_PROFILE_SCOPE("Build Mesh Geometry");
        const cgltf_mesh& src = data->meshes[m];
        Mesh& mesh = scene->meshes[m];
        mesh.name = src.name ? src.name : std::format("mesh_{}", m);
        mesh.firstPrimitive = static_cast<uint32_t>(scene->primitives.size());
        for (cgltf_size p = 0; p < src.primitives_count; ++p) {
            if (appendPrimitive(*scene, data, src.primitives[p], mesh.name, scratch))
                ++mesh.primitiveCount;
            else
                ++skippedPrimitives;
        }
    }
    LOG_INFO("scene", "Built geometry in {:.2f} s: {} vertices, {} triangles, {} primitives in {} meshes{}",
             secondsSince(start), scene->vertices.size(), scene->indices.size() / 3, scene->primitives.size(),
             scene->meshes.size(),
             skippedPrimitives ? std::format(" ({} primitives skipped)", skippedPrimitives) : std::string());

    // --- scene graph ------------------------------------------------------------------------
    const cgltf_scene* root = data->scene ? data->scene : (data->scenes_count > 0 ? &data->scenes[0] : nullptr);
    if (root) {
        for (cgltf_size i = 0; i < root->nodes_count; ++i) visitNode(*scene, data, root->nodes[i]);
    } else {
        // No scene defined: treat every parentless node as a root.
        for (cgltf_size i = 0; i < data->nodes_count; ++i)
            if (!data->nodes[i].parent) visitNode(*scene, data, &data->nodes[i]);
    }
    if (scene->instances.empty()) SPZ_FATAL("'{}' contains no renderable geometry", path.string());
    computeMaterialUvScale(*scene);

    uint32_t mirrored = 0;
    for (const Instance& inst : scene->instances) mirrored += inst.flipWinding ? 1 : 0;
    LOG_INFO("scene", "Scene graph: {} mesh nodes, {} instances ({} mirrored), {} cameras, {} lights, bounds ({:.1f}, {:.1f}, {:.1f})"
             " .. ({:.1f}, {:.1f}, {:.1f})",
             scene->meshInstances.size(), scene->instances.size(), mirrored, scene->cameras.size(), scene->lights.size(), scene->bounds.min.x,
             scene->bounds.min.y, scene->bounds.min.z, scene->bounds.max.x, scene->bounds.max.y, scene->bounds.max.z);

    // --- textures: decode, mips, compression (parallel, cached) ------------------------------
    loadSceneTextures(*scene, options.textures);
    core::setCurrentThreadName("main");

    LOG_INFO("scene", "Scene loaded in {:.2f} s: {} materials, {} textures, {} images", secondsSince(startTotal),
             scene->materials.size(), scene->textures.size(), scene->images.size());
    return scene;
}

} // namespace scene
