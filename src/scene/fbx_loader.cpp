// FBX scene loading with OpenFBX, producing the same scene::Scene the glTF loader does.
//
// Written for the Amazon Lumberyard Bistro (Bistro_v5_2): metal-rough PBR textures as DDS files
// (BaseColor with opacity in alpha, Specular = unused / roughness / metalness in R / G / B,
// DirectX normal maps, Emissive), centimetre units. Conversions:
//   units        FBX UnitScaleFactor (centimetres per unit) -> metres
//   up axis      the GlobalSettings up axis -> +Y
//   UVs          FBX v grows upwards -> v = 1 - v
//   normal maps  DirectX convention (green = -v): tangent frames are generated with the
//                bitangent sign flipped, which is the same as inverting green
//   textures     paths from the FBX are resolved by file name against the scene folder and its
//                Textures/ subfolder; missing slots are completed with Bistro's naming scheme
//                (<name>_BaseColor -> <name>_Normal / _Specular / _Emissive)
//   alpha        decided after the textures are loaded: base colour textures with cut-out alpha
//                become alpha-tested (MASK, double-sided), mostly partial alpha (glass) BLEND
// Meshes that share an FBX geometry and material list share one scene::Mesh (one BLAS).
#include "scene/scene_loader.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/parallel.h"
#include "debug/cpu_profiler.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <ofbx.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <map>
#include <unordered_map>

namespace scene {

namespace {

using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string dataViewString(const ofbx::DataView& view) {
    char buffer[1024] = {};
    view.toString(buffer);
    return buffer;
}

glm::dmat4 toMat4(const ofbx::DMatrix& m) {
    glm::dmat4 out;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) out[c][r] = m.m[c * 4 + r];
    return out;
}

// Texture file lookup by name in the scene folder and its Textures/ folder (case-insensitive on
// Windows anyway). FBX files usually carry the author's absolute paths.
class TextureResolver {
public:
    explicit TextureResolver(const std::filesystem::path& sceneDir) {
        for (const std::filesystem::path& dir : {sceneDir, sceneDir / "Textures", sceneDir / "textures"}) {
            std::error_code ec;
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec))
                if (entry.is_regular_file()) m_files.emplace(lower(entry.path().filename().string()), entry.path());
        }
    }
    std::filesystem::path find(const std::string& fileName) const {
        if (fileName.empty()) return {};
        std::string name = fileName;
        std::replace(name.begin(), name.end(), '\\', '/');
        const std::filesystem::path p(name);
        const auto it = m_files.find(lower(p.filename().string()));
        if (it != m_files.end()) return it->second;
        // Same stem with another extension (e.g. .tga referenced, .dds shipped).
        const std::string stem = lower(p.stem().string());
        for (const char* ext : {".dds", ".png", ".tga", ".jpg"}) {
            const auto alt = m_files.find(stem + ext);
            if (alt != m_files.end()) return alt->second;
        }
        return {};
    }
    std::filesystem::path sibling(const std::filesystem::path& baseColor, const char* suffix) const {
        const std::string stem = baseColor.stem().string();
        const size_t pos = lower(stem).rfind("_basecolor");
        if (pos == std::string::npos) return {};
        return find(stem.substr(0, pos) + suffix + baseColor.extension().string());
    }

private:
    std::unordered_map<std::string, std::filesystem::path> m_files;
};

struct VertexKey {
    float data[8];
    bool operator==(const VertexKey& o) const { return std::memcmp(data, o.data, sizeof(data)) == 0; }
};
struct VertexKeyHash {
    size_t operator()(const VertexKey& k) const {
        size_t h = 1469598103934665603ull;
        const auto* bytes = reinterpret_cast<const uint8_t*>(k.data);
        for (size_t i = 0; i < sizeof(k.data); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
        return h;
    }
};

// Per-vertex tangents from triangle UV derivatives (Lengyel), w = bitangent handedness.
void generateTangents(Scene& scene, const Primitive& prim, bool directXNormals) {
    Vertex* verts = scene.vertices.data() + prim.vertexOffset;
    const uint32_t* idx = scene.indices.data() + prim.firstIndex;
    std::vector<glm::vec3> tan(prim.vertexCount, glm::vec3(0.0f)), bit(prim.vertexCount, glm::vec3(0.0f));
    for (uint32_t i = 0; i + 2 < prim.indexCount; i += 3) {
        const Vertex& a = verts[idx[i]];
        const Vertex& b = verts[idx[i + 1]];
        const Vertex& c = verts[idx[i + 2]];
        const glm::vec3 e1 = b.position - a.position, e2 = c.position - a.position;
        const glm::vec2 d1 = b.uv - a.uv, d2 = c.uv - a.uv;
        const float det = d1.x * d2.y - d2.x * d1.y;
        if (std::abs(det) < 1e-12f) continue;
        const float r = 1.0f / det;
        const glm::vec3 t = (e1 * d2.y - e2 * d1.y) * r;
        const glm::vec3 bt = (e2 * d1.x - e1 * d2.x) * r;
        for (int k = 0; k < 3; ++k) {
            tan[idx[i + k]] += t;
            bit[idx[i + k]] += bt;
        }
    }
    for (uint32_t v = 0; v < prim.vertexCount; ++v) {
        const glm::vec3 n = verts[v].normal;
        glm::vec3 t = tan[v] - n * glm::dot(n, tan[v]);
        const float len = glm::length(t);
        if (len < 1e-8f) {
            verts[v].tangent = glm::vec4(0.0f);
            continue;
        }
        t /= len;
        float w = glm::dot(glm::cross(n, t), bit[v]) < 0.0f ? -1.0f : 1.0f;
        // The shaders build B = cross(N, T) * w and expect green = +v after the loader's v flip
        // (glTF). A DirectX map stores green the other way round.
        if (directXNormals) w = -w;
        verts[v].tangent = glm::vec4(t, w);
    }
}

} // namespace

std::unique_ptr<Scene> loadFbxScene(const std::filesystem::path& path, const SceneLoadOptions& options) {
    const Clock::time_point startTotal = Clock::now();
    LOG_INFO("scene", "Loading '{}' (FBX)", path.string());
    if (!std::filesystem::exists(path)) SPZ_FATAL("Scene file not found: '{}'", path.string());

    // --- parse ------------------------------------------------------------------------------
    Clock::time_point start = Clock::now();
    std::vector<uint8_t> bytes;
    {
        CPU_PROFILE_SCOPE("Read FBX");
        FILE* file = std::fopen(path.string().c_str(), "rb");
        if (!file) SPZ_FATAL("Cannot open '{}'", path.string());
        std::fseek(file, 0, SEEK_END);
        bytes.resize(static_cast<size_t>(std::ftell(file)));
        std::fseek(file, 0, SEEK_SET);
        const size_t read = std::fread(bytes.data(), 1, bytes.size(), file);
        std::fclose(file);
        if (read != bytes.size()) SPZ_FATAL("Short read on '{}'", path.string());
    }
    const ofbx::LoadFlags flags = ofbx::LoadFlags::IGNORE_BLEND_SHAPES | ofbx::LoadFlags::IGNORE_SKIN |
                                  ofbx::LoadFlags::IGNORE_BONES | ofbx::LoadFlags::IGNORE_ANIMATIONS |
                                  ofbx::LoadFlags::IGNORE_POSES | ofbx::LoadFlags::IGNORE_VIDEOS |
                                  ofbx::LoadFlags::IGNORE_LIMBS | ofbx::LoadFlags::IGNORE_CAMERAS;
    ofbx::IScene* fbx = nullptr;
    {
        CPU_PROFILE_SCOPE("Parse FBX");
        fbx = ofbx::load(bytes.data(), bytes.size(), static_cast<ofbx::u16>(flags));
    }
    if (!fbx) SPZ_FATAL("Failed to parse '{}': {}", path.string(), ofbx::getError());
    struct Guard {
        ofbx::IScene* scene;
        ~Guard() { scene->destroy(); }
    } guard{fbx};
    bytes.clear();
    bytes.shrink_to_fit();

    const ofbx::GlobalSettings* settings = fbx->getGlobalSettings();
    const double unitScale = (settings && settings->UnitScaleFactor > 0.0f ? settings->UnitScaleFactor : 1.0) * 0.01;
    glm::dmat4 axisFix(1.0);
    if (settings && settings->UpAxis == ofbx::UpVector_AxisZ) // Z up -> Y up
        axisFix = glm::dmat4(glm::dvec4(1, 0, 0, 0), glm::dvec4(0, 0, -1, 0), glm::dvec4(0, 1, 0, 0), glm::dvec4(0, 0, 0, 1));
    const glm::dmat4 root = glm::scale(axisFix, glm::dvec3(unitScale));
    LOG_INFO("scene", "Parsed FBX in {:.2f} s: {} meshes, {} lights, unit scale {} cm, up axis {}", secondsSince(start),
             fbx->getMeshCount(), fbx->getLightCount(), settings ? settings->UnitScaleFactor : 1.0f,
             settings ? static_cast<int>(settings->UpAxis) : 1);

    auto scene = std::make_unique<Scene>();
    scene->sourcePath = path;
    const TextureResolver resolver(path.parent_path());

    // Lights. FBX lights shine down their local -Y axis. Directional -> the sun (its colour and
    // strength still come from the HDR environment by default); point and spot -> point lights
    // with intensity 0, i.e. the renderer's adjustable default, because FBX intensities have no
    // fixed physical unit.
    for (int i = 0; i < fbx->getLightCount(); ++i) {
        const ofbx::Light* src = fbx->getLight(i);
        const glm::dmat4 w = root * toMat4(src->getGlobalTransform());
        Light light;
        light.name = src->name[0] ? src->name : std::format("light_{}", i);
        light.position = glm::vec3(w[3]);
        light.direction = glm::normalize(-glm::vec3(w[1]));
        light.color = glm::vec3(src->getColor().r, src->getColor().g, src->getColor().b);
        light.intensity = 0.0f;
        switch (src->getLightType()) {
        case ofbx::Light::LightType::DIRECTIONAL: light.type = LightType::Directional; break;
        case ofbx::Light::LightType::SPOT: light.type = LightType::Spot; break;
        case ofbx::Light::LightType::POINT: light.type = LightType::Point; break;
        default: continue;
        }
        scene->lights.push_back(light);
    }

    // --- materials and textures ---------------------------------------------------------------
    std::map<std::filesystem::path, int> imageIndex;
    const auto textureFor = [&](const std::filesystem::path& file, bool srgb, bool normal) -> int {
        if (file.empty()) return -1;
        auto it = imageIndex.find(file);
        int image = 0;
        if (it == imageIndex.end()) {
            Image img;
            img.path = file;
            img.name = file.filename().string();
            img.srgb = srgb;
            img.normalMap = normal;
            img.used = true;
            image = static_cast<int>(scene->images.size());
            scene->images.push_back(img);
            imageIndex.emplace(file, image);
            Texture texture;
            texture.name = img.name;
            texture.image = image;
            scene->textures.push_back(texture);
        } else {
            image = it->second;
        }
        return image; // textures and images are 1:1 here
    };
    std::unordered_map<const ofbx::Material*, int> materialIndex;
    uint32_t unresolved = 0, completed = 0;
    const auto materialFor = [&](const ofbx::Material* src) -> int {
        if (!src) return -1;
        const auto it = materialIndex.find(src);
        if (it != materialIndex.end()) return it->second;
        Material material;
        material.name = src->name[0] ? src->name : std::format("material_{}", scene->materials.size());
        const auto texturePath = [&](ofbx::Texture::TextureType type) -> std::filesystem::path {
            const ofbx::Texture* texture = src->getTexture(type);
            if (!texture) return {};
            std::string file = dataViewString(texture->getRelativeFileName());
            if (file.empty()) file = dataViewString(texture->getFileName());
            const std::filesystem::path found = resolver.find(file);
            if (found.empty() && !file.empty()) ++unresolved;
            return found;
        };
        const std::filesystem::path base = texturePath(ofbx::Texture::DIFFUSE);
        std::filesystem::path normal = texturePath(ofbx::Texture::NORMAL);
        std::filesystem::path specular = texturePath(ofbx::Texture::SPECULAR);
        std::filesystem::path emissive = texturePath(ofbx::Texture::EMISSIVE);
        if (!base.empty()) {
            if (normal.empty() && !(normal = resolver.sibling(base, "_Normal")).empty()) ++completed;
            if (specular.empty() && !(specular = resolver.sibling(base, "_Specular")).empty()) ++completed;
            if (emissive.empty() && !(emissive = resolver.sibling(base, "_Emissive")).empty()) ++completed;
        }
        const ofbx::Color diffuse = src->getDiffuseColor();
        material.baseColorFactor = base.empty() ? glm::vec4(diffuse.r, diffuse.g, diffuse.b, 1.0f) : glm::vec4(1.0f);
        material.baseColorTexture = textureFor(base, true, false);
        material.normalTexture = textureFor(normal, false, true);
        // Specular texture: G roughness, B metalness (glTF metallic-roughness layout). Its R channel
        // is not occlusion: it is 0 in all 201 Bistro specular maps (measured 2026-12-09), which as
        // AO removed all ambient and environment light from the rasterized Bistro. No occlusion map.
        material.metallicRoughnessTexture = textureFor(specular, false, false);
        material.occlusionTexture = -1;
        if (specular.empty()) {
            material.metallicFactor = 0.0f;
            material.roughnessFactor = 0.8f;
        }
        material.emissiveTexture = textureFor(emissive, true, false);
        if (!emissive.empty()) {
            const ofbx::Color e = src->getEmissiveColor();
            const double factor = src->getEmissiveFactor();
            const glm::vec3 color(e.r, e.g, e.b);
            material.emissiveFactor = (color.r + color.g + color.b > 0.0f && factor > 0.0) ? color * static_cast<float>(factor)
                                                                                         : glm::vec3(1.0f);
            // Photometric calibration of the uncalibrated FBX emission (a texture value of 1 = 1 renderer unit
            // = 5333 cd/m^2). Lamp parts - bulbs, lantern and street-light glass, string lights - stay at that
            // level (a 600 lm source behind a ~3 dm^2 frosted globe is ~6,000 cd/m^2). Back-lit shop signs are
            // typically 200-1,000 cd/m^2: they are scaled to 500 cd/m^2 at full texture value.
            std::string lower = material.name;
            for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (lower.find("sign") != std::string::npos) material.emissiveFactor *= 500.0f / (128000.0f / 24.0f);
        }
        const int index = static_cast<int>(scene->materials.size());
        scene->materials.push_back(material);
        materialIndex.emplace(src, index);
        return index;
    };

    // --- geometry -------------------------------------------------------------------------------
    start = Clock::now();
    std::map<std::pair<const ofbx::Geometry*, std::vector<int>>, uint32_t> sharedMeshes;
    uint64_t sourceTriangles = 0;
    std::vector<int> triIndices;
    for (int m = 0; m < fbx->getMeshCount(); ++m) {
        CPU_PROFILE_SCOPE("Build FBX Mesh");
        const ofbx::Mesh* src = fbx->getMesh(m);
        const ofbx::GeometryData& geom = src->getGeometryData();
        const ofbx::Vec3Attributes positions = geom.getPositions();
        if (!geom.hasVertices() || positions.count == 0) continue;
        const ofbx::Vec3Attributes normals = geom.getNormals();
        const ofbx::Vec2Attributes uvs = geom.getUVs(0);
        const ofbx::Vec4Attributes colors = geom.getColors();

        std::vector<int> materials;
        for (int p = 0; p < geom.getPartitionCount(); ++p)
            materials.push_back(materialFor(p < src->getMaterialCount() ? src->getMaterial(p) : nullptr));
        const auto key = std::make_pair(src->getGeometry(), materials);
        uint32_t meshIndex = 0;
        const auto shared = src->getGeometry() ? sharedMeshes.find(key) : sharedMeshes.end();
        if (shared != sharedMeshes.end()) {
            meshIndex = shared->second;
        } else {
            Mesh mesh;
            mesh.name = src->name[0] ? src->name : std::format("mesh_{}", m);
            mesh.firstPrimitive = static_cast<uint32_t>(scene->primitives.size());
            for (int p = 0; p < geom.getPartitionCount(); ++p) {
                const ofbx::GeometryPartition partition = geom.getPartition(p);
                if (partition.triangles_count <= 0) continue;
                Primitive prim;
                prim.vertexOffset = static_cast<uint32_t>(scene->vertices.size());
                prim.firstIndex = static_cast<uint32_t>(scene->indices.size());
                prim.material = materials[static_cast<size_t>(p)];
                std::unordered_map<VertexKey, uint32_t, VertexKeyHash> unique;
                unique.reserve(static_cast<size_t>(partition.triangles_count) * 2);
                triIndices.resize(static_cast<size_t>(std::max(partition.max_polygon_triangles, 1)) * 3);
                for (int poly = 0; poly < partition.polygon_count; ++poly) {
                    const uint32_t count = ofbx::triangulate(geom, partition.polygons[poly], triIndices.data());
                    for (uint32_t c = 0; c < count; ++c) {
                        const int corner = triIndices[c];
                        const ofbx::Vec3 p3 = positions.get(corner);
                        const ofbx::Vec3 n3 = normals.values ? normals.get(corner) : ofbx::Vec3{0, 1, 0};
                        const ofbx::Vec2 uv = uvs.values ? uvs.get(corner) : ofbx::Vec2{0, 0};
                        VertexKey k{{static_cast<float>(p3.x), static_cast<float>(p3.y), static_cast<float>(p3.z),
                                     static_cast<float>(n3.x), static_cast<float>(n3.y), static_cast<float>(n3.z),
                                     static_cast<float>(uv.x), 1.0f - static_cast<float>(uv.y)}};
                        auto [it, inserted] = unique.emplace(k, static_cast<uint32_t>(scene->vertices.size()) - prim.vertexOffset);
                        if (inserted) {
                            Vertex v{};
                            v.position = glm::vec3(k.data[0], k.data[1], k.data[2]);
                            const glm::vec3 n(k.data[3], k.data[4], k.data[5]);
                            v.normal = glm::dot(n, n) > 1e-12f ? glm::normalize(n) : glm::vec3(0, 1, 0);
                            v.uv = glm::vec2(k.data[6], k.data[7]);
                            v.color = 0xffffffffu;
                            if (colors.values) {
                                const ofbx::Vec4 col = colors.get(corner);
                                const auto byte = [](float x) {
                                    return static_cast<uint32_t>(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f);
                                };
                                v.color = byte(col.x) | (byte(col.y) << 8) | (byte(col.z) << 16) | (byte(col.w) << 24);
                            }
                            scene->vertices.push_back(v);
                            prim.bounds.expand(v.position);
                        }
                        scene->indices.push_back(it->second);
                    }
                    sourceTriangles += count / 3;
                }
                prim.vertexCount = static_cast<uint32_t>(scene->vertices.size()) - prim.vertexOffset;
                prim.indexCount = static_cast<uint32_t>(scene->indices.size()) - prim.firstIndex;
                if (prim.indexCount == 0) {
                    scene->vertices.resize(prim.vertexOffset);
                    continue;
                }
                // Bistro's normal maps use the DirectX convention (see the file comment).
                generateTangents(*scene, prim, true);
                scene->primitives.push_back(prim);
                ++mesh.primitiveCount;
            }
            if (mesh.primitiveCount == 0) continue;
            meshIndex = static_cast<uint32_t>(scene->meshes.size());
            scene->meshes.push_back(mesh);
            if (src->getGeometry()) sharedMeshes.emplace(key, meshIndex);
        }

        // --- instance: global transform * geometric (pivot) transform, converted to metres / Y up.
        const glm::dmat4 world = root * toMat4(src->getGlobalTransform()) * toMat4(src->getGeometricMatrix());
        const glm::mat4 worldF(world);
        const Mesh& mesh = scene->meshes[meshIndex];
        scene->meshInstances.push_back({meshIndex, worldF, mesh.name});
        const bool mirrored = glm::determinant(glm::dmat3(world)) < 0.0;
        for (uint32_t p = 0; p < mesh.primitiveCount; ++p) {
            Instance inst;
            inst.primitive = mesh.firstPrimitive + p;
            inst.mesh = meshIndex;
            inst.world = worldF;
            inst.flipWinding = mirrored;
            inst.worldBounds = scene->primitives[inst.primitive].bounds.transformed(worldF);
            scene->bounds.expand(inst.worldBounds);
            scene->instances.push_back(inst);
        }
    }
    if (scene->instances.empty()) SPZ_FATAL("'{}' contains no renderable geometry", path.string());
    LOG_INFO("scene", "Built FBX geometry in {:.2f} s: {} vertices, {} triangles, {} primitives in {} meshes ({} instances), "
             "{} materials, {} textures ({} completed by name, {} unresolved paths)",
             secondsSince(start), scene->vertices.size(), scene->indices.size() / 3, scene->primitives.size(),
             scene->meshes.size(), scene->meshInstances.size(), scene->materials.size(), scene->images.size(), completed,
             unresolved);
    (void)sourceTriangles;
    computeMaterialUvScale(*scene);
    LOG_INFO("scene", "Scene graph: {} mesh nodes, {} instances, bounds ({:.1f}, {:.1f}, {:.1f}) .. ({:.1f}, {:.1f}, {:.1f}) m",
             scene->meshInstances.size(), scene->instances.size(), scene->bounds.min.x, scene->bounds.min.y,
             scene->bounds.min.z, scene->bounds.max.x, scene->bounds.max.y, scene->bounds.max.z);

    // --- textures, then alpha modes from the base colour alpha ---------------------------------
    loadSceneTextures(*scene, options.textures);
    core::setCurrentThreadName("main");
    uint32_t masked = 0, blended = 0;
    for (Material& material : scene->materials) {
        if (material.baseColorTexture < 0) continue;
        const Image& image = scene->images[static_cast<size_t>(scene->textures[static_cast<size_t>(material.baseColorTexture)].image)];
        AlphaCoverage coverage;
        if (!measureAlphaCoverage(image, coverage) || coverage.cutout < 0.001) continue;
        if (coverage.partial > 0.5 * coverage.cutout && coverage.partial > 0.2) {
            material.alphaMode = AlphaMode::Blend; // translucent (glass, sheer fabric)
            ++blended;
        } else {
            material.alphaMode = AlphaMode::Mask; // cut-outs (foliage, grilles)
            material.alphaCutoff = 0.5f;
            ++masked;
        }
        material.doubleSided = true;
    }
    LOG_INFO("scene", "Alpha from base colour textures: {} alpha-tested, {} blended materials", masked, blended);
    // Glass: FBX has no transmission data, so it is inferred from material names. Every pane,
    // bottle and drinking glass is a single-layer shell in this content: thin-walled (light keeps
    // its direction, no refraction inside a closed volume that does not exist). Liquids are closed
    // volumes: refracting, with Beer-Lambert absorption. Emissive glass belongs to light fixtures
    // and keeps its fixture handling.
    uint32_t glass = 0, liquids = 0, opaqueWindows = 0;
    // Building windows of an exterior scene: the buildings are shells with nothing behind the panes,
    // so see-through windows show their hollow insides and the sky (2026-11-16). They stay opaque,
    // smooth and reflective, as the asset authors render them; small glass (bottles, signs) and the
    // interior scene's windows (with the street behind them) keep their transmission.
    const bool exteriorScene = lower(path.filename().string()).find("exterior") != std::string::npos;
    if (!options.inferTransmission)
        LOG_WARN("scene", "--glass off: no transmission inferred from material names (glass, bottles and liquids stay opaque, as authored)");
    for (Material& material : scene->materials) {
        if (!options.inferTransmission) break;
        const std::string n = lower(material.name);
        const bool emissive = n.find("emissive") != std::string::npos;
        if (exteriorScene && n.find("master_") != std::string::npos && n.find("glass") != std::string::npos) {
            material.metallicFactor = 0.0f;
            if (n.find("frosted") == std::string::npos) material.roughnessFactor = std::min(material.roughnessFactor, 0.05f);
            ++opaqueWindows;
            continue;
        }
        if (n.find("glass") != std::string::npos && !emissive) {
            material.transmission = 1.0f;
            material.ior = 1.5f;
            material.thinWalled = true;
            material.metallicFactor = 0.0f;
            if (n.find("frosted") != std::string::npos || n.find("frozen") != std::string::npos)
                material.roughnessFactor = std::max(material.roughnessFactor, 0.45f);
            if (material.alphaMode == AlphaMode::Blend) material.alphaMode = AlphaMode::Opaque; // transmission replaces blending
            material.doubleSided = true;
            ++glass;
        } else if (n == "red_wine" || n == "white_wine") {
            material.transmission = 1.0f;
            material.ior = 1.34f;
            material.thinWalled = false;
            material.thickness = 0.05f;
            material.metallicFactor = 0.0f;
            material.roughnessFactor = std::min(material.roughnessFactor, 0.05f);
            material.attenuationColor = n == "red_wine" ? glm::vec3(0.45f, 0.02f, 0.05f) : glm::vec3(0.95f, 0.85f, 0.45f);
            material.attenuationDistance = 0.05f;
            if (material.alphaMode == AlphaMode::Blend) material.alphaMode = AlphaMode::Opaque;
            ++liquids;
        }
    }
    LOG_INFO("scene", "Transmissive materials from names: {} thin glass, {} liquid volumes{}", glass, liquids,
             opaqueWindows ? std::format("; {} exterior window materials kept opaque (reflective)", opaqueWindows) : std::string());
    LOG_INFO("scene", "Scene loaded in {:.2f} s: {} materials, {} textures", secondsSince(startTotal),
             scene->materials.size(), scene->images.size());
    return scene;
}

std::unique_ptr<Scene> loadScene(const std::filesystem::path& path, const SceneLoadOptions& options) {
    const std::string extension = lower(path.extension().string());
    if (extension == ".fbx") return loadFbxScene(path, options);
    return loadGltfScene(path, options);
}

} // namespace scene
