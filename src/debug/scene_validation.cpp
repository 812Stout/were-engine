#include "debug/scene_validation.h"

#include "scene/scene.h"
#include "scene/scene_loader.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace dbg {

namespace {

struct Report {
    int errors = 0, warnings = 0;
    std::map<std::string, uint64_t> counts; // problem -> occurrences
    std::map<std::string, std::string> examples;
    void error(const std::string& what, const std::string& example) { add("ERROR " + what, example, true); }
    void warn(const std::string& what, const std::string& example) { add("WARN  " + what, example, false); }
    void add(const std::string& key, const std::string& example, bool isError) {
        if (counts[key]++ == 0) examples[key] = example;
        (isError ? errors : warnings)++;
    }
};

bool finite3(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool finite4(const glm::vec4& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w); }

uint64_t blockBytes(scene::TextureFormat f) {
    switch (f) {
    case scene::TextureFormat::BC1: return 8;
    case scene::TextureFormat::BC3:
    case scene::TextureFormat::BC5:
    case scene::TextureFormat::BC7: return 16;
    default: return 0;
    }
}

} // namespace

int runSceneValidation(const std::filesystem::path& scenePath, bool inferTransmission) {
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<scene::Scene> loaded;
    try {
        // The engine's texture settings on the RTX 5060 Ti (no size cap, BC5 / BC7 supported), without
        // the on-disk cache: textures are decoded so the loaders' alpha / glass classification runs
        // exactly as in the engine.
        scene::SceneLoadOptions options;
        options.inferTransmission = inferTransmission;
        options.textures.maxTextureSize = 0;
        options.textures.useCache = false;
        options.textures.compress = false; // decoding only: the classification reads the source pixels either way
        options.textures.bc7Supported = true;
        options.textures.bc5Supported = true;
        loaded = scene::loadScene(scenePath, options);
    } catch (const std::exception& e) {
        std::printf("SCENECHECK %s: failed to load: %s\n", scenePath.string().c_str(), e.what());
        return 2;
    }
    const scene::Scene& s = *loaded;
    Report r;
    char buf[512];

    // --- primitives: index ranges (BLAS maxVertex contract and the hit shaders' vertex reads) ----
    uint64_t degenerate = 0, duplicateIndex = 0, nonOpaqueTriangles = 0, transmissiveTriangles = 0, blendTriangles = 0;
    for (size_t p = 0; p < s.primitives.size(); ++p) {
        const scene::Primitive& prim = s.primitives[p];
        std::snprintf(buf, sizeof(buf), "primitive %zu (firstIndex %u, %u indices, vertexOffset %u, %u vertices, material %d)", p,
                      prim.firstIndex, prim.indexCount, prim.vertexOffset, prim.vertexCount, prim.material);
        const std::string where = buf;
        if (prim.indexCount % 3 != 0) r.error("index count not a multiple of 3", where);
        if (static_cast<uint64_t>(prim.firstIndex) + prim.indexCount > s.indices.size()) {
            r.error("index range beyond the index buffer", where);
            continue;
        }
        if (static_cast<uint64_t>(prim.vertexOffset) + prim.vertexCount > s.vertices.size()) {
            r.error("vertex range beyond the vertex buffer", where);
            continue;
        }
        if (prim.vertexCount == 0 && prim.indexCount > 0) r.error("indices without vertices", where);
        if (prim.material < -1 || prim.material >= static_cast<int>(s.materials.size()))
            r.error("material index out of range (GPU material buffer read out of bounds)", where);
        const scene::Material* m = prim.material >= 0 && prim.material < static_cast<int>(s.materials.size()) ? &s.materials[prim.material] : nullptr;
        const bool nonOpaque = m && (m->alphaMode != scene::AlphaMode::Opaque || m->transmission > 0.0f);
        for (uint32_t t = 0; t + 2 < prim.indexCount; t += 3) {
            uint32_t idx[3];
            bool inRange = true;
            for (int k = 0; k < 3; ++k) {
                idx[k] = s.indices[prim.firstIndex + t + k];
                if (idx[k] >= prim.vertexCount) inRange = false;
            }
            if (!inRange) {
                std::snprintf(buf, sizeof(buf), "%s, triangle %u indices %u %u %u", where.c_str(), t / 3, idx[0], idx[1], idx[2]);
                r.error("vertex index >= primitive vertex count (violates the BLAS maxVertex; shaders read another primitive's or no vertex)", buf);
                continue;
            }
            if (idx[0] == idx[1] || idx[1] == idx[2] || idx[0] == idx[2]) ++duplicateIndex;
            const glm::vec3 a = s.vertices[prim.vertexOffset + idx[0]].position, b = s.vertices[prim.vertexOffset + idx[1]].position,
                            c = s.vertices[prim.vertexOffset + idx[2]].position;
            if (!(glm::length(glm::cross(b - a, c - a)) > 0.0f)) ++degenerate;
            if (nonOpaque) ++nonOpaqueTriangles;
            if (m && m->transmission > 0.0f) ++transmissiveTriangles;
            if (m && m->alphaMode == scene::AlphaMode::Blend) ++blendTriangles;
        }
    }

    // --- vertices ----------------------------------------------------------------------------
    uint64_t zeroNormals = 0, hugeUv = 0;
    for (size_t v = 0; v < s.vertices.size(); ++v) {
        const scene::Vertex& x = s.vertices[v];
        std::snprintf(buf, sizeof(buf), "vertex %zu position (%g, %g, %g) normal (%g, %g, %g) uv (%g, %g)", v, x.position.x, x.position.y, x.position.z,
                      x.normal.x, x.normal.y, x.normal.z, x.uv.x, x.uv.y);
        if (!finite3(x.position)) r.error("non-finite vertex position (BLAS input, ray origins)", buf);
        else if (glm::length(x.position) > 1e6f) r.warn("vertex position beyond 1e6 units", buf);
        if (!finite3(x.normal)) r.error("non-finite vertex normal (becomes a NaN ray direction)", buf);
        else if (!(glm::dot(x.normal, x.normal) > 1e-12f)) ++zeroNormals;
        if (!finite4(x.tangent)) r.error("non-finite vertex tangent", buf);
        if (!std::isfinite(x.uv.x) || !std::isfinite(x.uv.y)) r.error("non-finite texture coordinate", buf);
        else if (std::abs(x.uv.x) > 1e5f || std::abs(x.uv.y) > 1e5f) ++hugeUv;
    }

    // --- materials and textures --------------------------------------------------------------
    const int textureCount = static_cast<int>(s.textures.size());
    for (size_t i = 0; i < s.materials.size(); ++i) {
        const scene::Material& m = s.materials[i];
        std::snprintf(buf, sizeof(buf), "material %zu '%s'", i, m.name.c_str());
        for (int t : {m.baseColorTexture, m.normalTexture, m.metallicRoughnessTexture, m.emissiveTexture, m.occlusionTexture, m.heightTexture})
            if (t < -1 || t >= textureCount) r.error("material texture index out of range", buf);
        if (!finite4(m.baseColorFactor) || !finite3(m.emissiveFactor) || !std::isfinite(m.metallicFactor) || !std::isfinite(m.roughnessFactor) ||
            !std::isfinite(m.normalScale) || !std::isfinite(m.emissiveStrength) || !std::isfinite(m.alphaCutoff) || !std::isfinite(m.transmission) ||
            !std::isfinite(m.ior) || !std::isfinite(m.thickness) || !std::isfinite(m.attenuationDistance) || !finite3(m.attenuationColor))
            r.error("non-finite material parameter", buf);
        if (m.alphaCutoff < 0.0f || m.alphaCutoff > 1.0f) r.warn("alpha cutoff outside 0..1", buf);
        if (m.transmission > 0.0f && m.ior < 1.0f) r.warn("transmissive material with IOR below 1", buf);
        if (m.roughnessFactor < 0.0f || m.roughnessFactor > 1.0f || m.metallicFactor < 0.0f || m.metallicFactor > 1.0f)
            r.warn("roughness / metallic factor outside 0..1", buf);
        if (glm::any(glm::lessThan(m.baseColorFactor, glm::vec4(0.0f)))) r.warn("negative base colour factor", buf);
    }
    for (size_t i = 0; i < s.textures.size(); ++i) {
        const scene::Texture& t = s.textures[i];
        std::snprintf(buf, sizeof(buf), "texture %zu '%s' image %d", i, t.name.c_str(), t.image);
        if (t.image < -1 || t.image >= static_cast<int>(s.images.size())) r.error("texture image index out of range", buf);
    }
    uint64_t imageBytes = 0;
    for (size_t i = 0; i < s.images.size(); ++i) {
        const scene::Image& im = s.images[i];
        if (!im.loaded) continue;
        imageBytes += im.data.size();
        std::snprintf(buf, sizeof(buf), "image %zu '%s' %ux%u format %d, %zu mips, %zu bytes", i, im.name.c_str(), im.width, im.height,
                      static_cast<int>(im.format), im.mips.size(), im.data.size());
        if (im.width == 0 || im.height == 0 || im.mips.empty()) r.error("loaded image without size or mips", buf);
        for (size_t l = 0; l < im.mips.size(); ++l) {
            const scene::MipLevel& mip = im.mips[l];
            if (mip.offset + mip.size > im.data.size()) {
                r.error("mip level beyond the image data (upload reads out of bounds)", buf);
                break;
            }
            const uint64_t bb = blockBytes(im.format);
            const uint64_t expected = bb ? ((mip.width + 3) / 4) * static_cast<uint64_t>((mip.height + 3) / 4) * bb
                                         : static_cast<uint64_t>(mip.width) * mip.height * 4;
            if (mip.size != expected) {
                std::snprintf(buf, sizeof(buf), "image %zu '%s' mip %zu %ux%u: %llu bytes, expected %llu", i, im.name.c_str(), l, mip.width, mip.height,
                              static_cast<unsigned long long>(mip.size), static_cast<unsigned long long>(expected));
                r.error("mip level size does not match its dimensions and format", buf);
            }
            const uint32_t ew = std::max(1u, im.width >> l), eh = std::max(1u, im.height >> l);
            if (mip.width != ew || mip.height != eh) r.warn("mip dimensions not the halved top level", buf);
        }
    }

    // --- meshes and instances (TLAS custom index = mesh.firstPrimitive, 24 bits) -------------
    for (size_t i = 0; i < s.meshes.size(); ++i) {
        const scene::Mesh& m = s.meshes[i];
        std::snprintf(buf, sizeof(buf), "mesh %zu '%s' primitives %u..+%u", i, m.name.c_str(), m.firstPrimitive, m.primitiveCount);
        if (static_cast<uint64_t>(m.firstPrimitive) + m.primitiveCount > s.primitives.size()) r.error("mesh primitive range beyond the primitives", buf);
        if (m.firstPrimitive + m.primitiveCount >= (1u << 24)) r.error("primitive index exceeds the 24-bit instance custom index", buf);
    }
    uint64_t mirrored = 0;
    for (size_t i = 0; i < s.meshInstances.size(); ++i) {
        const scene::MeshInstance& mi = s.meshInstances[i];
        std::snprintf(buf, sizeof(buf), "mesh instance %zu '%s' mesh %u", i, mi.name.c_str(), mi.mesh);
        if (mi.mesh >= s.meshes.size()) {
            r.error("instance mesh index out of range", buf);
            continue;
        }
        bool finite = true;
        for (int c = 0; c < 4; ++c) finite = finite && finite4(mi.world[c]);
        if (!finite) {
            r.error("non-finite instance transform (TLAS input)", buf);
            continue;
        }
        const float det = glm::determinant(glm::mat3(mi.world));
        if (!(std::abs(det) > 1e-12f)) r.error("singular instance transform (zero scale: degenerate BLAS instance, NaN normals)", buf);
        if (det < 0.0f) ++mirrored;
    }

    // --- material classification (what the GPU treats as cut-out, glass or untextured) --------
    {
        std::string masked, glass, untextured;
        for (const scene::Material& m : s.materials) {
            std::string texture = "-";
            if (m.baseColorTexture >= 0 && m.baseColorTexture < textureCount) {
                const int image = s.textures[static_cast<size_t>(m.baseColorTexture)].image;
                if (image >= 0 && image < static_cast<int>(s.images.size())) texture = s.images[static_cast<size_t>(image)].path.filename().string();
            }
            if (m.alphaMode == scene::AlphaMode::Mask) masked += "\n    " + m.name + " (" + texture + ")";
            if (m.transmission > 0.0f) glass += "\n    " + m.name + " (" + texture + ")";
            if (m.baseColorTexture < 0) untextured += " " + m.name;
        }
        std::printf("SCENECHECK alpha-tested materials:%s\n", masked.empty() ? " none" : masked.c_str());
        std::printf("SCENECHECK transmissive materials:%s\n", glass.empty() ? " none" : glass.c_str());
        std::printf("SCENECHECK materials without a base colour texture:%s\n", untextured.empty() ? " none" : untextured.c_str());
    }

    // --- report ------------------------------------------------------------------------------
    uint64_t alphaMask = 0, alphaBlend = 0, transmissive = 0, doubleSided = 0, emissive = 0;
    for (const scene::Material& m : s.materials) {
        alphaMask += m.alphaMode == scene::AlphaMode::Mask;
        alphaBlend += m.alphaMode == scene::AlphaMode::Blend;
        transmissive += m.transmission > 0.0f;
        doubleSided += m.doubleSided;
        emissive += glm::dot(m.emissiveFactor, m.emissiveFactor) > 0.0f;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("SCENECHECK %s: %zu vertices, %zu triangles, %zu primitives, %zu meshes, %zu mesh instances (%llu mirrored), %zu materials "
                "(%llu alpha-masked, %llu blended, %llu transmissive, %llu double-sided, %llu emissive), %zu textures, %zu images (%.0f MiB CPU), "
                "bounds (%.1f, %.1f, %.1f) .. (%.1f, %.1f, %.1f); %.0f ms\n",
                scenePath.filename().string().c_str(), s.vertices.size(), s.indices.size() / 3, s.primitives.size(), s.meshes.size(), s.meshInstances.size(),
                static_cast<unsigned long long>(mirrored), s.materials.size(), static_cast<unsigned long long>(alphaMask),
                static_cast<unsigned long long>(alphaBlend), static_cast<unsigned long long>(transmissive), static_cast<unsigned long long>(doubleSided),
                static_cast<unsigned long long>(emissive), s.textures.size(), s.images.size(), static_cast<double>(imageBytes) / 1048576.0, s.bounds.min.x,
                s.bounds.min.y, s.bounds.min.z, s.bounds.max.x, s.bounds.max.y, s.bounds.max.z, ms);
    std::printf("SCENECHECK triangles: %llu non-opaque (any-hit shader), %llu transmissive, %llu blended, %llu degenerate (zero area), %llu with a "
                "repeated index; %llu vertices with a zero normal, %llu with |uv| > 1e5\n",
                static_cast<unsigned long long>(nonOpaqueTriangles), static_cast<unsigned long long>(transmissiveTriangles),
                static_cast<unsigned long long>(blendTriangles), static_cast<unsigned long long>(degenerate), static_cast<unsigned long long>(duplicateIndex),
                static_cast<unsigned long long>(zeroNormals), static_cast<unsigned long long>(hugeUv));
    for (const auto& [key, n] : r.counts)
        std::printf("SCENECHECK %s: %llu x, e.g. %s\n", key.c_str(), static_cast<unsigned long long>(n), r.examples[key].c_str());
    std::printf("SCENECHECK result: %d errors, %d warnings\n", r.errors, r.warnings);
    return r.errors > 0 ? 1 : 0;
}

} // namespace dbg
