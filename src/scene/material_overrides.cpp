#include "scene/material_overrides.h"

#include "core/log.h"
#include "debug/cpu_profiler.h"
#include "scene/texture_processing.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <stb_image.h> // implementation lives in texture_processing.cpp
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace scene {

namespace {

std::string trim(const std::string& text) {
    const size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

int findMaterial(const std::vector<Material>& materials, const std::string& name) {
    for (size_t i = 0; i < materials.size(); ++i)
        if (materials[i].name == name) return static_cast<int>(i);
    const std::string wanted = lowercase(name);
    for (size_t i = 0; i < materials.size(); ++i)
        if (lowercase(materials[i].name) == wanted) return static_cast<int>(i);
    return -1;
}

// Appends an image and a texture that samples it; returns the texture index.
int appendTexture(Scene& scene, Image&& image, const SamplerDesc& sampler) {
    Texture texture;
    texture.name = image.name;
    texture.image = static_cast<int>(scene.images.size());
    texture.sampler = sampler;
    scene.images.push_back(std::move(image));
    scene.textures.push_back(std::move(texture));
    return static_cast<int>(scene.textures.size() - 1);
}

// --- procedural noise (tileable) ----------------------------------------------------------------

uint32_t hash2(uint32_t x, uint32_t y) {
    uint32_t h = x * 0x9E3779B1u ^ (y + 0x7F4A7C15u) * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

float hashFloat(uint32_t x, uint32_t y) { return static_cast<float>(hash2(x, y) >> 8) * (1.0f / 16777216.0f); }

// Value noise that repeats every 'period' lattice cells.
float valueNoise(float x, float y, uint32_t period) {
    const float fx = std::floor(x), fy = std::floor(y);
    const uint32_t x0 = static_cast<uint32_t>(static_cast<int64_t>(fx) % period + period) % period;
    const uint32_t y0 = static_cast<uint32_t>(static_cast<int64_t>(fy) % period + period) % period;
    const uint32_t x1 = (x0 + 1) % period, y1 = (y0 + 1) % period;
    float tx = x - fx, ty = y - fy;
    tx = tx * tx * (3.0f - 2.0f * tx);
    ty = ty * ty * (3.0f - 2.0f * ty);
    const float a = hashFloat(x0, y0), b = hashFloat(x1, y0), c = hashFloat(x0, y1), d = hashFloat(x1, y1);
    return (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty;
}

float fractalNoise(float u, float v, uint32_t basePeriod, int octaves) {
    float sum = 0.0f, amplitude = 0.5f, total = 0.0f;
    uint32_t period = basePeriod;
    for (int i = 0; i < octaves; ++i) {
        sum += amplitude * valueNoise(u * static_cast<float>(period), v * static_cast<float>(period), period);
        total += amplitude;
        amplitude *= 0.5f;
        period *= 2;
    }
    return sum / total;
}

float smoothstep(float a, float b, float x) {
    const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

uint8_t toByte(float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); }

uint8_t linearToSrgbByte(float l) {
    l = std::clamp(l, 0.0f, 1.0f);
    return toByte(l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f);
}

} // namespace

std::vector<HeightMapAssignment> loadHeightMapSidecar(const std::filesystem::path& file) {
    std::vector<HeightMapAssignment> result;
    std::ifstream in(file);
    if (!in) {
        LOG_WARN("pom", "Cannot read height map list '{}'", file.string());
        return result;
    }
    std::string line;
    int lineNumber = 0;
    while (std::getline(in, line)) {
        ++lineNumber;
        if (const size_t comment = line.find('#'); comment != std::string::npos) line.erase(comment);
        line = trim(line);
        if (line.empty()) continue;
        const size_t equals = line.find('=');
        if (equals == std::string::npos) {
            LOG_WARN("pom", "{}:{}: expected '<material> = <image> [scale]'", file.string(), lineNumber);
            continue;
        }
        HeightMapAssignment assignment;
        assignment.material = trim(line.substr(0, equals));
        std::string rest = trim(line.substr(equals + 1));
        // An optional trailing number is the scale; everything before it is the path.
        if (const size_t space = rest.find_last_of(" \t"); space != std::string::npos) {
            char* end = nullptr;
            const std::string tail = rest.substr(space + 1);
            const float scale = std::strtof(tail.c_str(), &end);
            if (end && *end == '\0' && end != tail.c_str()) {
                assignment.scale = scale;
                rest = trim(rest.substr(0, space));
            }
        }
        assignment.path = rest;
        if (assignment.path.is_relative()) assignment.path = file.parent_path() / assignment.path;
        if (assignment.material.empty() || rest.empty()) {
            LOG_WARN("pom", "{}:{}: material name or image path missing", file.string(), lineNumber);
            continue;
        }
        result.push_back(std::move(assignment));
    }
    LOG_INFO("pom", "Height map list '{}': {} assignments", file.string(), result.size());
    return result;
}

bool parseHeightMapAssignment(const std::string& text, HeightMapAssignment& out) {
    const size_t equals = text.find('=');
    if (equals == std::string::npos || equals == 0 || equals + 1 >= text.size()) return false;
    out.material = trim(text.substr(0, equals));
    std::string rest = text.substr(equals + 1);
    out.scale = 1.0f;
    if (const size_t comma = rest.rfind(','); comma != std::string::npos) {
        char* end = nullptr;
        const std::string tail = rest.substr(comma + 1);
        const float scale = std::strtof(tail.c_str(), &end);
        if (end && *end == '\0' && end != tail.c_str()) {
            out.scale = scale;
            rest.erase(comma);
        }
    }
    out.path = trim(rest);
    return !out.material.empty() && !out.path.empty();
}

MaterialBaseState captureMaterialBaseState(const Scene& scene) {
    return {scene.materials, scene.images.size(), scene.textures.size()};
}

bool loadHeightMapImage(const std::filesystem::path& path, uint32_t maxSize, Image& out, std::string& error) {
    CPU_PROFILE_SCOPE("Load Height Map");
    int width = 0, height = 0, channels = 0;
    stbi_uc* decoded = stbi_load(path.string().c_str(), &width, &height, &channels, 4);
    if (!decoded) {
        error = std::format("cannot decode '{}': {}", path.string(), stbi_failure_reason());
        return false;
    }
    std::vector<uint8_t> pixels(decoded, decoded + static_cast<size_t>(width) * height * 4);
    stbi_image_free(decoded);

    // Is this really height data? A height map is one channel of information: its colour
    // channels agree. A tangent-space normal map has a blue channel near 1 and red/green
    // centred on 0.5 - loading that as height would produce garbage relief.
    double sum[3] = {0.0, 0.0, 0.0};
    double colourDifference = 0.0;
    const size_t pixelCount = pixels.size() / 4;
    const size_t stride = std::max<size_t>(pixelCount / 65536, 1);
    size_t samples = 0;
    for (size_t i = 0; i < pixelCount; i += stride, ++samples) {
        const uint8_t* p = &pixels[i * 4];
        for (int c = 0; c < 3; ++c) sum[c] += p[c];
        colourDifference += std::abs(static_cast<int>(p[0]) - p[1]) + std::abs(static_cast<int>(p[0]) - p[2]);
    }
    const double mean[3] = {sum[0] / samples, sum[1] / samples, sum[2] / samples};
    const bool greyscale = colourDifference / (2.0 * samples) < 3.0;
    const bool looksLikeNormalMap = !greyscale && mean[2] > 180.0 && std::abs(mean[0] - 127.5) < 40.0 &&
                                    std::abs(mean[1] - 127.5) < 40.0;
    const std::string filename = lowercase(path.filename().string());
    const bool namedNormalMap = filename.find("normal") != std::string::npos || filename.find("_nrm") != std::string::npos ||
                                filename.find("_nor.") != std::string::npos || filename.find("_n.") != std::string::npos;
    if (looksLikeNormalMap || (namedNormalMap && !greyscale)) {
        error = std::format("'{}' is a tangent-space normal map (channel means {:.0f}/{:.0f}/{:.0f}), not a height map; "
                            "normal maps cannot be used as height data",
                            path.filename().string(), mean[0], mean[1], mean[2]);
        return false;
    }
    if (!greyscale)
        LOG_WARN("pom", "Height map '{}' is not greyscale; using its red channel", path.filename().string());

    // Height in every colour channel, opaque alpha.
    for (size_t i = 0; i < pixelCount; ++i) {
        uint8_t* p = &pixels[i * 4];
        p[1] = p[2] = p[0];
        p[3] = 255;
    }
    out = Image{};
    out.name = "height: " + path.filename().string();
    out.sourceWidth = static_cast<uint32_t>(width);
    out.sourceHeight = static_cast<uint32_t>(height);
    out.srgb = false;
    out.used = true;
    buildUncompressedMipChain(out, std::move(pixels), static_cast<uint32_t>(width), static_cast<uint32_t>(height), maxSize);
    return true;
}

void generateTestMaterial(uint32_t size, float slopeScale, float bitangentSign, Image& baseColorImage, Image& normalImage,
                          Image& heightImage) {
    CPU_PROFILE_SCOPE("Generate POM Test Material");
    // Paving stones in a running bond: 4 x 8 stones per tile, each twice as wide as tall.
    constexpr uint32_t kColumns = 4, kRows = 8;
    const size_t pixelCount = static_cast<size_t>(size) * size;
    std::vector<float> heights(pixelCount);
    std::vector<uint8_t> basePixels(pixelCount * 4), normalPixels(pixelCount * 4), heightPixels(pixelCount * 4);

    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(size);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(size);
            const float fy = v * kRows;
            const uint32_t row = static_cast<uint32_t>(fy) % kRows;
            const float fx = u * kColumns + ((row & 1u) ? 0.5f : 0.0f);
            const uint32_t column = static_cast<uint32_t>(fx) % kColumns;
            const float lx = fx - std::floor(fx), ly = fy - std::floor(fy);

            // Distance to the stone's border, in units of the stone's height.
            const float edge = std::min(std::min(lx, 1.0f - lx) * 2.0f, std::min(ly, 1.0f - ly));
            const float profile = smoothstep(0.05f, 0.20f, edge); // 0 in the joint, 1 on top of the stone

            const float stoneRandom = hashFloat(column * 7u + 3u, row * 13u + 5u);
            const float stoneRandom2 = hashFloat(column * 11u + 17u, row * 5u + 29u);
            const float coarse = fractalNoise(u, v, 8, 4);   // dents and wear
            const float fine = fractalNoise(u, v, 64, 3);    // grain
            const float top = 0.70f + 0.30f * stoneRandom - 0.22f * (1.0f - coarse) * (1.0f - coarse);
            const float joint = 0.04f + 0.08f * fine;        // rough mortar at the bottom
            const float h = std::clamp(joint + (top - joint) * profile + 0.03f * (fine - 0.5f) * profile, 0.0f, 1.0f);
            const size_t index = static_cast<size_t>(y) * size + x;
            heights[index] = h;

            // Base colour: warm stone that varies per paver, darker joints.
            const float tint = 0.75f + 0.5f * coarse;
            const float r = (0.26f + 0.14f * stoneRandom2) * tint, g = (0.22f + 0.11f * stoneRandom2) * tint,
                        b = (0.17f + 0.08f * stoneRandom2) * tint;
            const float shade = 0.35f + 0.65f * profile; // joints collect dirt
            basePixels[index * 4 + 0] = linearToSrgbByte(r * shade * (0.9f + 0.2f * fine));
            basePixels[index * 4 + 1] = linearToSrgbByte(g * shade * (0.9f + 0.2f * fine));
            basePixels[index * 4 + 2] = linearToSrgbByte(b * shade * (0.9f + 0.2f * fine));
            basePixels[index * 4 + 3] = 255;

            heightPixels[index * 4 + 0] = heightPixels[index * 4 + 1] = heightPixels[index * 4 + 2] = toByte(h);
            heightPixels[index * 4 + 3] = 255;
        }
    }

    // Normal map from the same height field (central differences, wrapping at the borders).
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const auto at = [&](uint32_t px, uint32_t py) { return heights[static_cast<size_t>(py % size) * size + px % size]; };
            const float dhdu = (at(x + 1, y) - at(x + size - 1, y)) * 0.5f * static_cast<float>(size);
            const float dhdv = (at(x, y + 1) - at(x, y + size - 1)) * 0.5f * static_cast<float>(size);
            // Tangent-space normal of the surface z = h * scale: (-dh/du, -dh/dv, 1), with the
            // v component expressed along the material's bitangent.
            float nx = std::clamp(-dhdu * slopeScale, -4.0f, 4.0f);
            float ny = std::clamp(-dhdv * slopeScale * bitangentSign, -4.0f, 4.0f);
            const float length = std::sqrt(nx * nx + ny * ny + 1.0f);
            nx /= length;
            ny /= length;
            const size_t index = static_cast<size_t>(y) * size + x;
            normalPixels[index * 4 + 0] = toByte(nx * 0.5f + 0.5f);
            normalPixels[index * 4 + 1] = toByte(ny * 0.5f + 0.5f);
            normalPixels[index * 4 + 2] = toByte(1.0f / length * 0.5f + 0.5f);
            normalPixels[index * 4 + 3] = 255;
        }
    }

    const auto finish = [size](Image& image, const char* name, bool srgb, bool normalMap, std::vector<uint8_t>&& pixels) {
        image = Image{};
        image.name = name;
        image.sourceWidth = image.sourceHeight = size;
        image.srgb = srgb;
        image.normalMap = normalMap;
        image.used = true;
        buildUncompressedMipChain(image, std::move(pixels), size, size, 0);
    };
    finish(baseColorImage, "POM test material: base colour", true, false, std::move(basePixels));
    finish(normalImage, "POM test material: normal", false, true, std::move(normalPixels));
    finish(heightImage, "POM test material: height", false, false, std::move(heightPixels));
}

MaterialOverrideResult applyMaterialOverrides(Scene& scene, const MaterialBaseState& base,
                                              const MaterialOverrideOptions& options) {
    MaterialOverrideResult result;

    // Back to the scene as loaded.
    scene.materials = base.materials;
    scene.images.resize(base.imageCount);
    scene.textures.resize(base.textureCount);

    // --- external height maps -----------------------------------------------------------------
    for (const HeightMapAssignment& assignment : options.heightMaps) {
        const int materialIndex = findMaterial(scene.materials, assignment.material);
        if (materialIndex < 0) {
            result.errors.push_back(std::format("height map '{}': the scene has no material named '{}'",
                                                assignment.path.filename().string(), assignment.material));
            continue;
        }
        Image image;
        std::string error;
        if (!loadHeightMapImage(assignment.path, options.maxTextureSize, image, error)) {
            result.errors.push_back(std::format("material '{}': {}", assignment.material, error));
            continue;
        }
        Material& material = scene.materials[materialIndex];
        // Sample the height map the way the material's base colour is sampled (tiling or not).
        const SamplerDesc sampler = material.baseColorTexture >= 0 ? scene.textures[material.baseColorTexture].sampler
                                                                   : SamplerDesc{};
        LOG_INFO("pom", "Height map '{}' ({}x{}) assigned to material '{}' (scale {:.2f}, {:.2f} m per UV unit)",
                 assignment.path.filename().string(), image.width, image.height, material.name, assignment.scale,
                 material.uvWorldScale);
        material.heightTexture = appendTexture(scene, std::move(image), sampler);
        material.heightScale = assignment.scale;
        ++result.heightMapsAssigned;
    }

    // --- procedural test material -------------------------------------------------------------
    if (options.testMaterial >= 0 && options.testMaterial < static_cast<int>(scene.materials.size())) {
        Material& material = scene.materials[options.testMaterial];
        const float slopeScale = options.referenceHeight / std::max(material.uvWorldScale, 1e-4f);
        Image baseColor, normal, height;
        generateTestMaterial(std::max(options.testTextureSize, 64u), slopeScale, material.bitangentSign, baseColor, normal,
                             height);
        const SamplerDesc sampler{}; // tiles
        material.baseColorTexture = appendTexture(scene, std::move(baseColor), sampler);
        material.normalTexture = appendTexture(scene, std::move(normal), sampler);
        material.heightTexture = appendTexture(scene, std::move(height), sampler);
        material.heightScale = 1.0f;
        material.normalScale = 1.0f;
        material.baseColorFactor = glm::vec4(1.0f);
        // The original material's other maps describe a different surface.
        material.metallicRoughnessTexture = -1;
        material.occlusionTexture = -1;
        material.emissiveTexture = -1;
        material.emissiveFactor = glm::vec3(0.0f);
        material.metallicFactor = 0.0f;
        material.roughnessFactor = 0.8f;
        result.testMaterialApplied = true;
        LOG_INFO("pom", "Procedural test material (paving stones, {} px) applied to material '{}' ({:.2f} m per UV unit, "
                 "bitangent sign {:+.0f})",
                 std::max(options.testTextureSize, 64u), material.name, material.uvWorldScale, material.bitangentSign);
    }

    for (const std::string& error : result.errors) LOG_ERROR("pom", "{}", error);
    return result;
}

} // namespace scene
