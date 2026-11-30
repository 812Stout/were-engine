// Texture preparation: decoding, CPU mip generation, block compression and the on-disk cache.
//
// Every scene image ends up as a complete mip chain in one of these formats:
//   BC7   colour and data textures (base colour, metal/rough, occlusion, emissive), 8 bpp
//   BC5   tangent-space normal maps (x and y; z is reconstructed in the shader), 8 bpp
//   RGBA8 uncompressed fallback when the GPU lacks BC support or compression is disabled
//   BC1 / BC3 / BC5 / BC7 as stored in a .dds file (already block compressed: the mip chain is
//         used as it is, top levels above the size cap dropped, no cache needed)
// The result is cached on disk because building it (PNG decode + mips + compression) is by
// far the most expensive part of start-up.
#pragma once

#include "scene/scene.h"

#include <filesystem>
#include <vector>

namespace scene {

struct TextureLoadOptions {
    // Images larger than this (either dimension) drop their top mip levels. 0 = source size.
    uint32_t maxTextureSize = 2048;
    bool useCache = true;
    std::filesystem::path cacheDirectory;
    // Block compression is used only for formats the GPU reports as supported.
    bool compress = true;
    bool bc7Supported = false;
    bool bc5Supported = false;
    unsigned workerThreads = 0; // 0 = hardware concurrency
};

struct TextureLoadStats {
    uint32_t loaded = 0;
    uint32_t fromCache = 0;
    uint32_t failed = 0;
    uint32_t bc7 = 0;
    uint32_t bc5 = 0;
    uint32_t uncompressed = 0;
    uint32_t ddsOther = 0;       // BC1 / BC3 taken from .dds files
    uint64_t bytes = 0;          // all mip chains, as stored on the GPU
    double seconds = 0.0;
    double averageBc7Psnr = 0.0; // dB over the BC7 images' top mips (RGB), 0 if none
};

// (Re)builds the texture data of every image that a material uses, in parallel. Safe to call
// again with different options; previous data is discarded.
TextureLoadStats loadSceneTextures(Scene& scene, const TextureLoadOptions& options);

// Fills 'image' with an uncompressed RGBA8 mip chain built from pixel data in memory (used for
// generated textures and externally assigned height maps, which bypass the file cache). The
// mip filter follows image.srgb / image.normalMap. maxSize > 0 drops larger top levels.
void buildUncompressedMipChain(Image& image, std::vector<uint8_t> rgba, uint32_t width, uint32_t height,
                               uint32_t maxSize);

// Equirectangular HDR environment image (Radiance .hdr), linear RGB floats.
struct HdrImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgb; // 3 floats per pixel
};
bool loadHdrImage(const std::filesystem::path& path, HdrImage& out);

// Exposed for tests/benchmarks: encodes one 4x4 RGBA block as BC7 (mode 6) and returns the
// squared RGB error; decodes it again.
uint32_t encodeBc7Block(const uint8_t rgba[64], uint8_t out[16]);
void decodeBc7Mode6Block(const uint8_t block[16], uint8_t rgba[64]);

const char* textureFormatName(TextureFormat format);

// Fraction of top-mip texels whose alpha is below 0.5 ('cutout') and between 0.1 and 0.9
// ('partial'), for deciding whether a base colour texture is alpha tested or translucent.
// Works on RGBA8, BC1, BC3 and BC7 mode-6 data; returns false for other formats.
struct AlphaCoverage {
    double cutout = 0.0;
    double partial = 0.0;
};
bool measureAlphaCoverage(const Image& image, AlphaCoverage& out);

} // namespace scene
