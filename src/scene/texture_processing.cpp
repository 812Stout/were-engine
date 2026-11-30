#include "scene/texture_processing.h"

#include "core/assert.h"
#include "core/log.h"
#include "core/parallel.h"
#include "debug/cpu_profiler.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include <stb_image.h>
#define STB_DXT_IMPLEMENTATION
#include <stb_dxt.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace scene {

const char* textureFormatName(TextureFormat format) {
    switch (format) {
    case TextureFormat::BC7: return "BC7";
    case TextureFormat::BC5: return "BC5";
    case TextureFormat::BC1: return "BC1";
    case TextureFormat::BC3: return "BC3";
    default: return "RGBA8";
    }
}

namespace {

// ---------------------------------------------------------------------------------------------
// Mip generation
// ---------------------------------------------------------------------------------------------

enum class MipFilter { Linear, Srgb, Normal };

struct SrgbTables {
    float toLinear[256];
    uint8_t toSrgb[4097];
    SrgbTables() {
        for (int i = 0; i < 256; ++i) {
            const float c = static_cast<float>(i) / 255.0f;
            toLinear[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        for (int i = 0; i <= 4096; ++i) {
            const float l = static_cast<float>(i) / 4096.0f;
            const float s = l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
            toSrgb[i] = static_cast<uint8_t>(std::clamp(s * 255.0f + 0.5f, 0.0f, 255.0f));
        }
    }
};

const SrgbTables& srgbTables() {
    static const SrgbTables tables;
    return tables;
}

// Halves an RGBA8 image with a 2x2 box filter. Colour data is averaged in linear light and
// normal maps are averaged as vectors and renormalized, so mips neither darken nor shorten.
std::vector<uint8_t> downsample(const std::vector<uint8_t>& src, uint32_t width, uint32_t height, MipFilter filter,
                                uint32_t& outWidth, uint32_t& outHeight) {
    outWidth = std::max(width / 2, 1u);
    outHeight = std::max(height / 2, 1u);
    std::vector<uint8_t> out(static_cast<size_t>(outWidth) * outHeight * 4);
    const SrgbTables& tables = srgbTables();

    for (uint32_t y = 0; y < outHeight; ++y) {
        const uint8_t* rows[2] = {src.data() + static_cast<size_t>(std::min(y * 2, height - 1)) * width * 4,
                                  src.data() + static_cast<size_t>(std::min(y * 2 + 1, height - 1)) * width * 4};
        uint8_t* dst = out.data() + static_cast<size_t>(y) * outWidth * 4;
        for (uint32_t x = 0; x < outWidth; ++x) {
            const uint32_t x0 = std::min(x * 2, width - 1) * 4;
            const uint32_t x1 = std::min(x * 2 + 1, width - 1) * 4;
            const uint8_t* p[4] = {rows[0] + x0, rows[0] + x1, rows[1] + x0, rows[1] + x1};
            uint8_t* o = dst + x * 4;

            if (filter == MipFilter::Srgb) {
                for (int c = 0; c < 3; ++c) {
                    const float sum = tables.toLinear[p[0][c]] + tables.toLinear[p[1][c]] + tables.toLinear[p[2][c]] +
                                      tables.toLinear[p[3][c]];
                    o[c] = tables.toSrgb[static_cast<int>(sum * 1024.0f + 0.5f)]; // (sum / 4) * 4096
                }
                o[3] = static_cast<uint8_t>((p[0][3] + p[1][3] + p[2][3] + p[3][3] + 2) / 4);
            } else if (filter == MipFilter::Normal) {
                float nx = 0.0f, ny = 0.0f, nz = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    const float vx = static_cast<float>(p[i][0]) * (2.0f / 255.0f) - 1.0f;
                    const float vy = static_cast<float>(p[i][1]) * (2.0f / 255.0f) - 1.0f;
                    nx += vx;
                    ny += vy;
                    nz += std::sqrt(std::max(1.0f - vx * vx - vy * vy, 0.0f));
                }
                const float inv = 1.0f / std::max(std::sqrt(nx * nx + ny * ny + nz * nz), 1e-6f);
                const auto encode = [inv](float v) {
                    return static_cast<uint8_t>(std::clamp((v * inv * 0.5f + 0.5f) * 255.0f + 0.5f, 0.0f, 255.0f));
                };
                o[0] = encode(nx);
                o[1] = encode(ny);
                o[2] = encode(nz);
                o[3] = 255;
            } else {
                for (int c = 0; c < 4; ++c) o[c] = static_cast<uint8_t>((p[0][c] + p[1][c] + p[2][c] + p[3][c] + 2) / 4);
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// BC7 (mode 6) encoder
//
// Mode 6 stores one pair of RGBA endpoints (7 bits per channel plus a shared low bit each)
// and a 4-bit index per pixel. It is the highest-precision single-subset mode: a good fit for
// photographic material textures, and simple enough to encode quickly. Endpoints come from a
// principal-axis fit refined by least squares.
// ---------------------------------------------------------------------------------------------

const uint8_t kBc7Weights4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

struct Bc7Candidate {
    uint8_t q[2][4]; // 7-bit endpoint channels
    uint8_t p[2];    // low bit shared by the channels of each endpoint
    uint8_t indices[16];
    uint32_t error;  // squared error over RGBA
};

void bc7Palette(const Bc7Candidate& c, uint8_t palette[16][4]) {
    int e0[4], e1[4];
    for (int ch = 0; ch < 4; ++ch) {
        e0[ch] = (c.q[0][ch] << 1) | c.p[0];
        e1[ch] = (c.q[1][ch] << 1) | c.p[1];
    }
    for (int i = 0; i < 16; ++i) {
        const int w = kBc7Weights4[i];
        for (int ch = 0; ch < 4; ++ch) palette[i][ch] = static_cast<uint8_t>(((64 - w) * e0[ch] + w * e1[ch] + 32) >> 6);
    }
}

// Quantizes floating point endpoints, then assigns the best index to every pixel.
Bc7Candidate bc7Evaluate(const uint8_t px[64], const float endpoints[2][4], bool forceOpaque) {
    Bc7Candidate c{};
    for (int e = 0; e < 2; ++e) {
        float bestError = 1e30f;
        for (int p = forceOpaque ? 1 : 0; p < 2; ++p) {
            uint8_t q[4];
            float error = 0.0f;
            for (int ch = 0; ch < 4; ++ch) {
                const int v = std::clamp(static_cast<int>((endpoints[e][ch] - static_cast<float>(p)) * 0.5f + 0.5f), 0, 127);
                q[ch] = static_cast<uint8_t>(v);
                const float d = static_cast<float>((v << 1) | p) - endpoints[e][ch];
                error += d * d;
            }
            if (error < bestError) {
                bestError = error;
                std::memcpy(c.q[e], q, 4);
                c.p[e] = static_cast<uint8_t>(p);
            }
        }
    }

    uint8_t palette[16][4];
    bc7Palette(c, palette);
    float axis[4];
    float axisLengthSq = 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
        axis[ch] = static_cast<float>(palette[15][ch]) - static_cast<float>(palette[0][ch]);
        axisLengthSq += axis[ch] * axis[ch];
    }

    c.error = 0;
    for (int i = 0; i < 16; ++i) {
        const uint8_t* p = px + i * 4;
        int guess = 0;
        if (axisLengthSq > 0.0f) {
            float t = 0.0f;
            for (int ch = 0; ch < 4; ++ch) t += (static_cast<float>(p[ch]) - static_cast<float>(palette[0][ch])) * axis[ch];
            guess = std::clamp(static_cast<int>(t / axisLengthSq * 15.0f + 0.5f), 0, 15);
        }
        // The palette is not perfectly uniform, so check the neighbours of the projected index.
        uint32_t bestError = UINT32_MAX;
        int best = guess;
        for (int k = std::max(guess - 1, 0); k <= std::min(guess + 1, 15); ++k) {
            uint32_t error = 0;
            for (int ch = 0; ch < 4; ++ch) {
                const int d = static_cast<int>(p[ch]) - static_cast<int>(palette[k][ch]);
                error += static_cast<uint32_t>(d * d);
            }
            if (error < bestError) {
                bestError = error;
                best = k;
            }
        }
        c.indices[i] = static_cast<uint8_t>(best);
        c.error += bestError;
    }
    return c;
}

struct BitWriter {
    uint64_t words[2] = {0, 0};
    uint32_t position = 0;
    void write(uint32_t value, uint32_t bits) {
        for (uint32_t i = 0; i < bits; ++i, ++position)
            if (value & (1u << i)) words[position >> 6] |= 1ull << (position & 63);
    }
};

} // namespace

uint32_t encodeBc7Block(const uint8_t px[64], uint8_t out[16]) {
    // Mean, bounds and covariance of the 16 RGBA pixels.
    float mean[4] = {0, 0, 0, 0};
    uint8_t lo[4] = {255, 255, 255, 255}, hi[4] = {0, 0, 0, 0};
    for (int i = 0; i < 16; ++i) {
        for (int ch = 0; ch < 4; ++ch) {
            const uint8_t v = px[i * 4 + ch];
            mean[ch] += static_cast<float>(v);
            lo[ch] = std::min(lo[ch], v);
            hi[ch] = std::max(hi[ch], v);
        }
    }
    for (float& m : mean) m *= 1.0f / 16.0f;
    const bool opaque = lo[3] == 255;

    float endpoints[2][4];
    float axis[4];
    float axisLength = 0.0f;
    for (int ch = 0; ch < 4; ++ch) {
        axis[ch] = static_cast<float>(hi[ch] - lo[ch]);
        axisLength += axis[ch] * axis[ch];
    }

    if (axisLength < 0.5f) {
        // Solid block.
        for (int ch = 0; ch < 4; ++ch) endpoints[0][ch] = endpoints[1][ch] = mean[ch];
    } else {
        float cov[4][4] = {};
        for (int i = 0; i < 16; ++i) {
            float d[4];
            for (int ch = 0; ch < 4; ++ch) d[ch] = static_cast<float>(px[i * 4 + ch]) - mean[ch];
            for (int a = 0; a < 4; ++a)
                for (int b = a; b < 4; ++b) cov[a][b] += d[a] * d[b];
        }
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < a; ++b) cov[a][b] = cov[b][a];

        // Power iteration for the principal axis, seeded with the bounding-box diagonal.
        for (int iteration = 0; iteration < 6; ++iteration) {
            float next[4] = {0, 0, 0, 0};
            for (int a = 0; a < 4; ++a)
                for (int b = 0; b < 4; ++b) next[a] += cov[a][b] * axis[b];
            float length = 0.0f;
            for (float v : next) length += v * v;
            if (length < 1e-12f) break;
            length = 1.0f / std::sqrt(length);
            for (int ch = 0; ch < 4; ++ch) axis[ch] = next[ch] * length;
        }
        float length = 0.0f;
        for (float v : axis) length += v * v;
        length = 1.0f / std::sqrt(std::max(length, 1e-12f));
        for (float& v : axis) v *= length;

        float tMin = 1e30f, tMax = -1e30f;
        for (int i = 0; i < 16; ++i) {
            float t = 0.0f;
            for (int ch = 0; ch < 4; ++ch) t += (static_cast<float>(px[i * 4 + ch]) - mean[ch]) * axis[ch];
            tMin = std::min(tMin, t);
            tMax = std::max(tMax, t);
        }
        for (int ch = 0; ch < 4; ++ch) {
            endpoints[0][ch] = std::clamp(mean[ch] + axis[ch] * tMin, 0.0f, 255.0f);
            endpoints[1][ch] = std::clamp(mean[ch] + axis[ch] * tMax, 0.0f, 255.0f);
        }
    }

    Bc7Candidate best = bc7Evaluate(px, endpoints, opaque);

    // Least-squares refinement: with the indices fixed, solve for the endpoints that minimize
    // the error, re-quantize and keep the result if it is better.
    for (int pass = 0; pass < 2 && best.error > 0; ++pass) {
        float a = 0.0f, b = 0.0f, c = 0.0f;
        float x[4] = {0, 0, 0, 0}, y[4] = {0, 0, 0, 0};
        for (int i = 0; i < 16; ++i) {
            const float w = static_cast<float>(kBc7Weights4[best.indices[i]]) * (1.0f / 64.0f);
            a += (1.0f - w) * (1.0f - w);
            b += w * (1.0f - w);
            c += w * w;
            for (int ch = 0; ch < 4; ++ch) {
                x[ch] += (1.0f - w) * static_cast<float>(px[i * 4 + ch]);
                y[ch] += w * static_cast<float>(px[i * 4 + ch]);
            }
        }
        const float det = a * c - b * b;
        if (std::fabs(det) < 1e-4f) break;
        for (int ch = 0; ch < 4; ++ch) {
            endpoints[0][ch] = std::clamp((c * x[ch] - b * y[ch]) / det, 0.0f, 255.0f);
            endpoints[1][ch] = std::clamp((a * y[ch] - b * x[ch]) / det, 0.0f, 255.0f);
        }
        const Bc7Candidate refined = bc7Evaluate(px, endpoints, opaque);
        if (refined.error >= best.error) break;
        best = refined;
    }

    // The first index stores only three bits (its top bit is implied to be zero): if it is
    // set, swap the endpoints, which mirrors every index.
    if (best.indices[0] >= 8) {
        std::swap(best.p[0], best.p[1]);
        for (int ch = 0; ch < 4; ++ch) std::swap(best.q[0][ch], best.q[1][ch]);
        for (uint8_t& index : best.indices) index = static_cast<uint8_t>(15 - index);
    }

    BitWriter bits;
    bits.write(1u << 6, 7); // mode 6
    for (int ch = 0; ch < 4; ++ch) {
        bits.write(best.q[0][ch], 7);
        bits.write(best.q[1][ch], 7);
    }
    bits.write(best.p[0], 1);
    bits.write(best.p[1], 1);
    bits.write(best.indices[0], 3);
    for (int i = 1; i < 16; ++i) bits.write(best.indices[i], 4);
    std::memcpy(out, bits.words, 16);

    // Report the RGB part of the error (alpha is constant in most material textures).
    uint8_t palette[16][4];
    bc7Palette(best, palette);
    uint32_t rgbError = 0;
    for (int i = 0; i < 16; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
            const int d = static_cast<int>(px[i * 4 + ch]) - static_cast<int>(palette[best.indices[i]][ch]);
            rgbError += static_cast<uint32_t>(d * d);
        }
    }
    return rgbError;
}

void decodeBc7Mode6Block(const uint8_t block[16], uint8_t rgba[64]) {
    uint64_t words[2];
    std::memcpy(words, block, 16);
    uint32_t position = 7; // skip the mode bits
    const auto read = [&](uint32_t bits) {
        uint32_t value = 0;
        for (uint32_t i = 0; i < bits; ++i, ++position)
            if (words[position >> 6] & (1ull << (position & 63))) value |= 1u << i;
        return value;
    };
    Bc7Candidate c{};
    for (int ch = 0; ch < 4; ++ch) {
        c.q[0][ch] = static_cast<uint8_t>(read(7));
        c.q[1][ch] = static_cast<uint8_t>(read(7));
    }
    c.p[0] = static_cast<uint8_t>(read(1));
    c.p[1] = static_cast<uint8_t>(read(1));
    uint8_t palette[16][4];
    bc7Palette(c, palette);
    for (int i = 0; i < 16; ++i) std::memcpy(rgba + i * 4, palette[read(i == 0 ? 3 : 4)], 4);
}

namespace {

// ---------------------------------------------------------------------------------------------
// Compression of whole mip levels
// ---------------------------------------------------------------------------------------------

// Copies a 4x4 block, repeating edge pixels where the block hangs over the image.
void extractBlock(const uint8_t* rgba, uint32_t width, uint32_t height, uint32_t bx, uint32_t by, uint8_t out[64]) {
    for (uint32_t y = 0; y < 4; ++y) {
        const uint32_t sy = std::min(by * 4 + y, height - 1);
        for (uint32_t x = 0; x < 4; ++x) {
            const uint32_t sx = std::min(bx * 4 + x, width - 1);
            std::memcpy(out + (y * 4 + x) * 4, rgba + (static_cast<size_t>(sy) * width + sx) * 4, 4);
        }
    }
}

// Appends one compressed level to 'out' and returns the summed BC7 RGB error (0 for BC5).
uint64_t compressLevel(const uint8_t* rgba, uint32_t width, uint32_t height, TextureFormat format,
                       std::vector<uint8_t>& out) {
    const uint32_t blocksX = (width + 3) / 4;
    const uint32_t blocksY = (height + 3) / 4;
    const size_t offset = out.size();
    out.resize(offset + static_cast<size_t>(blocksX) * blocksY * 16);
    uint8_t* dst = out.data() + offset;

    uint64_t error = 0;
    uint8_t block[64];
    for (uint32_t by = 0; by < blocksY; ++by) {
        for (uint32_t bx = 0; bx < blocksX; ++bx, dst += 16) {
            extractBlock(rgba, width, height, bx, by, block);
            if (format == TextureFormat::BC7) {
                error += encodeBc7Block(block, dst);
            } else {
                uint8_t rg[32];
                for (int i = 0; i < 16; ++i) {
                    rg[i * 2] = block[i * 4];
                    rg[i * 2 + 1] = block[i * 4 + 1];
                }
                stb_compress_bc5_block(dst, rg);
            }
        }
    }
    return error;
}

// ---------------------------------------------------------------------------------------------
// Disk cache
// ---------------------------------------------------------------------------------------------

struct CacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t format;
    uint32_t srgb;
    uint32_t normalMap;
    uint32_t mipCount;
    uint32_t width;
    uint32_t height;
    uint32_t sourceWidth;
    uint32_t sourceHeight;
    uint32_t maxTextureSize;
    float psnr;
    uint32_t reserved;
    uint64_t sourceFileSize;
    int64_t sourceWriteTime;
    uint64_t dataSize;
};
struct CacheMip {
    uint32_t width;
    uint32_t height;
    uint64_t offset;
    uint64_t size;
};
constexpr char kCacheMagic[8] = {'S', 'P', 'Z', 'T', 'E', 'X', '0', '2'};
constexpr uint32_t kCacheVersion = 3;

TextureFormat chooseFormat(const Image& image, const TextureLoadOptions& options) {
    if (!options.compress) return TextureFormat::RGBA8;
    if (image.normalMap) return options.bc5Supported ? TextureFormat::BC5 : TextureFormat::RGBA8;
    return options.bc7Supported ? TextureFormat::BC7 : TextureFormat::RGBA8;
}

std::filesystem::path cachePathFor(const Image& image, TextureFormat format, const TextureLoadOptions& options) {
    return options.cacheDirectory / std::format("{}_{}_{}_{}.spztex", image.path.stem().string(), options.maxTextureSize,
                                                textureFormatName(format), image.srgb ? "srgb" : "lin");
}

bool sourceStamp(const std::filesystem::path& path, uint64_t& size, int64_t& writeTime) {
    std::error_code ec;
    size = std::filesystem::file_size(path, ec);
    if (ec) return false;
    const auto time = std::filesystem::last_write_time(path, ec);
    if (ec) return false;
    writeTime = static_cast<int64_t>(time.time_since_epoch().count());
    return true;
}

bool readFromCache(Image& image, TextureFormat format, const TextureLoadOptions& options) {
    uint64_t sourceSize = 0;
    int64_t sourceTime = 0;
    if (!sourceStamp(image.path, sourceSize, sourceTime)) return false;

    FILE* file = std::fopen(cachePathFor(image, format, options).string().c_str(), "rb");
    if (!file) return false;
    CacheHeader header{};
    bool ok = std::fread(&header, sizeof(header), 1, file) == 1 &&
              std::memcmp(header.magic, kCacheMagic, sizeof(kCacheMagic)) == 0 && header.version == kCacheVersion &&
              header.format == static_cast<uint32_t>(format) && header.srgb == (image.srgb ? 1u : 0u) &&
              header.normalMap == (image.normalMap ? 1u : 0u) && header.maxTextureSize == options.maxTextureSize &&
              header.sourceFileSize == sourceSize && header.sourceWriteTime == sourceTime && header.mipCount > 0 &&
              header.mipCount <= 16 && header.width > 0 && header.height > 0 && header.dataSize < (1ull << 32);
    std::vector<CacheMip> mips;
    if (ok) {
        mips.resize(header.mipCount);
        ok = std::fread(mips.data(), sizeof(CacheMip), mips.size(), file) == mips.size();
    }
    if (ok) {
        image.data.resize(static_cast<size_t>(header.dataSize));
        ok = std::fread(image.data.data(), 1, image.data.size(), file) == image.data.size();
    }
    std::fclose(file);
    if (ok)
        for (const CacheMip& mip : mips) ok = ok && mip.offset + mip.size <= header.dataSize;
    if (!ok) {
        image.data.clear();
        return false;
    }
    image.mips.clear();
    for (const CacheMip& mip : mips) image.mips.push_back({mip.width, mip.height, mip.offset, mip.size});
    image.format = format;
    image.width = header.width;
    image.height = header.height;
    image.sourceWidth = header.sourceWidth;
    image.sourceHeight = header.sourceHeight;
    image.psnr = header.psnr;
    return true;
}

void writeToCache(const Image& image, const TextureLoadOptions& options) {
    CacheHeader header{};
    std::memcpy(header.magic, kCacheMagic, sizeof(kCacheMagic));
    header.version = kCacheVersion;
    header.format = static_cast<uint32_t>(image.format);
    header.srgb = image.srgb ? 1u : 0u;
    header.normalMap = image.normalMap ? 1u : 0u;
    header.mipCount = static_cast<uint32_t>(image.mips.size());
    header.width = image.width;
    header.height = image.height;
    header.sourceWidth = image.sourceWidth;
    header.sourceHeight = image.sourceHeight;
    header.maxTextureSize = options.maxTextureSize;
    header.psnr = image.psnr;
    header.dataSize = image.data.size();
    if (!sourceStamp(image.path, header.sourceFileSize, header.sourceWriteTime)) return;

    std::vector<CacheMip> mips;
    for (const MipLevel& mip : image.mips) mips.push_back({mip.width, mip.height, mip.offset, mip.size});

    const std::filesystem::path path = cachePathFor(image, image.format, options);
    FILE* file = std::fopen(path.string().c_str(), "wb");
    if (!file) {
        LOG_WARN("scene", "Cannot write texture cache file '{}'", path.string());
        return;
    }
    const bool ok = std::fwrite(&header, sizeof(header), 1, file) == 1 &&
                    std::fwrite(mips.data(), sizeof(CacheMip), mips.size(), file) == mips.size() &&
                    std::fwrite(image.data.data(), 1, image.data.size(), file) == image.data.size();
    std::fclose(file);
    if (!ok) {
        LOG_WARN("scene", "Short write on texture cache file '{}' (disk full?)", path.string());
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
}

// ---------------------------------------------------------------------------------------------
// DDS (DirectDraw Surface) files with block-compressed mip chains
// ---------------------------------------------------------------------------------------------

uint32_t makeFourCC(char a, char b, char c, char d) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 8) | (static_cast<uint32_t>(c) << 16) |
           (static_cast<uint32_t>(d) << 24);
}

// Loads a .dds file whose data is BC1/BC3/BC5/BC7 (legacy FourCC or DX10 header). The stored mip
// chain is used directly; levels larger than the size cap are dropped.
bool loadDds(Image& image, const TextureLoadOptions& options) {
    FILE* file = std::fopen(image.path.string().c_str(), "rb");
    if (!file) {
        LOG_ERROR("scene", "Cannot open texture '{}'", image.path.string());
        return false;
    }
    std::fseek(file, 0, SEEK_END);
    const long fileSize = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    std::vector<uint8_t> bytes(static_cast<size_t>(std::max(fileSize, 0L)));
    const bool read = !bytes.empty() && std::fread(bytes.data(), 1, bytes.size(), file) == bytes.size();
    std::fclose(file);
    if (!read || bytes.size() < 128 || std::memcmp(bytes.data(), "DDS ", 4) != 0) {
        LOG_ERROR("scene", "'{}' is not a DDS file", image.path.string());
        return false;
    }
    const auto u32 = [&](size_t offset) {
        uint32_t v;
        std::memcpy(&v, bytes.data() + offset, 4);
        return v;
    };
    const uint32_t height = u32(12), width = u32(16), flags = u32(8);
    uint32_t mipCount = (flags & 0x20000u) ? std::max(u32(28), 1u) : 1u;
    const uint32_t fourCC = u32(84);
    size_t offset = 128;
    TextureFormat format = TextureFormat::RGBA8;
    bool ok = true;
    if (fourCC == makeFourCC('D', 'X', 'T', '1')) format = TextureFormat::BC1;
    else if (fourCC == makeFourCC('D', 'X', 'T', '5') || fourCC == makeFourCC('D', 'X', 'T', '4')) format = TextureFormat::BC3;
    else if (fourCC == makeFourCC('A', 'T', 'I', '2') || fourCC == makeFourCC('B', 'C', '5', 'U')) format = TextureFormat::BC5;
    else if (fourCC == makeFourCC('D', 'X', '1', '0') && bytes.size() >= 148) {
        offset = 148;
        switch (u32(128)) { // DXGI_FORMAT
        case 71: case 72: format = TextureFormat::BC1; break;
        case 77: case 78: format = TextureFormat::BC3; break;
        case 83: format = TextureFormat::BC5; break;
        case 98: case 99: format = TextureFormat::BC7; break;
        default: ok = false; break;
        }
    } else {
        ok = false;
    }
    if (!ok || width == 0 || height == 0) {
        LOG_ERROR("scene", "'{}': unsupported DDS pixel format (FourCC 0x{:08x})", image.path.string(), fourCC);
        return false;
    }
    if (!options.bc5Supported) {
        LOG_ERROR("scene", "'{}': the GPU does not support BC texture compression", image.path.string());
        return false;
    }
    const uint32_t blockBytes = format == TextureFormat::BC1 ? 8u : 16u;
    image.sourceWidth = width;
    image.sourceHeight = height;
    image.format = format;
    image.data.clear();
    image.mips.clear();
    uint32_t w = width, h = height;
    for (uint32_t level = 0; level < mipCount; ++level) {
        const size_t size = static_cast<size_t>(std::max((w + 3) / 4, 1u)) * std::max((h + 3) / 4, 1u) * blockBytes;
        if (offset + size > bytes.size()) break; // truncated chain: keep what is complete
        const bool tooLarge = options.maxTextureSize > 0 && std::max(w, h) > options.maxTextureSize;
        if (!tooLarge) {
            MipLevel mip;
            mip.width = w;
            mip.height = h;
            mip.offset = image.data.size();
            mip.size = size;
            image.data.insert(image.data.end(), bytes.begin() + static_cast<std::ptrdiff_t>(offset),
                              bytes.begin() + static_cast<std::ptrdiff_t>(offset + size));
            image.mips.push_back(mip);
        }
        offset += size;
        if (w == 1 && h == 1) break;
        w = std::max(w / 2, 1u);
        h = std::max(h / 2, 1u);
    }
    if (image.mips.empty()) {
        // Every stored level is above the cap (no mip chain): keep the smallest stored level.
        LOG_WARN("scene", "'{}' has no mip level within the size cap; using the full-size image", image.path.string());
        TextureLoadOptions uncapped = options;
        uncapped.maxTextureSize = 0;
        return loadDds(image, uncapped);
    }
    image.width = image.mips.front().width;
    image.height = image.mips.front().height;
    image.psnr = 0.0f;
    return true;
}

// Produces the final mip chain of one image. Returns true if it came from the cache.
bool loadImageData(Image& image, const TextureLoadOptions& options) {
    CPU_PROFILE_SCOPE("Load Texture");
    image.loaded = false;
    image.data.clear();
    image.mips.clear();
    image.psnr = 0.0f;

    std::string extension = image.path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".dds") {
        CPU_PROFILE_SCOPE("Read DDS");
        image.loaded = loadDds(image, options);
        return false;
    }

    const TextureFormat format = chooseFormat(image, options);
    const bool cacheable = options.useCache && !options.cacheDirectory.empty() && !image.path.empty();
    if (cacheable) {
        CPU_PROFILE_SCOPE("Read Texture Cache");
        if (readFromCache(image, format, options)) {
            image.loaded = true;
            return true;
        }
    }

    int width = 0, height = 0, channels = 0;
    stbi_uc* decoded = nullptr;
    {
        CPU_PROFILE_SCOPE("Decode PNG");
        decoded = stbi_load(image.path.string().c_str(), &width, &height, &channels, 4);
    }
    if (!decoded) {
        LOG_ERROR("scene", "Failed to decode texture '{}': {}", image.path.string(), stbi_failure_reason());
        return false;
    }
    image.sourceWidth = static_cast<uint32_t>(width);
    image.sourceHeight = static_cast<uint32_t>(height);
    std::vector<uint8_t> level(decoded, decoded + static_cast<size_t>(width) * height * 4);
    stbi_image_free(decoded);

    const MipFilter filter = image.normalMap ? MipFilter::Normal : image.srgb ? MipFilter::Srgb : MipFilter::Linear;
    uint32_t levelWidth = image.sourceWidth, levelHeight = image.sourceHeight;

    // The size cap simply drops the top levels of the chain.
    {
        CPU_PROFILE_SCOPE("Generate Mips");
        while (options.maxTextureSize > 0 && std::max(levelWidth, levelHeight) > options.maxTextureSize)
            level = downsample(level, levelWidth, levelHeight, filter, levelWidth, levelHeight);
    }
    image.width = levelWidth;
    image.height = levelHeight;
    image.format = format;

    uint64_t topLevelError = 0;
    for (;;) {
        MipLevel mip;
        mip.width = levelWidth;
        mip.height = levelHeight;
        mip.offset = image.data.size();
        if (format == TextureFormat::RGBA8) {
            image.data.insert(image.data.end(), level.begin(), level.end());
        } else {
            CPU_PROFILE_SCOPE("Block Compress");
            const uint64_t error = compressLevel(level.data(), levelWidth, levelHeight, format, image.data);
            if (image.mips.empty()) topLevelError = error;
        }
        mip.size = image.data.size() - mip.offset;
        image.mips.push_back(mip);

        if (levelWidth == 1 && levelHeight == 1) break;
        CPU_PROFILE_SCOPE("Generate Mips");
        level = downsample(level, levelWidth, levelHeight, filter, levelWidth, levelHeight);
    }

    if (format == TextureFormat::BC7) {
        const double mse = static_cast<double>(topLevelError) / (static_cast<double>(image.width) * image.height * 3.0);
        image.psnr = mse > 0.0 ? static_cast<float>(10.0 * std::log10(255.0 * 255.0 / mse)) : 99.0f;
    }

    image.loaded = true;
    if (cacheable) {
        CPU_PROFILE_SCOPE("Write Texture Cache");
        writeToCache(image, options);
    }
    return false;
}

} // namespace

void buildUncompressedMipChain(Image& image, std::vector<uint8_t> rgba, uint32_t width, uint32_t height,
                               uint32_t maxSize) {
    const MipFilter filter = image.normalMap ? MipFilter::Normal : image.srgb ? MipFilter::Srgb : MipFilter::Linear;
    while (maxSize > 0 && std::max(width, height) > maxSize) rgba = downsample(rgba, width, height, filter, width, height);
    image.width = width;
    image.height = height;
    image.format = TextureFormat::RGBA8;
    image.psnr = 0.0f;
    image.data.clear();
    image.mips.clear();
    for (;;) {
        MipLevel mip;
        mip.width = width;
        mip.height = height;
        mip.offset = image.data.size();
        mip.size = rgba.size();
        image.data.insert(image.data.end(), rgba.begin(), rgba.end());
        image.mips.push_back(mip);
        if (width == 1 && height == 1) break;
        rgba = downsample(rgba, width, height, filter, width, height);
    }
    image.loaded = true;
}

TextureLoadStats loadSceneTextures(Scene& scene, const TextureLoadOptions& options) {
    CPU_PROFILE_SCOPE("Load Scene Textures");
    const auto start = std::chrono::steady_clock::now();

    if (options.useCache && !options.cacheDirectory.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(options.cacheDirectory, ec);
        if (ec)
            LOG_WARN("scene", "Cannot create texture cache directory '{}': {}", options.cacheDirectory.string(),
                     ec.message());
    }

    std::vector<size_t> pending;
    for (size_t i = 0; i < scene.images.size(); ++i)
        if (scene.images[i].used && !scene.images[i].path.empty()) pending.push_back(i);

    std::atomic<uint32_t> fromCache{0}, done{0};
    {
        CPU_PROFILE_SCOPE("Wait For Texture Workers");
        core::parallelFor(pending.size(), options.workerThreads, [&](size_t k) {
            Image& image = scene.images[pending[k]];
            if (loadImageData(image, options)) fromCache.fetch_add(1);
            const uint32_t finished = done.fetch_add(1) + 1;
            if (finished % 12 == 0 || finished == pending.size())
                LOG_INFO("scene", "Textures prepared: {}/{}", finished, pending.size());
        });
    }

    TextureLoadStats stats;
    stats.fromCache = fromCache.load();
    double psnrSum = 0.0;
    for (size_t index : pending) {
        const Image& image = scene.images[index];
        if (!image.loaded) {
            ++stats.failed;
            continue;
        }
        ++stats.loaded;
        stats.bytes += image.data.size();
        switch (image.format) {
        case TextureFormat::BC7:
            ++stats.bc7;
            psnrSum += image.psnr;
            break;
        case TextureFormat::BC5: ++stats.bc5; break;
        case TextureFormat::BC1:
        case TextureFormat::BC3: ++stats.ddsOther; break;
        default: ++stats.uncompressed; break;
        }
    }
    if (stats.bc7 > 0) stats.averageBc7Psnr = psnrSum / stats.bc7;
    stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    LOG_INFO("scene",
             "Prepared {} textures in {:.2f} s ({} from cache, {} failed): {} BC7, {} BC5, {} BC1/BC3 (DDS), {} RGBA8, "
             "{:.0f} MiB with mips, size cap {}{}",
             stats.loaded, stats.seconds, stats.fromCache, stats.failed, stats.bc7, stats.bc5, stats.ddsOther,
             stats.uncompressed,
             stats.bytes / (1024.0 * 1024.0),
             options.maxTextureSize ? std::to_string(options.maxTextureSize) : std::string("none"),
             stats.bc7 > 0 ? std::format(", BC7 quality {:.1f} dB PSNR (top mips, RGB)", stats.averageBc7Psnr)
                           : std::string());
    return stats;
}

bool measureAlphaCoverage(const Image& image, AlphaCoverage& out) {
    out = {};
    if (!image.loaded || image.mips.empty()) return false;
    const MipLevel& mip = image.mips.front();
    const uint8_t* data = image.data.data() + mip.offset;
    uint64_t cutout = 0, partial = 0, total = 0;
    const auto count = [&](uint32_t alpha) {
        cutout += alpha < 128 ? 1 : 0;
        partial += alpha > 25 && alpha < 230 ? 1 : 0;
        ++total;
    };
    const uint32_t blocksX = std::max((mip.width + 3) / 4, 1u), blocksY = std::max((mip.height + 3) / 4, 1u);
    switch (image.format) {
    case TextureFormat::RGBA8:
        for (size_t i = 0; i < static_cast<size_t>(mip.width) * mip.height; ++i) count(data[i * 4 + 3]);
        break;
    case TextureFormat::BC1:
        // 1-bit alpha: colour0 <= colour1 selects the 3-colour mode where index 3 is transparent.
        for (size_t b = 0; b < static_cast<size_t>(blocksX) * blocksY; ++b) {
            const uint8_t* block = data + b * 8;
            const uint16_t c0 = static_cast<uint16_t>(block[0] | (block[1] << 8));
            const uint16_t c1 = static_cast<uint16_t>(block[2] | (block[3] << 8));
            uint32_t indices;
            std::memcpy(&indices, block + 4, 4);
            for (int t = 0; t < 16; ++t) count(c0 <= c1 && ((indices >> (2 * t)) & 3u) == 3u ? 0u : 255u);
        }
        break;
    case TextureFormat::BC3:
        // Alpha block: two endpoints, 3-bit indices (8-value mode if a0 > a1, else 6 values + 0 / 255).
        for (size_t b = 0; b < static_cast<size_t>(blocksX) * blocksY; ++b) {
            const uint8_t* block = data + b * 16;
            const uint32_t a0 = block[0], a1 = block[1];
            uint32_t palette[8] = {a0, a1};
            if (a0 > a1)
                for (uint32_t i = 1; i < 7; ++i) palette[i + 1] = ((7 - i) * a0 + i * a1) / 7;
            else {
                for (uint32_t i = 1; i < 5; ++i) palette[i + 1] = ((5 - i) * a0 + i * a1) / 5;
                palette[6] = 0;
                palette[7] = 255;
            }
            uint64_t bits = 0;
            for (int i = 0; i < 6; ++i) bits |= static_cast<uint64_t>(block[2 + i]) << (8 * i);
            for (int t = 0; t < 16; ++t) count(palette[(bits >> (3 * t)) & 7u]);
        }
        break;
    default: return false;
    }
    if (total == 0) return false;
    out.cutout = static_cast<double>(cutout) / static_cast<double>(total);
    out.partial = static_cast<double>(partial) / static_cast<double>(total);
    return true;
}

bool loadHdrImage(const std::filesystem::path& path, HdrImage& out) {
    int width = 0, height = 0, channels = 0;
    float* data = stbi_loadf(path.string().c_str(), &width, &height, &channels, 3);
    if (!data) {
        LOG_ERROR("scene", "Failed to load HDR image '{}': {}", path.string(), stbi_failure_reason());
        return false;
    }
    out.width = static_cast<uint32_t>(width);
    out.height = static_cast<uint32_t>(height);
    out.rgb.assign(data, data + static_cast<size_t>(width) * height * 3);
    stbi_image_free(data);
    return true;
}

} // namespace scene
