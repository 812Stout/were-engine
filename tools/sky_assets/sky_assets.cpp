// sky_assets: offline preparation of the astronomical assets in assets/sky (CPU only, no GPU).
//
// Inputs (never modified):
//   milky way/bsc5.json                    Yale Bright Star Catalogue, 5th revised edition (JSON transcription)
//   milky way/starmap_2020_4k.exr          NASA SVS Deep Star Maps 2020 (stars + Milky Way), 4096 x 2048, half RGB, ZIP
//   moon/lroc_color_16bit_srgb_4k.tif      NASA SVS CGI Moon Kit colour map (LROC WAC based), 4096 x 2048, RGB16, LZW, sRGB ICC
//   moon/ldem_16.tif                       NASA SVS CGI Moon Kit elevation (LOLA LDEM), 5760 x 2880, float32 km
//
// Outputs (assets/sky/generated):
//   stars.bin        per star: J2000 RA / Dec (rad), V magnitude, B-V, HR number
//   milkyway.bin     2048 x 1024 RGBA16F mip chain, equirectangular J2000 equatorial, catalogue stars removed,
//                    radiance in renderer units x 1e6 (1 unit = 5333 cd/m^2), calibrated against the catalogue photometry
//   moon_albedo.bin  2048 x 1024 RGBA16F mip chain, linear colour (sRGB decoded), normalised to mean luminance 1
//   moon_normal.bin  2048 x 1024 RGBA16F mip chain, surface normal in the local (east, north, up) frame from the LDEM
//   ASSET_REPORT.md  what was measured (projection test, photometric fit, statistics)
//
// File format of the .bin images (version 2): "WSKY" u32 version(2) u32 width u32 height u32 mipCount u32 format
// (1 = RGBA16F) f32 valueScale, then the mips from largest to smallest, tightly packed. The physical value of a texel
// is (stored value) x valueScale; the engine reads the scale from the header (WeatherRenderer::readSkyImage) and
// rejects other versions. Version 1 had no scale field; changing a file's storage scale under an unchanged version
// let an older engine build misread a regenerated milkyway.bin by 10^6 (RENDERING_REGRESSION_RECOVERY.md, R1).
#include <libdeflate.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kLuxPerUnit = 128000.0 / 24.0;      // renderer units: top-of-atmosphere sun 24 units ~ 128 klux
constexpr double kLuxMag0 = 2.54e-6;                  // illuminance of a V = 0 star (lux)

std::vector<uint8_t> readFile(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + p.string());
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

float halfToFloat(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else {
            float v = std::ldexp(static_cast<float>(m), -24);
            return s ? -v : v;
        }
    } else if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13);
    else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t floatToHalf(float v) {
    uint32_t f;
    std::memcpy(&f, &v, 4);
    const uint32_t s = (f >> 16) & 0x8000;
    int e = static_cast<int>((f >> 23) & 0xff) - 127 + 15;
    uint32_t m = f & 0x7fffff;
    if (((f >> 23) & 0xff) == 0xff) return static_cast<uint16_t>(s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(s);
        m |= 0x800000;
        const int shift = 14 - e;
        uint32_t hm = m >> shift;
        if ((m >> (shift - 1)) & 1) hm += 1;
        return static_cast<uint16_t>(s | hm);
    }
    uint32_t h = s | (static_cast<uint32_t>(e) << 10) | (m >> 13);
    if (m & 0x1000) h += 1; // round to nearest
    return static_cast<uint16_t>(h);
}

struct Image {
    int w = 0, h = 0, c = 0;
    std::vector<float> px;
    float* at(int x, int y) { return &px[(static_cast<size_t>(y) * w + x) * c]; }
    const float* at(int x, int y) const { return &px[(static_cast<size_t>(y) * w + x) * c]; }
};

// --- OpenEXR (scanline, ZIP, HALF channels) -------------------------------------------------------
Image readExr(const fs::path& path, std::string& report) {
    const std::vector<uint8_t> d = readFile(path);
    if (d.size() < 8 || std::memcmp(d.data(), "\x76\x2f\x31\x01", 4) != 0) throw std::runtime_error("not an EXR");
    size_t i = 8;
    std::vector<std::string> channels;
    int compression = -1, x0 = 0, y0 = 0, x1 = -1, y1 = -1;
    while (d[i] != 0) {
        std::string name(reinterpret_cast<const char*>(&d[i]));
        i += name.size() + 1;
        std::string type(reinterpret_cast<const char*>(&d[i]));
        i += type.size() + 1;
        uint32_t size;
        std::memcpy(&size, &d[i], 4);
        i += 4;
        const uint8_t* v = &d[i];
        if (name == "channels") {
            size_t k = 0;
            while (v[k] != 0) {
                std::string ch(reinterpret_cast<const char*>(v + k));
                k += ch.size() + 1;
                int32_t pixelType;
                std::memcpy(&pixelType, v + k, 4);
                if (pixelType != 1) throw std::runtime_error("EXR channel not HALF");
                k += 16;
                channels.push_back(ch);
            }
        } else if (name == "compression") compression = v[0];
        else if (name == "dataWindow") {
            int32_t b[4];
            std::memcpy(b, v, 16);
            x0 = b[0]; y0 = b[1]; x1 = b[2]; y1 = b[3];
        }
        i += size;
    }
    ++i;
    if (compression != 3) throw std::runtime_error("EXR compression must be ZIP (3)");
    const int w = x1 - x0 + 1, h = y1 - y0 + 1, nc = static_cast<int>(channels.size());
    const int blocks = (h + 15) / 16;
    std::vector<uint64_t> offsets(blocks);
    std::memcpy(offsets.data(), &d[i], 8 * static_cast<size_t>(blocks));
    Image img;
    img.w = w; img.h = h; img.c = 3;
    img.px.assign(static_cast<size_t>(w) * h * 3, 0.0f);
    std::map<std::string, int> target{{"R", 0}, {"G", 1}, {"B", 2}};
    libdeflate_decompressor* dec = libdeflate_alloc_decompressor();
    std::vector<uint8_t> raw, tmp;
    for (int b = 0; b < blocks; ++b) {
        size_t o = offsets[b];
        int32_t y, size;
        std::memcpy(&y, &d[o], 4);
        std::memcpy(&size, &d[o + 4], 4);
        const int rows = std::min(16, h - (y - y0));
        const size_t expected = static_cast<size_t>(rows) * w * nc * 2;
        tmp.resize(expected);
        size_t actual = 0;
        if (static_cast<size_t>(size) == expected) std::memcpy(tmp.data(), &d[o + 8], expected);
        else if (libdeflate_zlib_decompress(dec, &d[o + 8], size, tmp.data(), expected, &actual) != LIBDEFLATE_SUCCESS || actual != expected)
            throw std::runtime_error("EXR block decompression failed");
        else {
            for (size_t k = 1; k < expected; ++k) tmp[k] = static_cast<uint8_t>(tmp[k - 1] + tmp[k] - 128);
            raw.resize(expected);
            const size_t half = (expected + 1) / 2;
            for (size_t k = 0; k < expected; ++k) raw[k] = (k & 1) ? tmp[half + k / 2] : tmp[k / 2];
            tmp.swap(raw);
        }
        for (int r = 0; r < rows; ++r)
            for (int ch = 0; ch < nc; ++ch) {
                const auto t = target.find(channels[ch]);
                const uint16_t* src = reinterpret_cast<const uint16_t*>(&tmp[(static_cast<size_t>(r) * nc + ch) * w * 2]);
                if (t == target.end()) continue;
                for (int x = 0; x < w; ++x) img.at(x, y - y0 + r)[t->second] = halfToFloat(src[x]);
            }
    }
    libdeflate_free_decompressor(dec);
    std::ostringstream s;
    s << "EXR " << path.filename().string() << ": " << w << " x " << h << ", channels";
    for (auto& c : channels) s << " " << c;
    s << ", HALF, ZIP (16-line blocks), scanline, no chromaticities attribute (assumed linear Rec.709/sRGB primaries)\n";
    report += s.str();
    return img;
}

// --- TIFF (baseline, strips, no predictor): float32 1-channel uncompressed or uint16 RGB LZW ---------
std::vector<uint8_t> lzwDecode(const uint8_t* src, size_t n, size_t expected) {
    std::vector<uint8_t> out;
    out.reserve(expected);
    std::vector<std::vector<uint8_t>> table(4096);
    auto reset = [&] {
        for (int k = 0; k < 256; ++k) table[k] = {static_cast<uint8_t>(k)};
        for (int k = 256; k < 4096; ++k) table[k].clear();
    };
    reset();
    int next = 258, bits = 9, prev = -1;
    size_t bitPos = 0;
    while (true) {
        if ((bitPos + bits) > n * 8) break;
        uint32_t code = 0;
        for (int b = 0; b < bits; ++b, ++bitPos) code = (code << 1) | ((src[bitPos >> 3] >> (7 - (bitPos & 7))) & 1);
        if (code == 257) break;
        if (code == 256) {
            reset();
            next = 258;
            bits = 9;
            prev = -1;
            continue;
        }
        std::vector<uint8_t> entry;
        if (code < static_cast<uint32_t>(next) && !table[code].empty()) entry = table[code];
        else if (prev >= 0) {
            entry = table[prev];
            entry.push_back(table[prev][0]);
        } else break;
        out.insert(out.end(), entry.begin(), entry.end());
        if (prev >= 0 && next < 4096) {
            table[next] = table[prev];
            table[next].push_back(entry[0]);
            ++next;
        }
        prev = static_cast<int>(code);
        if (next + 1 >= (1 << bits) && bits < 12) ++bits; // TIFF "early change"
    }
    return out;
}

struct TiffInfo {
    int w = 0, h = 0, spp = 1, bits = 0, compression = 1, sampleFormat = 1, rowsPerStrip = 0, photometric = 0;
    std::vector<uint64_t> stripOffsets, stripBytes;
    std::string iccDescription;
};

Image readTiff(const fs::path& path, std::string& report) {
    const std::vector<uint8_t> d = readFile(path);
    if (d[0] != 'I' || d[1] != 'I') throw std::runtime_error("only little-endian TIFF supported");
    auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, &d[o], 2); return v; };
    auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, &d[o], 4); return v; };
    const size_t ifd = u32(4);
    const int n = u16(ifd);
    TiffInfo t;
    for (int k = 0; k < n; ++k) {
        const size_t e = ifd + 2 + 12 * static_cast<size_t>(k);
        const uint16_t tag = u16(e), type = u16(e + 2);
        const uint32_t count = u32(e + 4);
        const size_t typeSize = type == 3 ? 2 : type == 4 ? 4 : 1;
        const size_t valueOffset = count * typeSize > 4 ? u32(e + 8) : e + 8;
        auto value = [&](uint32_t idx) -> uint64_t { return type == 3 ? u16(valueOffset + 2 * idx) : type == 4 ? u32(valueOffset + 4 * idx) : d[valueOffset + idx]; };
        switch (tag) {
        case 256: t.w = static_cast<int>(value(0)); break;
        case 257: t.h = static_cast<int>(value(0)); break;
        case 258: t.bits = static_cast<int>(value(0)); break;
        case 259: t.compression = static_cast<int>(value(0)); break;
        case 262: t.photometric = static_cast<int>(value(0)); break;
        case 273: for (uint32_t c = 0; c < count; ++c) t.stripOffsets.push_back(value(c)); break;
        case 277: t.spp = static_cast<int>(value(0)); break;
        case 278: t.rowsPerStrip = static_cast<int>(value(0)); break;
        case 279: for (uint32_t c = 0; c < count; ++c) t.stripBytes.push_back(value(c)); break;
        case 339: t.sampleFormat = static_cast<int>(value(0)); break;
        case 317: if (value(0) != 1) throw std::runtime_error("TIFF predictor not supported"); break;
        case 34675: {
            // ICC profile: the 'desc' tag holds the profile description.
            const uint8_t* icc = &d[valueOffset];
            const uint32_t tagCount = (icc[128] << 24) | (icc[129] << 16) | (icc[130] << 8) | icc[131];
            for (uint32_t q = 0; q < tagCount; ++q) {
                const uint8_t* te = icc + 132 + 12 * q;
                if (std::memcmp(te, "desc", 4) == 0) {
                    const uint32_t off = (te[4] << 24) | (te[5] << 16) | (te[6] << 8) | te[7];
                    const uint8_t* desc = icc + off;
                    if (std::memcmp(desc, "desc", 4) == 0) {
                        const uint32_t len = (desc[8] << 24) | (desc[9] << 16) | (desc[10] << 8) | desc[11];
                        t.iccDescription.assign(reinterpret_cast<const char*>(desc + 12), std::max<uint32_t>(len, 1) - 1);
                    } else if (std::memcmp(desc, "mluc", 4) == 0) {
                        const uint32_t len = (desc[20] << 24) | (desc[21] << 16) | (desc[22] << 8) | desc[23];
                        const uint32_t so = (desc[24] << 24) | (desc[25] << 16) | (desc[26] << 8) | desc[27];
                        for (uint32_t c = 0; c + 1 < len; c += 2) t.iccDescription += static_cast<char>(desc[so + c + 1]);
                    }
                }
            }
            break;
        }
        default: break;
        }
    }
    Image img;
    img.w = t.w; img.h = t.h; img.c = t.spp;
    img.px.resize(static_cast<size_t>(t.w) * t.h * t.spp);
    const size_t rowBytes = static_cast<size_t>(t.w) * t.spp * (t.bits / 8);
    int row = 0;
    for (size_t s = 0; s < t.stripOffsets.size() && row < t.h; ++s) {
        const int rows = std::min(t.rowsPerStrip, t.h - row);
        const size_t expected = rowBytes * rows;
        std::vector<uint8_t> strip;
        if (t.compression == 1) strip.assign(d.begin() + t.stripOffsets[s], d.begin() + t.stripOffsets[s] + expected);
        else if (t.compression == 5) strip = lzwDecode(&d[t.stripOffsets[s]], t.stripBytes[s], expected);
        else throw std::runtime_error("TIFF compression not supported");
        if (strip.size() < expected) throw std::runtime_error("TIFF strip too short");
        for (int r = 0; r < rows; ++r)
            for (int x = 0; x < t.w * t.spp; ++x) {
                const uint8_t* p = &strip[r * rowBytes + static_cast<size_t>(x) * (t.bits / 8)];
                float v;
                if (t.bits == 32 && t.sampleFormat == 3) std::memcpy(&v, p, 4);
                else if (t.bits == 16) { uint16_t q; std::memcpy(&q, p, 2); v = q / 65535.0f; }
                else v = p[0] / 255.0f;
                img.px[(static_cast<size_t>(row + r) * t.w) * t.spp + x] = v;
            }
        row += rows;
    }
    std::ostringstream s;
    s << "TIFF " << path.filename().string() << ": " << t.w << " x " << t.h << ", " << t.spp << " x " << t.bits << " bit "
      << (t.sampleFormat == 3 ? "float" : "unsigned") << ", compression " << (t.compression == 5 ? "LZW" : "none")
      << (t.iccDescription.empty() ? "" : ", ICC profile '" + t.iccDescription + "'") << "\n";
    report += s.str();
    return img;
}

// --- Bright Star Catalogue (JSON) -------------------------------------------------------------------
struct Star {
    double ra = 0, dec = 0; // J2000, radians
    float vmag = 99, bv = 0.6f;
    uint32_t hr = 0;
};

// Minimal JSON scanner for the catalogue's structure: an array of objects whose values are strings or
// nested arrays of objects (Notes). Collects the top-level string fields of every object.
std::vector<std::map<std::string, std::string>> parseCatalogue(const std::string& text) {
    std::vector<std::map<std::string, std::string>> out;
    size_t i = 0;
    auto skipWs = [&] { while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i; };
    auto readString = [&]() {
        std::string s;
        ++i; // opening quote
        while (i < text.size() && text[i] != '"') {
            if (text[i] == '\\' && i + 1 < text.size()) { s += text[i + 1]; i += 2; continue; }
            s += text[i++];
        }
        ++i;
        return s;
    };
    std::function<void()> skipValue;
    skipValue = [&] {
        skipWs();
        if (text[i] == '"') { readString(); return; }
        if (text[i] == '[' || text[i] == '{') {
            const char close = text[i] == '[' ? ']' : '}';
            ++i;
            while (true) {
                skipWs();
                if (text[i] == close) { ++i; return; }
                if (close == '}') { readString(); skipWs(); ++i; } // key ':'
                skipValue();
                skipWs();
                if (text[i] == ',') ++i;
            }
        }
        while (i < text.size() && text[i] != ',' && text[i] != '}' && text[i] != ']') ++i; // number / literal
    };
    skipWs();
    if (text[i] != '[') throw std::runtime_error("catalogue: expected array");
    ++i;
    while (true) {
        skipWs();
        if (text[i] == ']') break;
        if (text[i] != '{') throw std::runtime_error("catalogue: expected object");
        ++i;
        std::map<std::string, std::string> obj;
        while (true) {
            skipWs();
            if (text[i] == '}') { ++i; break; }
            std::string key = readString();
            skipWs();
            ++i; // ':'
            skipWs();
            if (text[i] == '"') obj[key] = readString();
            else skipValue();
            skipWs();
            if (text[i] == ',') ++i;
        }
        out.push_back(std::move(obj));
        skipWs();
        if (text[i] == ',') ++i;
    }
    return out;
}

// "00h 05m 09.9s" -> radians; "+45° 13′ 45″" -> radians (any non-digit separators).
std::vector<double> numbersIn(const std::string& s) {
    std::vector<double> v;
    size_t i = 0;
    while (i < s.size()) {
        if (std::isdigit(static_cast<unsigned char>(s[i])) || s[i] == '.') {
            size_t j = i;
            while (j < s.size() && (std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '.')) ++j;
            v.push_back(std::atof(s.substr(i, j - i).c_str()));
            i = j;
        } else ++i;
    }
    return v;
}

std::vector<Star> loadStars(const fs::path& path, std::string& report) {
    const std::vector<uint8_t> bytes = readFile(path);
    const auto objects = parseCatalogue(std::string(bytes.begin(), bytes.end()));
    std::vector<Star> stars;
    int noMag = 0, noColour = 0;
    for (const auto& o : objects) {
        auto ra = o.find("RA"), dec = o.find("Dec"), vm = o.find("Vmag");
        if (ra == o.end() || dec == o.end() || vm == o.end() || vm->second.empty()) { ++noMag; continue; }
        Star s;
        const auto r = numbersIn(ra->second), d = numbersIn(dec->second);
        if (r.size() < 3 || d.size() < 3) { ++noMag; continue; }
        s.ra = (r[0] + r[1] / 60.0 + r[2] / 3600.0) * 15.0 * kPi / 180.0;
        const double sign = dec->second.find('-') != std::string::npos ? -1.0 : 1.0;
        s.dec = sign * (d[0] + d[1] / 60.0 + d[2] / 3600.0) * kPi / 180.0;
        s.vmag = static_cast<float>(std::atof(vm->second.c_str()));
        auto bv = o.find("B-V");
        if (bv != o.end() && !bv->second.empty()) s.bv = static_cast<float>(std::atof(bv->second.c_str()));
        else ++noColour;
        auto hr = o.find("HR");
        if (hr != o.end()) s.hr = static_cast<uint32_t>(std::atoi(hr->second.c_str()));
        stars.push_back(s);
    }
    std::ostringstream ss;
    ss << "Catalogue " << path.filename().string() << ": " << objects.size() << " entries, " << stars.size() << " stars with positions and V, "
       << noMag << " without (novae / non-stellar entries removed from BSC5), " << noColour << " without B-V (B-V 0.6 assumed)\n";
    report += ss.str();
    return stars;
}

// --- output ---------------------------------------------------------------------------------------------
Image boxDownsample(const Image& src, int w, int h) {
    Image out;
    out.w = w; out.h = h; out.c = src.c;
    out.px.assign(static_cast<size_t>(w) * h * src.c, 0.0f);
    const double sx = static_cast<double>(src.w) / w, sy = static_cast<double>(src.h) / h;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int xa = static_cast<int>(x * sx), xb = std::max(xa + 1, static_cast<int>((x + 1) * sx));
            const int ya = static_cast<int>(y * sy), yb = std::max(ya + 1, static_cast<int>((y + 1) * sy));
            float* o = out.at(x, y);
            for (int yy = ya; yy < yb; ++yy)
                for (int xx = xa; xx < xb; ++xx)
                    for (int c = 0; c < src.c; ++c) o[c] += src.at(xx, yy)[c];
            const float inv = 1.0f / static_cast<float>((xb - xa) * (yb - ya));
            for (int c = 0; c < src.c; ++c) o[c] *= inv;
        }
    return out;
}

void writeMips(const fs::path& path, Image img, bool renormaliseNormals = false, float valueScale = 1.0f) {
    if (img.c != 4) {
        Image rgba;
        rgba.w = img.w; rgba.h = img.h; rgba.c = 4;
        rgba.px.assign(static_cast<size_t>(img.w) * img.h * 4, 1.0f);
        for (size_t p = 0; p < static_cast<size_t>(img.w) * img.h; ++p)
            for (int c = 0; c < std::min(img.c, 4); ++c) rgba.px[p * 4 + c] = img.px[p * img.c + c];
        img = std::move(rgba);
    }
    std::vector<Image> mips{img};
    while (mips.back().w > 1 || mips.back().h > 1) {
        Image m = boxDownsample(mips.back(), std::max(1, mips.back().w / 2), std::max(1, mips.back().h / 2));
        if (renormaliseNormals)
            for (size_t p = 0; p < static_cast<size_t>(m.w) * m.h; ++p) {
                float* n = &m.px[p * 4];
                const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (len > 1e-6f) for (int c = 0; c < 3; ++c) n[c] /= len;
            }
        mips.push_back(std::move(m));
    }
    std::ofstream out(path, std::ios::binary);
    uint32_t scaleBits = 0;
    std::memcpy(&scaleBits, &valueScale, sizeof(scaleBits));
    const uint32_t header[7] = {0x594b5357u /* "WSKY" */, 2u, static_cast<uint32_t>(img.w), static_cast<uint32_t>(img.h),
                                static_cast<uint32_t>(mips.size()), 1u, scaleBits};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (const Image& m : mips) {
        std::vector<uint16_t> half(m.px.size());
        for (size_t k = 0; k < half.size(); ++k) half[k] = floatToHalf(m.px[k]);
        out.write(reinterpret_cast<const char*>(half.data()), static_cast<std::streamsize>(half.size() * 2));
    }
}

float lum(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }
float srgbToLinear(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }

// Pixel of an equatorial direction for one of the four candidate equirectangular conventions.
void raDecToPixel(double ra, double dec, int convention, int w, int h, double& x, double& y) {
    double u = ra / (2.0 * kPi);
    switch (convention) {
    case 0: u = 0.5 - u; break; // RA 0 at the centre, increasing to the left (sky seen from inside)
    case 1: u = 0.5 + u; break; // RA 0 at the centre, increasing to the right
    case 2: u = 1.0 - u; break; // RA 0 at the left edge, increasing to the left
    default: break;             // RA 0 at the left edge, increasing to the right
    }
    u -= std::floor(u);
    x = u * w - 0.5;
    y = (0.5 - dec / kPi) * h - 0.5;
}

float pixelSolidAngle(int y, int w, int h) {
    const double lat = kPi * (0.5 - (y + 0.5) / h);
    return static_cast<float>((2.0 * kPi / w) * (kPi / h) * std::cos(lat));
}

} // namespace

int main(int argc, char** argv) {
    try {
        const fs::path root = argc > 1 ? fs::path(argv[1]) : fs::path("assets/sky");
        const fs::path outDir = root / "generated";
        fs::create_directories(outDir);
        std::string report = "# Generated sky asset report\n\nProduced by tools/sky_assets (offline, CPU). Inputs are never modified.\n\n## Inputs\n\n```\n";

        // --- stars ---------------------------------------------------------------------------------------
        std::vector<Star> stars = loadStars(root / "milky way" / "bsc5.json", report);
        {
            std::ofstream out(outDir / "stars.bin", std::ios::binary);
            const uint32_t header[3] = {0x52545357u /* "WSTR" */, 1u, static_cast<uint32_t>(stars.size())};
            out.write(reinterpret_cast<const char*>(header), sizeof(header));
            for (const Star& s : stars) {
                const float rec[4] = {static_cast<float>(s.ra), static_cast<float>(s.dec), s.vmag, s.bv};
                out.write(reinterpret_cast<const char*>(rec), sizeof(rec));
                out.write(reinterpret_cast<const char*>(&s.hr), 4);
            }
        }

        // --- Milky Way map -------------------------------------------------------------------------------
        Image map = readExr(root / "milky way" / "starmap_2020_4k.exr", report);
        std::vector<Star> byMag = stars;
        std::sort(byMag.begin(), byMag.end(), [](const Star& a, const Star& b) { return a.vmag < b.vmag; });

        // Projection: score each convention by the peak-to-background contrast at the 200 brightest stars.
        auto localPeak = [&](double fx, double fy, float& peak, float& bg) {
            const int cx = static_cast<int>(std::lround(fx)), cy = static_cast<int>(std::lround(fy));
            peak = 0.0f;
            std::vector<float> ring;
            for (int dy = -8; dy <= 8; ++dy)
                for (int dx = -8; dx <= 8; ++dx) {
                    const int x = ((cx + dx) % map.w + map.w) % map.w, y = std::clamp(cy + dy, 0, map.h - 1);
                    const float l = lum(map.at(x, y));
                    const int r2 = dx * dx + dy * dy;
                    if (r2 <= 4) peak = std::max(peak, l);
                    else if (r2 >= 36) ring.push_back(l);
                }
            std::nth_element(ring.begin(), ring.begin() + ring.size() / 2, ring.end());
            bg = ring[ring.size() / 2];
        };
        int convention = 0;
        double best = -1.0;
        std::ostringstream proj;
        for (int c = 0; c < 4; ++c) {
            double score = 0.0;
            for (int k = 0; k < 200; ++k) {
                double x, y;
                raDecToPixel(byMag[k].ra, byMag[k].dec, c, map.w, map.h, x, y);
                float peak, bg;
                localPeak(x, y, peak, bg);
                score += std::log10(std::max(peak / std::max(bg, 1e-12f), 1.0f));
            }
            proj << "convention " << c << ": mean log10 contrast at the 200 brightest catalogue stars " << score / 200.0 << "\n";
            if (score > best) { best = score; convention = c; }
        }
        const char* conventionNames[4] = {"RA 0h at the centre, RA increasing to the left (sky seen from inside)",
                                          "RA 0h at the centre, RA increasing to the right", "RA 0h at the left edge, increasing to the left",
                                          "RA 0h at the left edge, increasing to the right"};

        // Photometric calibration: aperture photometry of isolated catalogue stars, V 3.0 .. 5.5.
        // Aperture radius 3 px (0.26 deg), background = median of the 6..8 px annulus.
        std::vector<double> ratios;
        std::vector<std::pair<double, double>> linearity; // (V, log10 flux)
        for (const Star& s : stars) {
            if (s.vmag < 3.0f || s.vmag > 5.5f) continue;
            double fx, fy;
            raDecToPixel(s.ra, s.dec, convention, map.w, map.h, fx, fy);
            const int cx = static_cast<int>(std::lround(fx)), cy = static_cast<int>(std::lround(fy));
            if (cy < 10 || cy >= map.h - 10) continue;
            std::vector<float> ring;
            double sum = 0.0, area = 0.0;
            for (int dy = -8; dy <= 8; ++dy)
                for (int dx = -8; dx <= 8; ++dx) {
                    const int x = ((cx + dx) % map.w + map.w) % map.w, y = cy + dy;
                    const int r2 = dx * dx + dy * dy;
                    const float l = lum(map.at(x, y));
                    if (r2 <= 9) { sum += l * pixelSolidAngle(y, map.w, map.h); area += pixelSolidAngle(y, map.w, map.h); }
                    else if (r2 >= 36 && r2 <= 64) ring.push_back(l);
                }
            std::nth_element(ring.begin(), ring.begin() + ring.size() / 2, ring.end());
            const double bg = ring[ring.size() / 2];
            const double flux = sum - bg * area; // map units x sr
            if (flux <= 0.0) continue;
            ratios.push_back(flux / std::pow(10.0, -0.4 * s.vmag));
            linearity.push_back({s.vmag, std::log10(flux)});
        }
        std::sort(ratios.begin(), ratios.end());
        const double k = ratios[ratios.size() / 2]; // map units x sr per unit relative flux (V = 0)
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        for (auto& p : linearity) { sx += p.first; sy += p.second; sxx += p.first * p.first; sxy += p.first * p.second; }
        const double nn = static_cast<double>(linearity.size());
        const double slope = (nn * sxy - sx * sy) / (nn * sxx - sx * sx);
        // Map value -> radiance in renderer units: a V = 0 star delivers kLuxMag0 lux = kLuxMag0 / kLuxPerUnit units.
        const double scale = (kLuxMag0 / kLuxPerUnit) / k;

        // Remove the catalogue stars (rendered as points by the engine): replace each star's disc by the
        // annulus median. Radius grows with brightness (the map draws bright stars with wider profiles).
        Image clean = map;
        int removed = 0;
        for (const Star& s : stars) {
            double fx, fy;
            raDecToPixel(s.ra, s.dec, convention, map.w, map.h, fx, fy);
            const int cx = static_cast<int>(std::lround(fx)), cy = static_cast<int>(std::lround(fy));
            const int radius = std::clamp(static_cast<int>(std::ceil(2.0 + 0.9 * (5.0 - s.vmag))), 2, 9);
            std::array<std::vector<float>, 3> ring;
            for (int dy = -radius - 3; dy <= radius + 3; ++dy)
                for (int dx = -radius - 3; dx <= radius + 3; ++dx) {
                    const int r2 = dx * dx + dy * dy;
                    if (r2 <= (radius + 1) * (radius + 1) || r2 > (radius + 3) * (radius + 3)) continue;
                    const int x = ((cx + dx) % map.w + map.w) % map.w, y = std::clamp(cy + dy, 0, map.h - 1);
                    for (int c = 0; c < 3; ++c) ring[c].push_back(map.at(x, y)[c]);
                }
            float med[3];
            for (int c = 0; c < 3; ++c) {
                std::nth_element(ring[c].begin(), ring[c].begin() + ring[c].size() / 2, ring[c].end());
                med[c] = ring[c][ring[c].size() / 2];
            }
            for (int dy = -radius; dy <= radius; ++dy)
                for (int dx = -radius; dx <= radius; ++dx) {
                    if (dx * dx + dy * dy > radius * radius) continue;
                    const int x = ((cx + dx) % map.w + map.w) % map.w, y = std::clamp(cy + dy, 0, map.h - 1);
                    for (int c = 0; c < 3; ++c) clean.at(x, y)[c] = std::min(clean.at(x, y)[c], med[c]);
                }
            ++removed;
        }
        // Into renderer units, then re-project to the engine convention (RA 0 at u = 0, RA increasing
        // with u; v = 0 at Dec +90) and downsample to 2048 x 1024.
        Image engine;
        engine.w = map.w; engine.h = map.h; engine.c = 3;
        engine.px.resize(clean.px.size());
        double totalE = 0.0, removedE = 0.0;
        for (int y = 0; y < map.h; ++y)
            for (int x = 0; x < map.w; ++x) {
                const double ra = (x + 0.5) / map.w * 2.0 * kPi, dec = kPi * (0.5 - (y + 0.5) / map.h);
                double fx, fy;
                raDecToPixel(ra, dec, convention, map.w, map.h, fx, fy);
                const int sxp = (static_cast<int>(std::lround(fx)) % map.w + map.w) % map.w, syp = std::clamp(static_cast<int>(std::lround(fy)), 0, map.h - 1);
                for (int c = 0; c < 3; ++c) engine.at(x, y)[c] = static_cast<float>(clean.at(sxp, syp)[c] * scale);
                const double om = pixelSolidAngle(y, map.w, map.h);
                totalE += lum(engine.at(x, y)) * om;
                removedE += (lum(map.at(sxp, syp)) - lum(clean.at(sxp, syp))) * scale * om;
            }
        Image mw = boxDownsample(engine, 2048, 1024);
        // Stored x 1e6: radiance of ~1e-8 units is below half-float precision. The header's valueScale (1e-6)
        // tells the engine how to get back to physical radiance.
        Image stored = mw;
        for (float& v : stored.px) v *= 1e6f;
        writeMips(outDir / "milkyway.bin", stored, false, 1e-6f);

        // Surface brightness statistics (mag / arcsec^2: L[cd/m^2] = 10.8e4 x 10^(-0.4 m)).
        auto magArcsec = [](double units) { return -2.5 * std::log10(std::max(units * kLuxPerUnit, 1e-30) / 10.8e4); };
        std::vector<float> lums;
        for (size_t p = 0; p < mw.px.size() / 3; ++p) lums.push_back(lum(&mw.px[p * 3]));
        std::vector<float> sorted = lums;
        std::sort(sorted.begin(), sorted.end());
        auto at = [&](double ra, double dec) {
            const int x = static_cast<int>(ra / 360.0 * 2048) % 2048, y = std::clamp(static_cast<int>((0.5 - dec / 180.0) * 1024), 0, 1023);
            double s = 0;
            int n = 0;
            for (int dy = -3; dy <= 3; ++dy)
                for (int dx = -3; dx <= 3; ++dx) { s += lums[static_cast<size_t>(std::clamp(y + dy, 0, 1023)) * 2048 + (x + dx + 2048) % 2048]; ++n; }
            return s / n;
        };
        std::ostringstream st;
        st << "\nMilky Way map projection test (catalogue positions vs map peaks):\n" << proj.str() << "-> chosen: " << conventionNames[convention]
           << "\n\nPhotometric calibration (aperture photometry of " << ratios.size() << " catalogue stars V 3.0-5.5):\n"
           << "  map flux per unit relative V flux (median): " << k << " (interquartile " << ratios[ratios.size() / 4] << " .. " << ratios[ratios.size() * 3 / 4]
           << ")\n  log10 flux vs V slope: " << slope << " (ideal -0.4: the map is linear in flux if close)\n"
           << "  scale to renderer radiance units: " << scale << " (V=0 star = " << kLuxMag0 << " lux, 1 unit = " << kLuxPerUnit << " lux)\n\n"
           << "Catalogue stars removed from the map: " << removed << "; their share of the map's total flux: " << removedE / (totalE + removedE) << "\n"
           << "Total diffuse starlight + Milky Way (catalogue stars removed), integrated over the sphere: " << totalE * kLuxPerUnit << " lux x sr\n"
           << "Surface brightness of the cleaned map (V-equivalent, mag/arcsec^2): median " << magArcsec(sorted[sorted.size() / 2]) << ", 95th percentile "
           << magArcsec(sorted[sorted.size() * 95 / 100]) << ", 99.9th " << magArcsec(sorted[sorted.size() * 999 / 1000]) << "\n"
           << "  galactic centre (RA 266.4, Dec -28.9): " << magArcsec(at(266.405, -28.936)) << "\n"
           << "  Sagittarius star cloud (RA 271, Dec -27): " << magArcsec(at(271.0, -27.0)) << "\n"
           << "  north galactic pole (RA 192.9, Dec 27.1): " << magArcsec(at(192.859, 27.128)) << "\n"
           << "  Cygnus (RA 305, Dec 40): " << magArcsec(at(305.0, 40.0)) << "\n";
        report += st.str();

        // --- Moon colour --------------------------------------------------------------------------------
        Image moonColour = readTiff(root / "moon" / "lroc_color_16bit_srgb_4k.tif", report);
        double meanLum = 0.0, weight = 0.0;
        for (int y = 0; y < moonColour.h; ++y) {
            const double wgt = std::cos(kPi * (0.5 - (y + 0.5) / moonColour.h));
            for (int x = 0; x < moonColour.w; ++x) {
                float* p = moonColour.at(x, y);
                for (int c = 0; c < 3; ++c) p[c] = srgbToLinear(p[c]);
                meanLum += lum(p) * wgt;
                weight += wgt;
            }
        }
        meanLum /= weight;
        // Near side (|lon| < 90) mean, for the record.
        double nearLum = 0.0, nearW = 0.0;
        for (int y = 0; y < moonColour.h; ++y)
            for (int x = moonColour.w / 4; x < moonColour.w * 3 / 4; ++x) {
                const double wgt = std::cos(kPi * (0.5 - (y + 0.5) / moonColour.h));
                nearLum += lum(moonColour.at(x, y)) * wgt;
                nearW += wgt;
            }
        nearLum /= nearW;
        // Normalised to the NEAR-SIDE mean (the hemisphere the photometric phase law describes).
        for (float& v : moonColour.px) v = static_cast<float>(v / nearLum);
        writeMips(outDir / "moon_albedo.bin", boxDownsample(moonColour, 2048, 1024));

        // --- Moon normals --------------------------------------------------------------------------------
        Image dem = readTiff(root / "moon" / "ldem_16.tif", report);
        float zmin = 1e9f, zmax = -1e9f;
        for (float v : dem.px) { zmin = std::min(zmin, v); zmax = std::max(zmax, v); }
        Image dem2 = boxDownsample(dem, 2048, 1024);
        Image normals;
        normals.w = 2048; normals.h = 1024; normals.c = 3;
        normals.px.resize(2048 * 1024 * 3);
        const double R = 1737.4; // km
        double maxSlope = 0.0;
        for (int y = 0; y < 1024; ++y) {
            const double lat = kPi * (0.5 - (y + 0.5) / 1024.0);
            const double dxKm = R * std::max(std::cos(lat), 1e-3) * (2.0 * kPi / 2048.0), dyKm = R * (kPi / 1024.0);
            for (int x = 0; x < 2048; ++x) {
                const float e = dem2.at((x + 1) % 2048, y)[0] - dem2.at((x + 2047) % 2048, y)[0];
                const float n = dem2.at(x, std::max(y - 1, 0))[0] - dem2.at(x, std::min(y + 1, 1023))[0];
                const double gx = e / (2.0 * dxKm), gy = n / (2.0 * dyKm);
                maxSlope = std::max(maxSlope, std::atan(std::sqrt(gx * gx + gy * gy)) * 180.0 / kPi);
                double nx = -gx, ny = -gy, nz = 1.0;
                const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
                float* o = normals.at(x, y);
                o[0] = static_cast<float>(nx / len); o[1] = static_cast<float>(ny / len); o[2] = static_cast<float>(nz / len);
            }
        }
        writeMips(outDir / "moon_normal.bin", normals, true);
        std::ostringstream ms;
        ms << "\nMoon colour map: sRGB decoded with the IEC 61966-2.1 transfer function; mean linear luminance (area weighted) "
           << meanLum << " (near side " << nearLum << "); stored normalised to near-side mean 1 (an albedo pattern, not absolute reflectance -\n"
           << "  the engine anchors the disc's brightness to the lunar photometric phase law instead).\n"
           << "Moon elevation: " << zmin << " .. " << zmax << " km relative to the 1737.4 km sphere; normals from central differences at 2048 x 1024 "
           << "(~5.3 km/px at the equator); steepest slope at that resolution " << maxSlope << " deg. Relief not exaggerated.\n";
        report += ms.str();
        report += "```\n";
        std::ofstream(outDir / "ASSET_REPORT.md") << report;
        std::printf("%s", report.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sky_assets: %s\n", e.what());
        return 1;
    }
}
