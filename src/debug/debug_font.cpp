#include "debug/debug_font.h"

#include "core/log.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_TRUETYPE_IMPLEMENTATION
#include <stb_truetype.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>

namespace dbg {

namespace {

std::vector<uint8_t> readFile(const char* path) {
    std::vector<uint8_t> data;
    FILE* file = std::fopen(path, "rb");
    if (!file) return data;
    std::fseek(file, 0, SEEK_END);
    const long size = std::ftell(file);
    std::fseek(file, 0, SEEK_SET);
    if (size > 0) {
        data.resize(static_cast<size_t>(size));
        if (std::fread(data.data(), 1, data.size(), file) != data.size()) data.clear();
    }
    std::fclose(file);
    return data;
}

} // namespace

DebugFont::DebugFont() { makeFallbackAtlas(); }

void DebugFont::makeFallbackAtlas() {
    m_valid = false;
    m_atlasWidth = m_atlasHeight = 4;
    m_atlas.assign(16, 255);
    m_whiteUV = glm::vec2(0.5f);
}

bool DebugFont::bake(float pixelHeight) {
    static const char* const candidates[] = {
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    };

    pixelHeight = std::clamp(pixelHeight, 8.0f, 64.0f);
    for (const char* path : candidates) {
        const std::vector<uint8_t> ttf = readFile(path);
        if (ttf.empty()) continue;

        stbtt_fontinfo info;
        const int offset = stbtt_GetFontOffsetForIndex(ttf.data(), 0);
        if (offset < 0 || !stbtt_InitFont(&info, ttf.data(), offset)) continue;

        // Grow the atlas until all glyphs fit, leaving room for the white block.
        constexpr uint32_t kWhiteBlock = 4;
        for (uint32_t size = 256; size <= 2048; size *= 2) {
            std::vector<uint8_t> bitmap(static_cast<size_t>(size) * size, 0);
            stbtt_bakedchar baked[kCharCount];
            const int rows = stbtt_BakeFontBitmap(ttf.data(), offset, pixelHeight, bitmap.data(), static_cast<int>(size),
                                                  static_cast<int>(size), kFirstChar, kCharCount, baked);
            if (rows <= 0 || static_cast<uint32_t>(rows) + kWhiteBlock + 1 > size) continue;

            // Solid block in the bottom-right corner for untextured rectangles.
            for (uint32_t y = size - kWhiteBlock; y < size; ++y)
                for (uint32_t x = size - kWhiteBlock; x < size; ++x) bitmap[static_cast<size_t>(y) * size + x] = 255;

            const float scale = stbtt_ScaleForPixelHeight(&info, pixelHeight);
            int ascent = 0, descent = 0, lineGap = 0;
            stbtt_GetFontVMetrics(&info, &ascent, &descent, &lineGap);

            const float inv = 1.0f / static_cast<float>(size);
            for (int i = 0; i < kCharCount; ++i) {
                const stbtt_bakedchar& b = baked[i];
                Glyph& g = m_glyphs[i];
                g.x0 = b.xoff;
                g.y0 = b.yoff;
                g.x1 = b.xoff + static_cast<float>(b.x1 - b.x0);
                g.y1 = b.yoff + static_cast<float>(b.y1 - b.y0);
                g.u0 = static_cast<float>(b.x0) * inv;
                g.v0 = static_cast<float>(b.y0) * inv;
                g.u1 = static_cast<float>(b.x1) * inv;
                g.v1 = static_cast<float>(b.y1) * inv;
                g.advance = b.xadvance;
            }

            m_ascent = std::round(static_cast<float>(ascent) * scale);
            m_lineHeight = std::ceil(static_cast<float>(ascent - descent + lineGap) * scale);
            m_advance = m_glyphs['M' - kFirstChar].advance;
            m_atlasWidth = m_atlasHeight = size;
            m_atlas = std::move(bitmap);
            m_whiteUV = glm::vec2((static_cast<float>(size) - kWhiteBlock * 0.5f) * inv);
            m_valid = true;
            LOG_INFO("debug", "Debug font baked from '{}' at {:.0f} px ({}x{} atlas)", path, pixelHeight, size, size);
            return true;
        }
    }

    LOG_WARN("debug", "No usable monospace system font found: on-screen debug text is disabled");
    makeFallbackAtlas();
    return false;
}

float DebugFont::textWidth(std::string_view text) const {
    float width = 0.0f, line = 0.0f;
    for (const char c : text) {
        if (c == '\n') {
            width = std::max(width, line);
            line = 0.0f;
        } else if (const Glyph* g = glyph(c)) {
            line += g->advance;
        }
    }
    return std::max(width, line);
}

} // namespace dbg
