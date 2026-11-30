// Bitmap font for debug text: printable ASCII baked into a single-channel atlas from a
// monospace system font (stb_truetype). CPU-only; the debug renderer uploads the atlas.
#pragma once

#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace dbg {

struct Glyph {
    // Quad corners relative to the pen position on the baseline, in pixels.
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    // Atlas coordinates, normalized.
    float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
    float advance = 0.0f;
};

class DebugFont {
public:
    static constexpr int kFirstChar = 32;
    static constexpr int kCharCount = 95; // ' ' .. '~'

    DebugFont();

    // Tries a list of monospace system fonts. On failure the font stays "invalid": text draws
    // nothing, but the atlas still contains the white texel used for solid rectangles.
    bool bake(float pixelHeight);

    bool valid() const { return m_valid; }
    float lineHeight() const { return m_lineHeight; }
    float ascent() const { return m_ascent; }
    float advance() const { return m_advance; } // width of one character cell
    const Glyph* glyph(char c) const {
        const int index = static_cast<unsigned char>(c) - kFirstChar;
        return m_valid && index >= 0 && index < kCharCount ? &m_glyphs[index] : nullptr;
    }
    float textWidth(std::string_view text) const;

    uint32_t atlasWidth() const { return m_atlasWidth; }
    uint32_t atlasHeight() const { return m_atlasHeight; }
    const std::vector<uint8_t>& atlas() const { return m_atlas; }
    glm::vec2 whiteUV() const { return m_whiteUV; }

private:
    void makeFallbackAtlas();

    bool m_valid = false;
    float m_lineHeight = 16.0f;
    float m_ascent = 12.0f;
    float m_advance = 8.0f;
    std::array<Glyph, kCharCount> m_glyphs{};
    uint32_t m_atlasWidth = 0;
    uint32_t m_atlasHeight = 0;
    std::vector<uint8_t> m_atlas;
    glm::vec2 m_whiteUV{0.5f};
};

} // namespace dbg
