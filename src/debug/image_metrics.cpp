#include "debug/image_metrics.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

namespace dbg {

namespace {

double toneMap(double x) { return std::pow(std::max(x, 0.0) / (1.0 + std::max(x, 0.0)), 1.0 / 2.2); }
double luminance(const float* p) { return 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]; }

} // namespace

void scaleImage(HdrImage& image, float scale) {
    for (float& v : image.rgb) v *= scale;
}

double gradientEnergy(const HdrImage& image) {
    if (!image.valid()) return 0.0;
    const uint32_t w = image.width, h = image.height;
    std::vector<double> t(static_cast<size_t>(w) * h);
    for (size_t i = 0; i < t.size(); ++i) t[i] = toneMap(luminance(&image.rgb[i * 3])) * 255.0;
    double sum = 0.0;
    for (uint32_t y = 0; y + 1 < h; ++y)
        for (uint32_t x = 0; x + 1 < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            sum += std::abs(t[i + 1] - t[i]) + std::abs(t[i + w] - t[i]);
        }
    return sum / (static_cast<double>(w - 1) * (h - 1));
}

double edgeDetailRatio(const HdrImage& image, const HdrImage& reference, double threshold) {
    if (!image.valid() || !reference.valid() || image.rgb.size() != reference.rgb.size()) return -1.0;
    const uint32_t w = image.width, h = image.height;
    std::vector<double> a(static_cast<size_t>(w) * h), r(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = toneMap(luminance(&image.rgb[i * 3])) * 255.0;
        r[i] = toneMap(luminance(&reference.rgb[i * 3])) * 255.0;
    }
    double sumA = 0.0, sumR = 0.0;
    for (uint32_t y = 0; y + 1 < h; ++y)
        for (uint32_t x = 0; x + 1 < w; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const double gr = std::abs(r[i + 1] - r[i]) + std::abs(r[i + w] - r[i]);
            if (gr < threshold) continue;
            sumR += gr;
            sumA += std::abs(a[i + 1] - a[i]) + std::abs(a[i + w] - a[i]);
        }
    return sumR > 0.0 ? sumA / sumR : -1.0;
}

double temporalError(const HdrImage& a0, const HdrImage& a1, const HdrImage& r0, const HdrImage& r1) {
    if (!a0.valid() || !a1.valid() || !r0.valid() || !r1.valid() || a0.rgb.size() != r0.rgb.size() ||
        a1.rgb.size() != r1.rgb.size() || a0.rgb.size() != a1.rgb.size())
        return -1.0;
    const size_t pixels = static_cast<size_t>(a0.width) * a0.height;
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        const double da = toneMap(luminance(&a1.rgb[i * 3])) - toneMap(luminance(&a0.rgb[i * 3]));
        const double dr = toneMap(luminance(&r1.rgb[i * 3])) - toneMap(luminance(&r0.rgb[i * 3]));
        sum += std::abs(da - dr);
    }
    return sum / static_cast<double>(pixels) * 255.0;
}

double meanAbsoluteChange(const HdrImage& a, const HdrImage& b) {
    if (!a.valid() || !b.valid() || a.rgb.size() != b.rgb.size()) return -1.0;
    const size_t pixels = static_cast<size_t>(a.width) * a.height;
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i)
        sum += std::abs(toneMap(luminance(&a.rgb[i * 3])) - toneMap(luminance(&b.rgb[i * 3])));
    return sum / static_cast<double>(pixels) * 255.0;
}

// PFM:"PF\n<w> <h>\n-1.0\n" then little-endian float RGB rows, bottom row first.
bool writePfm(const std::filesystem::path& path, const HdrImage& image) {
    if (!image.valid()) return false;
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    const std::string header = "PF\n" + std::to_string(image.width) + " " + std::to_string(image.height) + "\n-1.0\n";
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    const size_t row = static_cast<size_t>(image.width) * 3;
    for (uint32_t y = image.height; y-- > 0;)
        out.write(reinterpret_cast<const char*>(&image.rgb[y * row]), static_cast<std::streamsize>(row * sizeof(float)));
    return static_cast<bool>(out);
}

bool readPfm(const std::filesystem::path& path, HdrImage& image) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::string magic;
    float scale = 0.0f;
    in >> magic >> image.width >> image.height >> scale;
    in.get();
    if (magic != "PF" || image.width == 0 || image.height == 0 || scale >= 0.0f) return false;
    const size_t row = static_cast<size_t>(image.width) * 3;
    image.rgb.resize(row * image.height);
    for (uint32_t y = image.height; y-- > 0;)
        in.read(reinterpret_cast<char*>(&image.rgb[y * row]), static_cast<std::streamsize>(row * sizeof(float)));
    return static_cast<bool>(in);
}

bool compareImages(const HdrImage& image, const HdrImage& reference, ImageMetrics& metrics) {
    if (!image.valid() || !reference.valid() || image.width != reference.width || image.height != reference.height)
        return false;
    const size_t pixels = static_cast<size_t>(image.width) * image.height;
    double relMse = 0.0, mse = 0.0, sumL = 0.0, sumRefL = 0.0;
    std::vector<double> a(pixels), b(pixels); // tone-mapped luminance for SSIM
    for (size_t i = 0; i < pixels; ++i) {
        const float* x = &image.rgb[i * 3];
        const float* r = &reference.rgb[i * 3];
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(x[c]) - r[c];
            relMse += d * d / (static_cast<double>(r[c]) * r[c] + 0.01);
            const double t = (toneMap(x[c]) - toneMap(r[c])) * 255.0;
            mse += t * t;
        }
        sumL += luminance(x);
        sumRefL += luminance(r);
        a[i] = toneMap(luminance(x));
        b[i] = toneMap(luminance(r));
    }
    metrics.relMse = relMse / (pixels * 3.0);
    mse /= pixels * 3.0;
    metrics.rmse8 = std::sqrt(mse);
    metrics.psnr = mse > 0.0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 99.0;
    metrics.meanRatio = sumRefL > 0.0 ? sumL / sumRefL : 0.0;

    // SSIM over 8x8 windows with a stride of 4 (constants for a dynamic range of 1).
    constexpr double c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
    double ssim = 0.0;
    uint64_t windows = 0;
    for (uint32_t y = 0; y + 8 <= image.height; y += 4)
        for (uint32_t x = 0; x + 8 <= image.width; x += 4) {
            double ma = 0, mb = 0, va = 0, vb = 0, cov = 0;
            for (uint32_t j = 0; j < 8; ++j)
                for (uint32_t i = 0; i < 8; ++i) {
                    const size_t p = static_cast<size_t>(y + j) * image.width + x + i;
                    ma += a[p];
                    mb += b[p];
                }
            ma /= 64.0;
            mb /= 64.0;
            for (uint32_t j = 0; j < 8; ++j)
                for (uint32_t i = 0; i < 8; ++i) {
                    const size_t p = static_cast<size_t>(y + j) * image.width + x + i;
                    va += (a[p] - ma) * (a[p] - ma);
                    vb += (b[p] - mb) * (b[p] - mb);
                    cov += (a[p] - ma) * (b[p] - mb);
                }
            va /= 63.0;
            vb /= 63.0;
            cov /= 63.0;
            ssim += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            ++windows;
        }
    metrics.ssim = windows ? ssim / static_cast<double>(windows) : 0.0;
    return true;
}

double meanLuminance(const HdrImage& image) {
    if (!image.valid()) return 0.0;
    const size_t pixels = static_cast<size_t>(image.width) * image.height;
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i) sum += luminance(&image.rgb[i * 3]);
    return sum / static_cast<double>(pixels);
}

double temporalChange(const HdrImage& a, const HdrImage& b) {
    if (!a.valid() || !b.valid() || a.width != b.width || a.height != b.height) return -1.0;
    const size_t pixels = static_cast<size_t>(a.width) * a.height;
    double sum = 0.0;
    for (size_t i = 0; i < pixels; ++i) {
        const double la = toneMap(luminance(&a.rgb[i * 3]));
        const double lb = toneMap(luminance(&b.rgb[i * 3]));
        sum += std::abs(la - lb) / (lb + 0.01);
    }
    return sum / static_cast<double>(pixels);
}

} // namespace dbg
