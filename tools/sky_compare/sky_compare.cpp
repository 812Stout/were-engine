// sky_compare: measurable comparison of rendered skies against reference photographs (2026-12-02,
// ATMOSPHERE_OVERHAUL_REPORT.md sec. 7).
//
// The renders cannot match the photographs pixel for pixel (different clouds, different moment), so the
// comparison is statistical, over the sky region of each image:
//   colour distribution  sliced Wasserstein distance in CIELAB (64 random directions, 256 quantiles),
//                        means / standard deviations of L*, a*, b*, mean chroma
//   palette shares       salmon / red illuminated cloud (hue 0-65 deg, C* > 14, L* > 22), blue-grey
//                        (hue 190-290 deg, 2 < C* < 22), dark grey (L* < 30, C* < 14), warm horizon glow
//                        (hue 40-95 deg, L* > 55)
//   structure            band anisotropy = mean |dL*/dy| / mean |dL*/dx| on a 160 px wide copy (> 1: horizontal
//                        bands), RMS contrast of L*, the vertical L* profile (10 bands, top to bottom) and its
//                        correlation with the reference profile
// Exposure: the photographs are auto-exposed and tone-mapped by the phone. With --match-exposure each render
// is scaled in linear light so that its median luminance equals the reference's before the colour metrics
// (the structure metrics do not depend on it); both the raw and the matched values are reported.
//
// Usage:
//   sky_compare [--match-exposure] [--csv out.csv] [--label name]
//               --ref <image> [rotate=0|90|180|270] [top=<0..1>] ...  --render <image> [top=<0..1>] ...
// 'top' keeps the upper fraction of the (rotated) image: the photographs' trees and roofs, the renders'
// ground below the horizon are excluded. Exit 0; prints one block per render and a summary line.

#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Image {
    int w = 0, h = 0;
    std::vector<float> rgb; // linear sRGB
    std::string name;
};

float srgbToLinear(float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); }

bool load(const std::string& path, int rotate, float top, Image& out) {
    int w, h, n;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &n, 3);
    if (!data) {
        std::fprintf(stderr, "cannot load %s\n", path.c_str());
        return false;
    }
    // Rotate (counter-clockwise, degrees) into a temporary.
    int rw = (rotate == 90 || rotate == 270) ? h : w, rh = (rotate == 90 || rotate == 270) ? w : h;
    std::vector<float> rot(static_cast<size_t>(rw) * rh * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int nx = x, ny = y;
            if (rotate == 90) { nx = y; ny = w - 1 - x; }
            else if (rotate == 180) { nx = w - 1 - x; ny = h - 1 - y; }
            else if (rotate == 270) { nx = h - 1 - y; ny = x; }
            for (int c = 0; c < 3; ++c) rot[(static_cast<size_t>(ny) * rw + nx) * 3 + c] = srgbToLinear(data[(static_cast<size_t>(y) * w + x) * 3 + c] / 255.0f);
        }
    stbi_image_free(data);
    const int keep = std::max(1, static_cast<int>(rh * std::clamp(top, 0.05f, 1.0f)));
    out.w = rw;
    out.h = keep;
    out.rgb.assign(rot.begin(), rot.begin() + static_cast<size_t>(rw) * keep * 3);
    out.name = path.substr(path.find_last_of("/\\") + 1);
    return true;
}

float luminance(const float* c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

std::array<float, 3> toLab(const float* c, float scale) {
    const float r = c[0] * scale, g = c[1] * scale, b = c[2] * scale;
    float X = 0.4124f * r + 0.3576f * g + 0.1805f * b, Y = 0.2126f * r + 0.7152f * g + 0.0722f * b, Z = 0.0193f * r + 0.1192f * g + 0.9505f * b;
    X /= 0.95047f;
    Z /= 1.08883f;
    const auto f = [](float t) { return t > 0.008856f ? std::cbrt(t) : 7.787f * t + 16.0f / 116.0f; };
    const float fx = f(std::min(X, 1.0f)), fy = f(std::min(Y, 1.0f)), fz = f(std::min(Z, 1.0f));
    return {116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz)};
}

struct Stats {
    std::vector<std::array<float, 3>> lab; // subsampled
    float meanL = 0, meanA = 0, meanB = 0, sdL = 0, sdA = 0, sdB = 0, chroma = 0;
    float salmon = 0, blueGrey = 0, darkGrey = 0, glow = 0;
    float anisotropy = 0, contrast = 0;
    std::array<float, 10> profile{};
    float medianLuminance = 0;
};

float medianLum(const Image& im) {
    std::vector<float> l;
    l.reserve(im.rgb.size() / 3);
    for (size_t i = 0; i < im.rgb.size(); i += 3) l.push_back(luminance(&im.rgb[i]));
    std::nth_element(l.begin(), l.begin() + l.size() / 2, l.end());
    return l[l.size() / 2];
}

Stats analyse(const Image& im, float scale) {
    Stats s;
    s.medianLuminance = medianLum(im) * scale;
    const int step = std::max(1, im.w / 240);
    double sL = 0, sA = 0, sB = 0, sL2 = 0, sA2 = 0, sB2 = 0, sC = 0;
    double nSalmon = 0, nBlue = 0, nDark = 0, nGlow = 0, n = 0;
    std::array<double, 10> prof{};
    std::array<double, 10> profN{};
    for (int y = 0; y < im.h; y += step)
        for (int x = 0; x < im.w; x += step) {
            const auto lab = toLab(&im.rgb[(static_cast<size_t>(y) * im.w + x) * 3], scale);
            s.lab.push_back(lab);
            const float C = std::sqrt(lab[1] * lab[1] + lab[2] * lab[2]);
            float hue = std::atan2(lab[2], lab[1]) * 57.29578f;
            if (hue < 0) hue += 360.0f;
            sL += lab[0]; sA += lab[1]; sB += lab[2];
            sL2 += lab[0] * lab[0]; sA2 += lab[1] * lab[1]; sB2 += lab[2] * lab[2];
            sC += C;
            if (hue <= 65.0f && C > 14.0f && lab[0] > 22.0f) nSalmon += 1;
            if (hue >= 190.0f && hue <= 290.0f && C > 2.0f && C < 22.0f) nBlue += 1;
            if (lab[0] < 30.0f && C < 14.0f) nDark += 1;
            if (hue >= 40.0f && hue <= 95.0f && lab[0] > 55.0f) nGlow += 1;
            const int band = std::min(9, y * 10 / im.h);
            prof[band] += lab[0];
            profN[band] += 1;
            n += 1;
        }
    s.meanL = static_cast<float>(sL / n); s.meanA = static_cast<float>(sA / n); s.meanB = static_cast<float>(sB / n);
    s.sdL = static_cast<float>(std::sqrt(std::max(sL2 / n - s.meanL * s.meanL, 0.0)));
    s.sdA = static_cast<float>(std::sqrt(std::max(sA2 / n - s.meanA * s.meanA, 0.0)));
    s.sdB = static_cast<float>(std::sqrt(std::max(sB2 / n - s.meanB * s.meanB, 0.0)));
    s.chroma = static_cast<float>(sC / n);
    s.salmon = static_cast<float>(nSalmon / n); s.blueGrey = static_cast<float>(nBlue / n);
    s.darkGrey = static_cast<float>(nDark / n); s.glow = static_cast<float>(nGlow / n);
    s.contrast = s.sdL;
    for (int i = 0; i < 10; ++i) s.profile[i] = profN[i] > 0 ? static_cast<float>(prof[i] / profN[i]) : 0.0f;
    // Anisotropy on a 160 px wide box-filtered L* copy (structures, not noise or branches).
    const int W = 160, H = std::max(8, im.h * W / im.w);
    std::vector<float> L(static_cast<size_t>(W) * H, 0.0f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const int x0 = x * im.w / W, x1 = std::max(x0 + 1, (x + 1) * im.w / W), y0 = y * im.h / H, y1 = std::max(y0 + 1, (y + 1) * im.h / H);
            double acc = 0;
            int cnt = 0;
            for (int yy = y0; yy < y1; yy += 2)
                for (int xx = x0; xx < x1; xx += 2) {
                    acc += toLab(&im.rgb[(static_cast<size_t>(yy) * im.w + xx) * 3], scale)[0];
                    ++cnt;
                }
            L[static_cast<size_t>(y) * W + x] = static_cast<float>(acc / std::max(cnt, 1));
        }
    double gx = 0, gy = 0;
    for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
            gx += std::abs(L[y * W + x + 1] - L[y * W + x - 1]);
            gy += std::abs(L[(y + 1) * W + x] - L[(y - 1) * W + x]);
        }
    s.anisotropy = static_cast<float>(gy / std::max(gx, 1e-6));
    return s;
}

// Sliced Wasserstein-1 distance between two Lab point sets.
float slicedWasserstein(const std::vector<std::array<float, 3>>& a, const std::vector<std::array<float, 3>>& b) {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd;
    const int kDirs = 64, kQ = 256;
    double total = 0;
    std::vector<float> pa(a.size()), pb(b.size());
    for (int d = 0; d < kDirs; ++d) {
        float v[3] = {nd(rng), nd(rng), nd(rng)};
        const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for (float& c : v) c /= len;
        for (size_t i = 0; i < a.size(); ++i) pa[i] = a[i][0] * v[0] + a[i][1] * v[1] + a[i][2] * v[2];
        for (size_t i = 0; i < b.size(); ++i) pb[i] = b[i][0] * v[0] + b[i][1] * v[1] + b[i][2] * v[2];
        std::sort(pa.begin(), pa.end());
        std::sort(pb.begin(), pb.end());
        double acc = 0;
        for (int q = 0; q < kQ; ++q) {
            const float t = (q + 0.5f) / kQ;
            acc += std::abs(pa[static_cast<size_t>(t * (pa.size() - 1))] - pb[static_cast<size_t>(t * (pb.size() - 1))]);
        }
        total += acc / kQ;
    }
    return static_cast<float>(total / kDirs);
}

float correlation(const std::array<float, 10>& a, const std::array<float, 10>& b) {
    float ma = 0, mb = 0;
    for (int i = 0; i < 10; ++i) { ma += a[i]; mb += b[i]; }
    ma /= 10; mb /= 10;
    float num = 0, da = 0, db = 0;
    for (int i = 0; i < 10; ++i) {
        num += (a[i] - ma) * (b[i] - mb);
        da += (a[i] - ma) * (a[i] - ma);
        db += (b[i] - mb) * (b[i] - mb);
    }
    return num / std::sqrt(std::max(da * db, 1e-9f));
}

void print(const char* tag, const Stats& s) {
    std::printf("  %-10s L* %5.1f+-%4.1f  a* %5.1f+-%4.1f  b* %5.1f+-%4.1f  C* %4.1f | salmon %4.1f%%  blue-grey %4.1f%%  dark %4.1f%%  glow %4.1f%% | "
                "anisotropy %4.2f\n",
                tag, s.meanL, s.sdL, s.meanA, s.sdA, s.meanB, s.sdB, s.chroma, 100 * s.salmon, 100 * s.blueGrey, 100 * s.darkGrey, 100 * s.glow,
                s.anisotropy);
}

} // namespace

// --sheet out.png cols cellWidth img...: contact sheet (box-filtered thumbnails, labelled by order).
int contactSheet(int argc, char** argv) {
    const std::string out = argv[2];
    const int cols = std::max(1, std::atoi(argv[3])), cellW = std::max(16, std::atoi(argv[4]));
    std::vector<std::vector<unsigned char>> thumbs;
    std::vector<int> heights;
    int cellH = 0;
    for (int i = 5; i < argc; ++i) {
        int w, h, n;
        unsigned char* d = stbi_load(argv[i], &w, &h, &n, 3);
        if (!d) { std::fprintf(stderr, "cannot load %s\n", argv[i]); return 1; }
        const int th = h * cellW / w;
        std::vector<unsigned char> t(static_cast<size_t>(cellW) * th * 3);
        for (int y = 0; y < th; ++y)
            for (int x = 0; x < cellW; ++x) {
                const int x0 = x * w / cellW, x1 = std::max(x0 + 1, (x + 1) * w / cellW), y0 = y * h / th, y1 = std::max(y0 + 1, (y + 1) * h / th);
                for (int c = 0; c < 3; ++c) {
                    unsigned acc = 0, cnt = 0;
                    for (int yy = y0; yy < y1; ++yy)
                        for (int xx = x0; xx < x1; ++xx) { acc += d[(static_cast<size_t>(yy) * w + xx) * 3 + c]; ++cnt; }
                    t[(static_cast<size_t>(y) * cellW + x) * 3 + c] = static_cast<unsigned char>(acc / std::max(cnt, 1u));
                }
            }
        stbi_image_free(d);
        thumbs.push_back(std::move(t));
        heights.push_back(th);
        cellH = std::max(cellH, th);
    }
    const int rows = (static_cast<int>(thumbs.size()) + cols - 1) / cols, gap = 4;
    const int W = cols * cellW + (cols + 1) * gap, H = rows * cellH + (rows + 1) * gap;
    std::vector<unsigned char> sheet(static_cast<size_t>(W) * H * 3, 255);
    for (size_t k = 0; k < thumbs.size(); ++k) {
        const int ox = gap + static_cast<int>(k % cols) * (cellW + gap), oy = gap + static_cast<int>(k / cols) * (cellH + gap);
        for (int y = 0; y < heights[k]; ++y)
            std::memcpy(&sheet[(static_cast<size_t>(oy + y) * W + ox) * 3], &thumbs[k][static_cast<size_t>(y) * cellW * 3], static_cast<size_t>(cellW) * 3);
    }
    return stbi_write_png(out.c_str(), W, H, 3, sheet.data(), W * 3) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc > 5 && std::string(argv[1]) == "--sheet") return contactSheet(argc, argv);
    std::vector<Image> refs, renders;
    bool matchExposure = false;
    std::string csv, label = "render";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--match-exposure") { matchExposure = true; continue; }
        if (a == "--csv" && i + 1 < argc) { csv = argv[++i]; continue; }
        if (a == "--label" && i + 1 < argc) { label = argv[++i]; continue; }
        if ((a == "--ref" || a == "--render") && i + 1 < argc) {
            const std::string path = argv[++i];
            int rotate = 0;
            float top = 1.0f;
            while (i + 1 < argc && std::strchr(argv[i + 1], '=') && argv[i + 1][0] != '-') {
                std::string kv = argv[++i];
                const std::string k = kv.substr(0, kv.find('=')), v = kv.substr(kv.find('=') + 1);
                if (k == "rotate") rotate = std::atoi(v.c_str());
                else if (k == "top") top = static_cast<float>(std::atof(v.c_str()));
            }
            Image im;
            if (!load(path, rotate, top, im)) return 1;
            (a == "--ref" ? refs : renders).push_back(std::move(im));
            continue;
        }
        std::fprintf(stderr, "unknown argument %s\n", a.c_str());
        return 1;
    }
    if (refs.empty() || renders.empty()) {
        std::fprintf(stderr, "need at least one --ref and one --render\n");
        return 1;
    }
    // Pooled reference statistics.
    std::vector<Stats> refStats;
    std::vector<std::array<float, 3>> pooled;
    float refMedian = 0;
    std::array<float, 10> refProfile{};
    Stats meanRef;
    for (const Image& r : refs) {
        refStats.push_back(analyse(r, 1.0f));
        const Stats& s = refStats.back();
        pooled.insert(pooled.end(), s.lab.begin(), s.lab.end());
        refMedian += s.medianLuminance / refs.size();
        for (int k = 0; k < 10; ++k) refProfile[k] += s.profile[k] / refs.size();
        meanRef.meanL += s.meanL / refs.size(); meanRef.meanA += s.meanA / refs.size(); meanRef.meanB += s.meanB / refs.size();
        meanRef.sdL += s.sdL / refs.size(); meanRef.sdA += s.sdA / refs.size(); meanRef.sdB += s.sdB / refs.size();
        meanRef.chroma += s.chroma / refs.size(); meanRef.salmon += s.salmon / refs.size(); meanRef.blueGrey += s.blueGrey / refs.size();
        meanRef.darkGrey += s.darkGrey / refs.size(); meanRef.glow += s.glow / refs.size(); meanRef.anisotropy += s.anisotropy / refs.size();
    }
    std::printf("References (%zu), sky region:\n", refs.size());
    for (size_t i = 0; i < refs.size(); ++i) print(refs[i].name.substr(0, 10).c_str(), refStats[i]);
    print("MEAN", meanRef);
    std::printf("  reference L* profile (top..bottom):");
    for (float v : refProfile) std::printf(" %4.1f", v);
    std::printf("\n");
    // Reference-to-reference spread of the distance (what "as close as two photos of this sky" means).
    float refSpread = 0;
    int pairs = 0;
    for (size_t i = 0; i < refs.size(); ++i)
        for (size_t j = i + 1; j < refs.size(); ++j) {
            refSpread += slicedWasserstein(refStats[i].lab, refStats[j].lab);
            ++pairs;
        }
    if (pairs) std::printf("  reference-to-reference colour distance (mean of pairs): %.2f\n", refSpread / pairs);

    std::ofstream out;
    if (!csv.empty()) {
        const bool exists = std::ifstream(csv).good();
        out.open(csv, std::ios::app);
        if (!exists) out << "label,render,matched,swd_pooled,swd_mean_per_ref,meanL,meanA,meanB,sdL,chroma,salmon,blue_grey,dark,glow,anisotropy,profile_corr,exposure_scale\n";
    }
    for (const Image& r : renders) {
        for (int pass = 0; pass < (matchExposure ? 2 : 1); ++pass) {
            const float scale = pass == 1 ? refMedian / std::max(medianLum(r), 1e-6f) : 1.0f;
            const Stats s = analyse(r, scale);
            float perRef = 0;
            for (const Stats& rs : refStats) perRef += slicedWasserstein(s.lab, rs.lab) / refStats.size();
            const float swd = slicedWasserstein(s.lab, pooled);
            const float corr = correlation(s.profile, refProfile);
            std::printf("%s %s:\n", r.name.c_str(), pass == 1 ? "(exposure matched)" : "(as rendered)");
            print("render", s);
            std::printf("  colour distance: %.2f to the pooled references, %.2f mean per reference | L* profile:", swd, perRef);
            for (float v : s.profile) std::printf(" %4.1f", v);
            std::printf("  (corr %.2f) | exposure scale %.2f\n", corr, scale);
            if (out)
                out << label << "," << r.name << "," << pass << "," << swd << "," << perRef << "," << s.meanL << "," << s.meanA << "," << s.meanB << ","
                    << s.sdL << "," << s.chroma << "," << s.salmon << "," << s.blueGrey << "," << s.darkGrey << "," << s.glow << "," << s.anisotropy << ","
                    << corr << "," << scale << "\n";
        }
    }
    return 0;
}
