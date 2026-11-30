// Quantitative image comparison for automated tests: HDR images (linear RGB float) read back
// from the renderer's HDR target, saved as PFM, and compared against a reference.
//
//   relMSE        mean over pixels and channels of (x - r)^2 / (r^2 + 0.01): the standard
//                 path tracing error metric, insensitive to absolute brightness
//   RMSE / PSNR   of the tone-mapped images (x / (1 + x), then gamma 2.2) in 8-bit units: what a
//                 viewer sees, dominated by visible noise and blur in mid tones
//   SSIM          structural similarity of the tone-mapped luminance (8x8 windows, stride 4)
//   meanRatio     mean luminance of the image / mean luminance of the reference (bias check)
#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace dbg {

struct HdrImage {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<float> rgb; // width * height * 3, row 0 = top
    bool valid() const { return width > 0 && height > 0 && rgb.size() == static_cast<size_t>(width) * height * 3; }
};

struct ImageMetrics {
    double relMse = 0.0;
    double rmse8 = 0.0;   // tone-mapped, 0..255 units
    double psnr = 0.0;    // dB, tone-mapped
    double ssim = 0.0;
    double meanRatio = 0.0;
};

bool writePfm(const std::filesystem::path& path, const HdrImage& image);
bool readPfm(const std::filesystem::path& path, HdrImage& image);

// Images must have the same size (returns false otherwise).
bool compareImages(const HdrImage& image, const HdrImage& reference, ImageMetrics& metrics);

// Mean relative frame-to-frame luminance change |L_a - L_b| / (L_b + 0.01) over tone-mapped
// luminance: a temporal stability measure for a sequence rendered from a still camera.
double temporalChange(const HdrImage& a, const HdrImage& b);

// Mean luminance over all pixels (linear).
double meanLuminance(const HdrImage& image);

// Multiplies every value (exposure: compare what is displayed).
void scaleImage(HdrImage& image, float scale);

// Mean magnitude of the tone-mapped luminance gradient (forward differences, 0..255 units):
// detail plus noise. The ratio image / reference tells blur (< 1) from residual noise (> 1).
double gradientEnergy(const HdrImage& image);

// Detail preservation: sum of the image's gradient magnitude over the pixels where the reference
// has a clear edge (gradient above 'threshold', 0..255 tone-mapped units), divided by the
// reference's sum there. 1 = edges as sharp as the reference, < 1 blurred. Restricting it to
// strong reference edges keeps the residual noise of a finite-sample reference out of it.
double edgeDetailRatio(const HdrImage& image, const HdrImage& reference, double threshold = 6.0);

// Temporal error of two consecutive frames against the two references of the same camera poses:
// mean |(T(a1) - T(a0)) - (T(r1) - T(r0))| over pixels, T = tone-mapped luminance in 0..255
// units. Flicker, lag and ghosting all show up as frame-to-frame change the reference does not have.
double temporalError(const HdrImage& a0, const HdrImage& a1, const HdrImage& r0, const HdrImage& r1);

// Mean |T(a) - T(b)| (0..255 units): frame-to-frame change of a still camera (flicker).
double meanAbsoluteChange(const HdrImage& a, const HdrImage& b);

} // namespace dbg
