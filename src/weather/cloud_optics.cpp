#include "weather/cloud_optics.h"

#include "weather/weather_system.h"

#include <algorithm>
#include <cmath>

namespace weather {

float diffuseTransmittance(float tau, float mu0, float g) {
    tau = std::max(tau, 0.0f);
    mu0 = std::clamp(mu0, 0.02f, 1.0f);
    const float direct = std::exp(-std::min(tau / mu0, 80.0f));
    // Eddington asymptote for a beam: the escape function K(mu0) = 1/2 + 3/4 mu0 (its cosine-weighted
    // mean over the hemisphere is 1, which gives twoStreamTransmittance for diffuse incidence).
    const float total = std::max(direct, std::min(1.0f, (0.5f + 0.75f * mu0) * twoStreamTransmittance(tau, g)));
    return total - direct;
}

glm::vec2 markovPropagate(glm::vec2 psi, float cover, float chord, float sigma, float s) {
    if (s <= 0.0f) return psi;
    cover = std::clamp(cover, 0.0f, 0.9999f);
    if (cover < 1e-4f || sigma <= 0.0f) {
        // No cloud (or transparent cloud): nothing is removed, the state relaxes to equilibrium.
        return psi;
    }
    chord = std::max(chord, 1.0f);
    const float inv1 = 1.0f / chord;                         // 1 / lambda_1
    const float inv0 = cover / (chord * (1.0f - cover));     // 1 / lambda_0
    // A = [[a, b], [c, d]]
    const float a = -inv0, b = inv1, c = inv0, d = -(sigma + inv1);
    const float halfTrace = 0.5f * (a + d);
    const float disc = 0.25f * (a - d) * (a - d) + b * c;
    const float root = std::sqrt(std::max(disc, 0.0f));
    const float rMinus = halfTrace - root;                   // most negative eigenvalue
    const float det = a * d - b * c;                         // = sigma / lambda_0 >= 0
    const float rPlus = rMinus != 0.0f ? det / rMinus : 0.0f; // stable form of halfTrace + root
    const float gap = rPlus - rMinus;
    const glm::vec2 Apsi(a * psi.x + b * psi.y, c * psi.x + d * psi.y);
    if (gap < 1e-9f) {
        const float e = std::exp(rMinus * s);
        return e * (psi + (Apsi - rMinus * psi) * s);
    }
    const float ePlus = std::exp(rPlus * s), eMinus = std::exp(rMinus * s);
    // exp(A s) = (e+ (A - r- I) - e- (A - r+ I)) / (r+ - r-)
    return (ePlus * (Apsi - rMinus * psi) - eMinus * (Apsi - rPlus * psi)) / gap;
}

float markovTransmittance(float cover, float chord, float sigma, float s) {
    cover = std::clamp(cover, 0.0f, 0.9999f);
    const glm::vec2 psi = markovPropagate(glm::vec2(1.0f - cover, cover), cover, chord, sigma, s);
    return std::clamp(psi.x + psi.y, 0.0f, 1.0f);
}

CloudLayerEstimate estimateCloudLayer(const WeatherParams& p) {
    CloudLayerEstimate e;
    const glm::vec2 layer = cloudLayer(p);
    e.base = layer.x;
    e.top = layer.y;
    e.cover = std::clamp(p.cloudCoverage, 0.0f, 1.0f);
    // Stratiform clouds fill ~30 % of the layer depth, convective towers most of it.
    const float cumulus = std::clamp((p.cloudType - 0.12f) / 0.33f, 0.0f, 1.0f);
    const float filled = 0.3f + 0.35f * cumulus * std::clamp(p.convection, 0.0f, 1.0f);
    e.cloudThickness = (e.top - e.base) * filled;
    // Mean density inside cloud bodies ~0.6 of the core value (measured with weather_preview).
    e.sigmaCloud = kCloudExtinctionPerDensity * 0.6f * std::max(p.cloudDensity, 0.0f);
    e.tauCloud = e.sigmaCloud * e.cloudThickness;
    e.tauMean = e.cover * e.tauCloud;
    // Cumulus cells ~1.5 km across (x cloud scale); stratiform sheets are much longer.
    e.chord = 1500.0f * std::max(p.cloudScale, 0.2f) * (1.0f + 3.0f * (1.0f - cumulus));
    return e;
}

float estimateDirectTransmittance(const CloudLayerEstimate& layer, float mu) {
    if (layer.cover <= 1e-4f) return 1.0f;
    mu = std::clamp(mu, 0.02f, 1.0f);
    // The beam either enters through a gap and stays in gaps over its horizontal run through the
    // layer (Markov gap probability), or meets a cloud and is attenuated through it.
    const float c = std::min(layer.cover, 0.9999f);
    const float horizontalRun = layer.cloudThickness * std::sqrt(1.0f - mu * mu) / mu;
    const float gapChord = layer.chord * (1.0f - c) / c;
    const float throughGaps = (1.0f - c) * std::exp(-horizontalRun / std::max(gapChord, 1.0f));
    const float throughCloud = c * std::exp(-std::min(layer.tauCloud / mu, 80.0f));
    return std::clamp(throughGaps + throughCloud, 0.0f, 1.0f);
}

float estimateDiffuseTransmittance(const CloudLayerEstimate& layer, float mu) {
    return layer.cover * diffuseTransmittance(layer.tauCloud, std::clamp(mu, 0.02f, 1.0f));
}

} // namespace weather
