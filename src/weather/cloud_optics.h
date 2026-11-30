// Radiative transfer formulas shared by the CPU weather model, the shaders (clouds.glsl,
// cloud_layer.comp mirror them) and weather_preview.
//
// Three kinds of light transport through a cloud layer:
//   direct beam      Beer-Lambert inside a cloud, T = exp(-integral sigma_t ds); through a
//                    broken field the beam passes where the clouds leave gaps, which a
//                    binary Markov mixture describes (below)
//   diffuse          sunlight scattered many times on its way down: a conservatively scattering
//                    layer of optical depth tau transmits 1 / (1 + 3/4 (1 - g) tau) of the
//                    incident flux (two-stream / diffusion approximation; ~15 % under a tau 50
//                    nimbostratus deck, ~4 % under a tau 200 cumulonimbus)
//   statistical      paths beyond what is ray marched (tens to hundreds of kilometres at a low
//                    sun) use the measured statistics of the cloud field at each altitude:
//                    cloud fraction c, mean cloud chord lambda_c and mean in-cloud extinction
//
// Binary Markov mixture (Levermore, Pomraning et al. 1986): along a line the medium alternates
// between clear air (mean chord lambda_0) and cloud (mean chord lambda_1, extinction sigma_1)
// with exponentially distributed chord lengths, c = lambda_1 / (lambda_0 + lambda_1). The
// probability-weighted intensities psi_0 / psi_1 in each material obey
//   d psi_0 / ds = -psi_0 / lambda_0 + psi_1 / lambda_1
//   d psi_1 / ds = -(sigma_1 + 1 / lambda_1) psi_1 + psi_0 / lambda_0
// with psi(0) = (1 - c, c); the transmittance is psi_0 + psi_1. It tends to exp(-sigma_1 s) as
// c -> 1 (a deck) and to the gap probability (1 - c) exp(-s / lambda_0) for opaque clouds.
#pragma once

#include "weather/weather_params.h"

#include <glm/glm.hpp>

namespace weather {

constexpr float kCloudAsymmetry = 0.85f;      // mean cosine of the cloud droplet phase function (visible)
constexpr float kCloudExtinctionPerDensity = 0.06f; // 1/m at density 1 (WeatherRenderer kCloudExtinction)

// Total (direct + diffuse) transmittance of a conservatively scattering layer.
inline float twoStreamTransmittance(float tau, float g = kCloudAsymmetry) {
    return 1.0f / (1.0f + 0.75f * (1.0f - g) * glm::max(tau, 0.0f));
}
// The diffusely transmitted share of a beam entering at zenith cosine mu0: the Eddington total
// (1/2 + 3/4 mu0) / (1 + 3/4 (1 - g) tau), at least the direct beam, minus the direct beam
// (zero at the top of the layer, the diffusion value deep inside).
float diffuseTransmittance(float tau, float mu0, float g = kCloudAsymmetry);

// 2-vector (psi_0 clear, psi_1 cloud) of the Markov mixture after a path of length s through a
// homogeneous stretch (cover c, cloud chord lambda1 metres, in-cloud extinction sigma1 1/m).
glm::vec2 markovPropagate(glm::vec2 psi, float cover, float chord, float sigma, float s);
// Transmittance of a path of length s starting in equilibrium (psi = (1 - c, c)).
float markovTransmittance(float cover, float chord, float sigma, float s);

// Statistics of the cloud layer from the weather parameters alone: the CPU prior used before the
// GPU has measured the real density field (cloud_layer.comp), and by CPU-only tools.
struct CloudLayerEstimate {
    float base = 0.0f, top = 0.0f; // m
    float cover = 0.0f;            // area share covered by cloud (vertical projection)
    float chord = 1500.0f;         // mean horizontal cloud chord (m)
    float sigmaCloud = 0.0f;       // mean extinction inside cloud (1/m)
    float cloudThickness = 0.0f;   // mean vertical extent of the cloud bodies (m)
    float tauCloud = 0.0f;         // vertical optical depth of a cloud column
    float tauMean = 0.0f;          // area-mean vertical optical depth (cover x tauCloud)
};
CloudLayerEstimate estimateCloudLayer(const WeatherParams& p);

// Direct sunlight transmittance through the layer for a sun at zenith cosine mu (statistical:
// the beam's path through the layer is treated as a Markov mixture at the layer's mean cover).
float estimateDirectTransmittance(const CloudLayerEstimate& layer, float mu);
// Diffuse (multiply scattered) share of the sunlight reaching the ground below the layer:
// cover x diffuse transmittance of a cloud column + the light the clear gaps let through after
// scattering by neighbouring clouds is ignored (it is small and goes both ways).
float estimateDiffuseTransmittance(const CloudLayerEstimate& layer, float mu);

} // namespace weather
