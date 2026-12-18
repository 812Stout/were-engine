# Atmosphere, sky and cloud overhaul (2026-12-02)

Were Engine's sky, atmosphere and cloud renderer was rebuilt as a physically based system. The look of the
reference photographs (`../references/`) comes out of the light transport. The renderer never uses a colour
constant, gradient, texture or skybox for this.

**Backup.** The tree as it was before this work is at `../sponza_renderer_snapshots/2026-12-02_pre_atmosphere_overhaul/`
(source, shaders, assets and docs, without `build/`, `cache/` or `vcpkg_installed/`). The project has no git history.

**What ran on the GPU.** Everything below was measured with the rasterizer (`--render-mode raster
--no-ray-tracing`), which is allowed without asking. The **path tracer was not run**: its weather shaders
compile (`pathtrace.rgen` / `.rmiss` with the new `sky_common.glsl`), but none of this was looked at in the
path-traced image. The F10 Weather panel's new controls were exercised only by a scripted run with the UI
open (`--ui`), not by hand.

![final vs references](docs/atmosphere_overhaul/final_vs_references.png)

*Left to right: High preset, Reference preset (renders, twilight deck preset, sun 1° below the horizon), then
two of the photographs. All four are tone-mapped, but the renders use the engine's auto exposure and the photos
the phone's. The metrics in section 6 compare the two at matched exposure.*

---

## 1. Audit of the previous system

| Area | What the old code did | Problem |
|---|---|---|
| Higher scattering orders | The 4π average of the camera's rendered sky cube, used as one isotropic source for every altitude, one frame late | No altitude or direction dependence. At twilight the sunlit upper air was lit as dimly as the ground |
| Colour | 3 wavelengths (680/550/440 nm) treated as RGB; grey aerosols | At low sun, green transmission was 40-90 % too low and luminance 1.5-2.6x off (sec. 2): suns and clouds came out too red, not salmon |
| Sky behind clouds | Every pixel marched the whole atmosphere to 100 km | Costly, and noisy where it should be smooth |
| Clouds | One layer. Cirrus was a 2-D texture at 9 km | No independent layers, no inter-layer shadows |
| Cloud shapes | Cumulus-style cells, isotropic noise, flat column bases | "Cotton-ball" clouds. Flat bases receive a grazing twilight sun at ~1° incidence, so undersides never lit (baseline image below) |
| Low sun far field | A horizontally uniform, infinite deck | Light grazing under a deck re-enters cloud altitude 150-300 km towards the sun and was always blocked. Lit undersides were impossible |
| Lighting constants | Dual-lobe HG 0.82/-0.2, powder term, octaves a=0.6 > b=0.4 (not energy conserving) | Hand-tuned, not physically derived |
| Sky light above the clouds | A separate CPU model fed into the shaders | Could drift away from the GPU model |

Baseline at the same moment (sun −2.5°, stratocumulus): `docs/atmosphere_overhaul/before_twilight_engine_2026-11.png`.
It shows lavender sky, cotton-ball clouds, almost uniformly dark bases and a hard red line at the horizon.

## 2. Physically based atmosphere (Hillaire 2020, spectral)

**Medium** (`airAt`, `weather_common.glsl`):
- Molecules: β_R(λ) = 1.24062·10⁻⁶ / λ[µm]⁴ m⁻¹, 8 km scale height.
- Aerosols: turbidity × (3.996 + 0.444)·10⁻⁶ m⁻¹ at 550 nm, Ångström exponent 1.3, 1.2 km scale height.
- Ozone: Chappuis cross-section table × 300 DU in a tent profile, 25 ± 15 km.
- Mist, and rain/snow extinction below the lowest cloud base.

All on a spherical planet (R = 6360 km, top at 6460 km).

**Spectral integration.** 48 wavelengths (360-830 nm) are integrated with the solar spectrum and the CIE 1931
observer (Wyman, Sloan & Shirley 2013 fit) into linear sRGB:

    T_c = Σ E(λ)T(λ)w_c(λ) / Σ E(λ)w_c(λ)                        (transmittanceLut)
    R_c = Σ E(λ)T(λ)β_R(λ)w_c(λ) / Σ E(λ)w_c(λ) / β_R,c          (rayleighLut)

`T_c` is the exact colour of the transmitted sunlight. `R_c` makes Rayleigh single scattering exact per band.
I measured whether this matters (`spectral_check.py`, pure Python, same tables):

| Sun elevation | 3-wavelength (r, g, b) | Spectral (r, g, b) | Luminance spectral / 3-wl |
|---|---|---|---|
| 5° | 1.00, 0.46, 0.12 | 1.00, 0.61, 0.17 | 0.87 |
| 1° | 1.00, 0.17, 0.005 | 1.00, 0.28, 0 | 0.64 |
| Cloud at 3 km, local sun −1° | 1.00, 0.08, 0 | 1.00, 0.14, 0 | 0.48 |

Twilight zenith sky (sun −4°), green/blue: exact spectral 0.542; sunlight-weighted band only 0.510; with the
Rayleigh-weighted LUT 0.542. Hence two transmittance LUTs.

**LUTs** (rebuilt only when the air changes, except the sky-view LUT, which is rebuilt every frame):

| LUT | Size | Content |
|---|---|---|
| `transmittanceLut`, `rayleighLut` | 256×64 RGBA32F | Bruneton parameterisation; FP32 because twilight values reach ~10⁻⁶ |
| `multiScatterLut` | 32×32 | Ψ_ms (Hillaire sec. 5.5). Per (altitude, sun zenith cosine), 64 directions to the top of the atmosphere or the lit ground: L₂ = ⟨σ_s T T_sun P_u⟩, f_ms = ⟨σ_s T⟩, **Ψ_ms = L₂ / (1 − f_ms)**. Every shader adds σ_s(p)·Ψ_ms·E_sun as all orders beyond the first |
| `skyIrradianceLut` | 96×32, 3 sections | Clear-sky light per (altitude, sun cosine): irradiance on an up-facing surface (the ground); π × mean radiance of the upper hemisphere (light on a cloud *volume* from above); π × mean radiance of the lower hemisphere, air only (the sunlit air and the twilight band that light cloud bases) |
| `skyViewLut` | 256×128 | Clear air *behind* the top cloud layer per camera view direction. Square-root mapping around the camera's geometric horizon. Sun and Moon single scattering, Ψ_ms and skyglow; beams dimmed by the cloud layers they cross |

**Planetary shadow.** Every transmittance lookup is multiplied by the visible fraction of the sun's disc above
the limb seen from that point (`planetVisibility`), which gives the Earth's shadow a penumbra. Clouds are lit or
unlit per sample, so after sunset distant clouds towards the sun stay lit while overhead ones go dark.

**Under a deck** the higher orders come from Ψ_ms for the open part of the sky. For the covered part they come
from the deck's diffuse radiance field, so haze under a closed deck is lit by the deck, not the sun:
`σ_s [Ψ_ms E (1−C) + (E_down + E_up)/2π · C]`, with C = combined cover of the layers above.

**Aerial perspective** of geometry stays a per-pixel march (8 samples, roof test per sample) with the new medium
and sources. A froxel volume would smear the indoor/outdoor transitions under Sponza's arcades.

## 3. Volumetric clouds (`clouds.glsl`, `weather_map.comp`)

**Layers.** Up to 4 independent layers, sorted and non-overlapping (`weather::CloudLayerDesc`):
- Primary: stratus, stratocumulus, cumulus or cumulonimbus (`cloud_*` parameters).
- Mid-level: altostratus or altocumulus (`mid_*`).
- Cirrus: a real volumetric ice layer (`cirrus_*`).

Each layer has its own altitude range, coverage, extinction, type, cell scale, band axis and stretch, base
undulation, weather-map slice, wind drift, shear, droplet size (phase function) and detail scale.
Extinction: 0.06 m⁻¹ × density for water clouds (LWC ~0.4 g/m³, r_eff ~10 µm), 0.0012 m⁻¹ for cirrus.

**Wind.** The wind at altitude h blends from the ground wind to the wind aloft at 5 km (`windAtAltitude`) and is
stronger towards the tropopause. Each layer drifts with the wind at its own altitude. The shear across a layer
tilts its columns: about 2 minutes of differential drift, capped at 0.8 m/m.

**Weather maps.** One 1024² RGBA16F slice per layer, 160 km window: presence, column top, column base, local type.
- Stratiform and banded fields: anisotropic fBm in the band frame, elongated along the axis by the stretch and
  domain-warped by a second fBm, so bands bend, merge and break.
- Stratocumulus and altocumulus: add cells stretched along the bands.
- Cumulus and cumulonimbus: the calibrated two-scale convective cells with clusters.
- Cirrus: strongly stretched, strongly warped streaks.
- Regional fields (15-36 km) vary coverage, type and condensation level.
- **Deck edge** (large-scale distribution): water layers can end a given distance towards the sun's azimuth,
  with an irregular edge. This is the trailing edge of a cloud sheet, beyond which the twilight sky stays open.

**Density.**

    presence × profile(family) × fill  →  coverage
    shape = Perlin-Worley(anisotropic, vertically flattened for stratiform, domain-warped by warpNoise)
    cloud = remap(shape, 1 − coverage, 1) × coverage
    eroded by Worley detail noise (wispy low, billowy high)

Column bases and tops **undulate at the scale of the deck's elements** (about 2.2-2.6 km across the bands, up to
the layer's undulation depth). Those rolls are what a grazing sun catches. Noise channels are standardised
(mean 0.5, sd 0.2).

## 4. Cloud lighting

Per sample, for each light (Sun, Moon):

    L_beam = E(p) · T_cone · T_far,own · Π_j T_layer,j · Σ_k a^k p(ν; c^k) e^(−b^k τ_cone)      a = b = c = 1/2, 5 octaves

- `E(p)`: spectral transmittance LUT at the sample's own position. Planet shadow and reddening come from here.
- `T_cone`: explicit cone march (45 m segments, doubling).
- `T_far,own`, `T_layer,j`: **large-scale path transmittance**. The beam's path through each layer reads that
  layer's weather map along the actual path, including the far re-entry of a ray grazing under a deck. Each
  stretch is crossed as a Poisson process of clouds of the measured chord λ and in-cloud extinction σ:
  `T = exp(−∫ c(x)/λ (1 − e^(−σλ)) dx)`. Beyond the map the border value is held, so a deck that continues
  still blocks a low sun.
- `p`: approximate Mie phase function of droplets (Jendersie & d'Eon 2023, HG + Draine fitted to Lorenz-Mie;
  16 µm droplets, 22 µm for cumulus). Ice: HG 0.78 with a weak back lobe.

**Diffuse light (two-stream).**
- From above: the diffuse light falling onto the layer top (clear sky plus light diffused by the layers above),
  transmitted `1/(1 + ¾(1−g)τ_above)`, plus the beam converted to diffuse light inside the layer.
- From below: ground reflection, sunlit air, and the lower layers' tops.
- **Beams entering through the base:** projected onto the rough base, 0.5·sin(slope − elevation), at the
  sample's own column base, and diffused up through τ_below. Without this term grazing light got only a few
  metres in. In reality it diffuses about a transport mean free path (~100 m) into every lit roll.
- Directional weighting: first-order phase expansion, `(0.5 ± 0.375 cos)`.

**Illumination cascade** (`cloud_layer.comp` mode 2). Layers from the top down: incoming diffuse light, the beams
crossing each layer, light under the cloudy part, reflection by the tops. Then back up: ground plus the air
below, transmitted up through the lower layers, plus the reflection of the layer below.

**Cloud shadows** on the scene and in the haze: `cloud_shadow.comp` writes RGBA channels, one per layer and above,
so shafts work between layers. The raster and path-tracer API (`cloudKeyVisibility`) is unchanged.

There are no colour constants anywhere. Removed: the powder term, the dual-lobe HG constants and the
non-conserving octave weights.

## 5. Sampling, temporal reconstruction, optimisation

| Technique | Implementation |
|---|---|
| Adaptive ray marching | Distance-scaled steps, coarse steps through empty space with step-back on contact, shared budget across layers. The light march is shorter for samples seen through less than 30 % transmittance |
| Empty-space skipping | Coarse probes at lod 1, sky-view pixels fully covered by geometry are not marched |
| Blue noise | 64² void-and-cluster mask generated at start-up (`voidAndCluster`, deterministic). R2-sequence offset per frame, golden-ratio value rotation |
| Temporal reprojection | Direction reprojection with YCoCg variance clipping. Quarter-rate marching with stratified jitter. The sky view's history is its own, independent of SVGF and DLSS-RR |
| Depth-aware upsampling | The marched footprint scales with the sky-view resolution (full, half or quarter). Sky radiance is direction-based, so no geometry colour leaks in |
| Slow terms cached | Far field, other layers' shadows and the beam at the column base are evaluated every 4th in-cloud sample |
| Exact transmittance | Only where the Sun or Moon disc can be seen, or stars at night |
| Weather maps | One slice regenerated per frame (each slice keeps its own centre); all slices on any parameter change |
| LUTs | Transmittance, Ψ_ms and sky light only when the air changes; sky-view LUT every frame (~0.1 ms) |

**Quality presets** (`--sky-quality`, F10 Weather > Rendering):

| Preset | Sky-view res | View / light steps | Quarter-rate |
|---|---|---|---|
| low | 1/4 | 40 / 4 | on |
| medium | 1/2 | 56 / 5 | on |
| high (default) | 1/2 | 72 / 6 | on |
| ultra | 1/2 | 128 / 8 | off |
| reference | full | 256 / 8 | off |

Reference also integrates the clear air explicitly instead of using the sky-view LUT. Use it for comparisons
with a static camera only.

## 6. Matching the reference photographs

**Tool.** `build/<cfg>/bin/sky_compare.exe` compares sky regions statistically (the clouds can't match pixel for pixel):
- Sliced Wasserstein distance in CIELAB.
- L\*, a\*, b\* and chroma statistics.
- Palette shares: salmon/red lit cloud, blue-grey, dark grey.
- Band anisotropy, mean |∂L/∂y| / |∂L/∂x|.
- Vertical L\* profile correlation.

The photos' trees and roofs are cropped out; e3322726 is rotated upright. Exposure is matched in linear light,
because the phone auto-exposes. The tool also makes contact sheets (`--sheet`).

The reference photos differ from each other by **3.29** (mean pairwise colour distance). That is the noise floor:
"as close as two photos of the same kind of sky".

Iterations, all exposure-matched. Each iteration's change is the measured cause from the previous step:

| Render | Colour distance | a\* | b\* | Chroma | Salmon | Profile corr. | Change |
|---|---|---|---|---|---|---|---|
| References (mean) | (3.29 spread) | 3.8 | −1.4 | 6.2 | 4.2 % | — | |
| Old engine, sun −2.5° | 8.94 | 13.1 | −4.5 | 15.1 | 7.0 % | −0.44 | baseline |
| New, first build, sun −1° | 6.56 | 2.7 | −14.1 | 14.8 | 0.5 % | −0.74 | structure right, far too blue, unlit bases |
| + 3-section sky light, roll-scale undulation | 5.67 | 2.0 | −12.3 | 12.8 | 0.2 % | −0.60 | light from the air below the deck |
| + beams entering through the base | 4.04 | 0.9 | −8.8 | 9.2 | 0.3 % | −0.64 | |
| + weather-map far field, deck edge | 2.88 | 3.6 | −5.8 | 8.8 | 4.5 % | +0.24 | lit undersides appear |
| **Final, High** | **2.83** | 3.8 | −5.5 | 8.9 | 4.5 % | +0.25 | after the optimisations |
| **Final, Reference** | **2.98** | 5.5 | −4.1 | 10.2 | 11.4 % | +0.37 | |

Band anisotropy is 3.4 for the renders against 1.2-2.5 for the photos: the renders' bands are, if anything,
more strongly horizontal. The raw data is in `docs/atmosphere_overhaul/compare.csv`.

What the numbers and images agree on: broad horizontal bands, dark grey-purple interiors, salmon-pink undersides
lit from below, muted blue-grey gaps, warm golden glow under the deck edge, and perspective compression towards
the horizon. Remaining differences:
- The renders are bluer (b\* −5.5 vs −1.4). The phone's auto white balance isn't modelled (sec. 8).
- They are lighter at the top of the frame than the photos.
- Gaps near the horizon show a pale, bright twilight sky, whiter than in the photos.

Scenario sweep (raster, validation layer on, 0 errors): `docs/atmosphere_overhaul/scenarios_sheet.png`. Clear,
fair-weather cumulus with fibrous cirrus, overcast, thunderstorm, golden hour, sunrise (+3°), twilight (−1°),
civil twilight (−4°: the low deck is in the Earth's shadow, only the higher cloud stays pink), night (skyglow
on cloud bases), and a camera at 3.5 km.

## 7. Performance, stability (RTX 5060 Ti, release, 1920×1061, twilight deck, raster)

Frame times from `--benchmark --sky-quality <q>`:

| Preset | Frame | Sky View | Weather Prepare (all LUTs, maps, profiles, shadow map, cube face, sky light) |
|---|---|---|---|
| low | 7.6 ms (132 fps) | 3.7 ms | 2.4 ms |
| medium | 18.1 ms | 14.0 ms | 2.9 ms |
| high | 20.5 ms | 15.7 ms | 3.4 ms |
| ultra | 34.0 ms | 28.1 ms | 3.8 ms |
| reference | 141 ms | 136 ms | 3.6 ms |

The per-pass zones inside Weather Prepare are attributed to the following barrier, so use the total.

The optimisations in sec. 5 took High from 24.4 ms to 20.5 ms. The camera view is the cost: a twilight deck seen
at grazing angles keeps the march inside thick cloud. **On this GPU at 1080p, Low is the interactive preset**; High
and Ultra suit lower resolutions or captures. A twilight deck is a demanding case. I didn't measure the pre-overhaul
engine on this view, so there's no like-for-like before number.

Memory: 122.5 MiB of static weather images (logged at start-up). That includes the weather maps (32 MiB, 4
slices), the cloud shadow maps (8 MiB), the night-sky maps and the sky cube. The LUTs together are under 1 MiB.

**Temporal stability** (`--stability-frames 60`, frozen weather):

| Case | Mean frame-to-frame luminance change |
|---|---|
| Static camera, low | 0.078 % |
| Static camera, high | 0.061 % |
| Panning 0.004 rad/frame, low | 0.29 % (includes the real content change) |
| Panning 0.004 rad/frame, high | 0.28 % |

**Ghosting.** The final frame after a 120-frame pan, against a static converged frame at the same orientation:

| Preset | PSNR | SSIM |
|---|---|---|
| low | 37.6 dB | 0.990 |
| high | 39.0 dB | 0.991 |

**Tests.**
- `--weather-test`: 87 checks pass, including 10 new ones: spectral white point, band coefficients, ozone band,
  orange low sun, layer sorting and separation, cirrus as ice, wind profile, shear cap, preset keys.
- `--self-test --no-ray-tracing`: exit 0 in dev (validation on) and release.
- Scenario sweep and all comparison renders: 0 validation messages.

## 8. Remaining limitations

1. **Grazing views from inside a layer's altitude range** (camera at 3.5 km near the mid layer) show
   block-shaped banding along the horizon. Most likely cause: the statistical layer medium (32 altitude bins)
   seen edge-on. It isn't the weather-map border or the march budget; I tested both and neither changed it. Not
   fixed.
2. **High vs Reference.** High shows less of the salmon underside light (4.5 % vs 11.4 % of sky pixels), because
   of its speed-ups (quarter-rate sampling, the cached far field and the shorter cone for deep samples). Use
   Reference for comparisons.
3. **Camera white balance** isn't modelled. The physically blue twilight cast stays in the renders, while the
   phone's auto white balance neutralised the photos.
4. **Not modelled:** atmospheric refraction (~0.5° at the horizon: sunset timing is geometric), stratospheric
   aerosols (the "purple light" of deeper twilight), ice-crystal halos.
5. **Approximations:**
   - The illumination cascade uses the camera column (horizontally uniform light between layers).
   - The base-entry term assumes a roughness slope derived from the undulation.
   - The deck edge is placed relative to the observer, as a composition control like `clear_radius`.
6. **Path tracer** not run with the overhaul (sec. 0). It uses the same shared functions; its weather variants
   compile.
7. `tools/weather_preview` is the **pre-overhaul** CPU model, kept as a legacy before/after reference. It is no
   longer in step with the shaders.
8. Stars can show at −1° when the camera is at several kilometres altitude: the night-sky system's star
   brightness is unchanged.
9. Overcast and thunderstorm decks look plausible but featureless under auto exposure.

## 9. Files

**New:**
- `shaders/atmo_transmittance.comp`, `atmo_multiscatter.comp`, `atmo_skyview.comp`
- `src/weather/spectral.{h,cpp}`
- `tools/sky_compare/`
- `docs/atmosphere_overhaul/`

**Rewritten:** `shaders/weather_common.glsl`, `clouds.glsl`, `sky_common.glsl`, `weather_map.comp`,
`cloud_layer.comp`, `cloud_shadow.comp`.

**Changed:**
- Shaders: `sky_render.comp` (blue noise, footprint at any resolution, exact transmittance only where needed,
  slow-term caching), `sky_lighting.comp`, `weather_noise.comp` (warp noise), `weather_composite.comp`.
- Renderer: `weather_renderer.{h,cpp}` (images, bindings 0-41, uniforms, passes, presets), `render_settings.h`.
- Weather: `weather_params.{h,cpp}` (16 new fields, `twilight_deck` preset), `weather_system.{h,cpp}` (layers,
  winds), `atmosphere_model.cpp` (spectral CPU model), `weather_test.cpp`.
- App: `application_weather.cpp` (UI, `--sky-quality`), `main.cpp`, `CMakeLists.txt`.

**Removed:** `shaders/weather_lut.comp` (replaced by `atmo_transmittance.comp`).

**Running it:**

    sponza_renderer --no-ray-tracing --weather twilight_deck --weather-freeze --look-at 0 40 0 96.6 80 -25.9 [--sky-quality reference]
    sky_compare --match-exposure --ref <photo> [rotate=90] [top=0.6] ... --render <png> top=0.84

## 10. References

- S. Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique", EGSR 2020.
- E. Bruneton, "A Qualitative and Quantitative Evaluation of 8 Clear Sky Models", TVCG 2017; solar and ozone tables
  from his precomputed-atmospheric-scattering demo (2017).
- E. Bruneton, F. Neyret, "Precomputed Atmospheric Scattering", EGSR 2008.
- C. Wyman, P.-P. Sloan, P. Shirley, "Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2013.
- J. Jendersie, E. d'Eon, "An Approximate Mie Scattering Function for Fog and Cloud Rendering", SIGGRAPH 2023 Talks.
- B. T. Draine, "Scattering by Interstellar Dust Grains", ApJ 2003 (phase function).
- M. Wrenninge, C. Kulla, V. Lundqvist, "Oz: The Great and Volumetric", SIGGRAPH 2013 Talks (multiple-scattering octaves).
- S. Hillaire, "Physically Based Sky, Atmosphere and Cloud Rendering in Frostbite", SIGGRAPH 2016 Course.
- A. Schneider, "The Real-time Volumetric Cloudscapes of Horizon Zero Dawn", SIGGRAPH 2015; "Nubis", 2017.
- R. Ulichney, "The void-and-cluster method for dither array generation", SPIE 1993.
- M. Roberts, "The Unreasonable Effectiveness of Quasirandom Sequences" (R2), 2018.
- C. D. Levermore, G. C. Pomraning et al., binary Markov mixtures (the statistical far field, kept from 2026-11-23).
- A. Ångström, "On the atmospheric transmission of sun radiation and on dust in the air", Geogr. Ann. 1929.
