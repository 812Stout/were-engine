# Rendering regression audit and recovery (2026-11-23)

Status: complete (Phases A–E). The path tracer was **not** run: no approval, and none of the fixes were
validated for it.
Every claim is marked **VERIFIED** (reproduced and measured), **CONFIRMED IN CODE** (read in the
diff, not yet measured) or **SUSPECTED**.

## 0. Baselines and snapshot

The repository has no commits (`git status`: "No commits yet", everything untracked), so git
cannot provide a known-good version. The baselines were rebuilt instead from the session
transcript, which records every file modification with its exact old and new text:
- Each patch script was replayed against a recording proxy to capture its replacement pairs.
- The pairs were applied in reverse order to a copy of the tree.
- Whole-region replacements were restored from file contents printed earlier in the transcript.

| Tree | Location | What it is |
|---|---|---|
| **Snapshot** | `../sponza_renderer_snapshots/2026-11-23_pre_recovery/` | Everything as it was before this recovery: sources, shaders, tools, reports, generated sky assets, your settings file and your session log. |
| **B0** | `../sponza_renderer_baseline0/` | The engine before today's two overhauls: the state you ran on 2026-11-15/17. 119 operations reversed. Its 20 validation errors (`VUID-VkMemoryBarrier2-dstStageMask-07946` with `--no-ray-tracing`) are a known bug that the morning overhaul fixed, and reproducing it is evidence the reconstruction is faithful. The offline `weather_preview` tool could not be fully reconstructed and is not built; the engine is. |
| **B1** | `../sponza_renderer_baseline/` | After the weather lighting overhaul (06:15–09:56), before the night sky (from 09:56). 50 operations reversed. |
| **Current** | `./` | Night sky and lighting changes included. |
| **Your session build** | `build/dev/bin` (built 10:56) | Night-sky code **without** the four fixes made after 10:56 (Moon cache, shadow skip, pre-exposure, Milky Way storage scale), running against the sky assets regenerated at 11:17. |

All baselines build. They share `vcpkg_installed` and `assets` with the main tree through junctions
(read-only use).

## 1. Files changed by the night sky / lighting work (B1 → current)

| | Files |
|---|---|
| New | `src/weather/astronomy.{h,cpp}`, `shaders/star_splat.comp`, `shaders/scene_meter.comp`, `tools/sky_assets/sky_assets.cpp` |
| Atmosphere / sky | `weather_common.glsl` (123 lines), `sky_common.glsl` (69), `sky_render.comp`, `sky_resolve.comp` |
| Clouds | `clouds.glsl` (84: lighting only), `cloud_layer.comp` (12), `cloud_shadow.comp` (5) |
| Compositing | `weather_composite.comp` (91) |
| Scene shading | `mesh_pbr.frag` (25), `mesh.frag`, `sky.frag`, `common.glsl`, `pathtrace.rgen` (3) |
| Exposure / tone | `tonemap.frag`, `post_process.{h,cpp}`, `weather_system.cpp` (224), `scene_meter.comp` |
| Coordinates | `atmosphere_model.{h,cpp}`, `astronomy.cpp` |
| Lights | `render_settings.h`, `renderer.cpp`, `scene_loader.cpp`, `fbx_loader.cpp`, UI files |
| Renderer plumbing | `weather_renderer.{h,cpp}` (269), `renderer.cpp` (56) |

## 2. Regression inventory

### VERIFIED

**R1 – Milky Way rendered about 10^6 too bright (your "375 lux" night).**
- **Reproduced** at the exact sky state in your log (JD 2452163.5: Sun −61°, Moon 8° up, 47% lit).
  - Your build: diffuse sky **0.070 units = 373 lux** (your log said 375.3), exposure +2.8 EV, a
    blazing Milky Way.
  - Current source, identical inputs: 0.000 (three-decimal log).
  - B1: 0.000.
- **Root cause:**
  - At 11:16 the Milky Way map's storage format changed: values are stored ×1e6 for half-float
    precision, and the engine multiplies by 1e-6.
  - At 11:17 `assets/sky/generated/milkyway.bin` was regenerated in place, but the file header
    version stayed at 1.
  - Your dev executable (10:56, multiplying by 1.0) loaded the new file without complaint.
- **Effects:** it entered the sky cube, so the SH sky light lit the scene and clouds with about
  400 lux at night, and it pulled the exposure about 13 EV too low.
- **Responsible:** `tools/sky_assets/sky_assets.cpp` (unversioned scale),
  `weather_renderer.cpp` (loader accepts any v1 file), and a stale build directory.

**R2 – World orientation silently changed; every preset's Sun moved.**
- `sunDirectionFromAngles` changed from `z = +cos e cos a` to `z = −cos e cos a`, and the
  astronomy mapping uses north = −Z.
- The baseline documented "azimuth 0 = +Z, 90 = +X".
- **Result:** the same preset now puts the Sun on the opposite Z side of the scene. That changes
  which courtyard walls are lit, the shadow directions and which cloud sides are lit; the
  golden-hour preset also moves its cleared sun-side sky.
- **Reproduced:** golden-hour cumulonimbus, same preset file in B1 and current, gives a different
  sun position and cloud arrangement.
- Internal consistency is **not** affected: Sun disc, shadow maps, cloud lighting, sky cube and
  environment lighting all use the same world vector.
- **Why it was changed:** the baseline's "north +Z, east +X" is a mirrored sky in this right-handed
  Y-up world. Star patterns would come out reversed. No rotation can reproduce the old Sun path
  with correctly oriented stars.

**R3 – GPU cost of the sky and cloud march up 30–80%.**

Golden-hour sky view, per-pass averages:

| Pass | B1 | Current |
|---|---|---|
| Sky View | 0.991 ms | 2.156 ms |
| Sky Cube Face | 0.093 ms | 0.211 ms |
| **Frame** | **3.16 ms** | **4.84 ms** |

Day scenarios: cumulus 2.98 → 4.12 ms, towering cumulus 4.69 → 6.52 ms.

Cause (in code): every sky / cloud sample now evaluates night terms even by day:
- Moon beam (`cloudBeamScattering` light 1)
- two-light air scattering (`airInscatterAll`)
- artificial skyglow (`artificialLightField`)
- Milky Way / airglow lookups

**R4 – Precision banding at night and an 18.8 ms shadow pass for a sub-horizon key light.**
Present in your build; already fixed in the current source (pre-exposure, FP32 sky buffers,
shadow pass skipped when the key light delivers nothing).

**R5 – Golden-hour cumulonimbus composition (B0 → B1, morning overhaul).**
- B0: a continuous wall of towers.
- B1 and current: the sun-facing half of the sky is cleared (`weather_map.comp`, "since
  2026-11-23"), leaving isolated towers with flat, haze-faded bottoms.
- This is a deliberate model change (the open line to a low sun) that produces the "disconnected
  towers / abrupt horizontal cutoff" look.

**R6 – Stratus / overcast decks (B0 → B1, morning overhaul).**
- B0: a structured deck with gaps and a smooth horizon.
- B1 and current: a uniform full-depth deck ("deep decks", `weather_map.comp`) with **bright
  speckles along the deck near the horizon**.
- Root cause still to be established.

### VERIFIED NOT A REGRESSION OF THE NIGHT-SKY WORK

- **Cloud density, shapes and placement.** Identical in B1 and current for cumulus, towering
  cumulus, cumulonimbus and stratus (locked exposure, frozen weather, same Sun world direction).
  `cloudDensity`, the noise, the weather map and the profiles are byte-identical.
- **Daytime cloud lighting.** Optical depth, cover, beam transmittance and diffuse sky are equal
  within noise. The Sun keeps march weight 1, i.e. full self-shadowing.
- **Exposure applied once.**
  - HDR writers: `mesh.frag`, `mesh_pbr.frag`, `sky.frag`, the weather composite. Each multiplies
    by P once.
  - The tone mapper divides once.
  - Both sides compute P from the same exposure; the path tracer keeps P = 1.
  - No bloom pass, no raster TAA. The sky-view history is physical FP32.

### SUSPECTED (to verify in Phase B/D)

| | Suspicion |
|---|---|
| S1 | Sun / Moon discs visible through optically thick cloud. |
| S2 | Cloud horizon cutoff: geometric (shell intersection / max distance) or compositing. Already present in B0? |
| S3 | Night clouds too orange: magnitude of the skyglow up-light on cloud bases. |
| S4 | Night exposure saturating at the +16 EV clamp. |
| S5 | Milky Way calibration in the current source: needs an independent, precise measurement. |
| S6 | Bistro raster nights black (no point lights; lamps only emissive). |

## 3. Recovery (Phases B–C): what was changed, per regression

Every fix was rebuilt and tested with the CPU suite (`--weather-test`, 77/77 at the end, with 1 new
check). It was then reproduced and verified on the GPU in raster mode with `--validation` and
identical presets, cameras and timestamps; exposure was locked where radiometry was compared. Evidence
is in `docs/rendering_recovery/`.

### R1 – Milky Way 10^6 too bright: **FIXED, VERIFIED**

| | |
|---|---|
| **Stage** | Asset loading (not the shaders or the calibration). |
| **Change** | Sky assets now use format **version 2**: the header carries `valueScale`, the factor from stored to physical value (1e-6 for the Milky Way, 1 for the Moon maps). The engine takes the scale from the file instead of a hard-coded 1e-6, and **refuses** any other version with a logged reason instead of reinterpreting it. Assets regenerated; the original scientific files in `assets/sky` are untouched. The dev build was rebuilt (12:54), so it is no longer stale. |
| **Files** | `tools/sky_assets/sky_assets.cpp`, `src/renderer/weather_renderer.{h,cpp}` |
| **Diagnostics** | The 10 s lighting log line printed sky irradiance with three decimals ("0.000" at night). It now prints significant figures and lux. Logging only. |

Verified:
- **The stale 10:56 executable** now logs "Milky Way false" and renders no Milky Way. It can no longer
  produce the 375 lux night.
- **Independent radiometric reference** (`docs/rendering_recovery/mw_reference.py`): it integrates the
  map file itself over the hemisphere with a standard V-band extinction, not the engine's atmosphere.
  Case: 2001-09-17 0h UT, 24.4° N, new Moon, Bortle 1.

  | Source | Natural sky illuminance (Milky Way + airglow) |
  |---|---|
  | Reference, extinction applied, scattered light ignored | 0.00059–0.00069 lux |
  | Reference, no extinction | 0.00093 lux |
  | **GPU, measured** | **0.00085 lux** |

  The GPU value sits between the two bounds, as it should once scattering in the air is included. The
  commonly quoted moonless natural sky is 0.0007–0.002 lux.
- **Absolute surface brightness of the map** (catalogue stars removed) against published integrated
  starlight:

  | Region | This map (mag/arcsec²) | Published |
  |---|---|---|
  | North galactic pole | 23.8 | ~23.5 |
  | Cygnus | 21.5 | ~20.5–21 |
  | Galactic centre | 20.8 | ~20.3 |
  | Sagittarius star cloud | 18.9 | ~19.5 (0.5 mag bright) |

  The map is linear-calibrated against catalogue stars V 3–5.5. The shallow photometric slope (−0.31
  instead of −0.4) is consistent with aperture losses on bright stars, which have wider profiles; it
  does not by itself show non-linearity.
- **Your other readings explained.** Your log's 21.39 cd/m² cannot belong to the same moment as
  375.3 lux (the UI computes mean luminance as illuminance / π = 119 cd/m²). Both were contaminated by
  the same 10^6 error. The Moon's 0.0258 lux was correct.

Images: `R1_milky_way_user_build_vs_current_vs_baseline.png` (your build | current | B1).

### R2 – World orientation: **FIXED, VERIFIED**

**Change:** one explicit scene ↔ geographic mapping, documented in `astronomy.h`:
- **north = +Z** (the engine's convention before the night sky) and **east = −X** (needed for a proper,
  non-mirrored rotation).
- Used by the astronomy (Sun, Moon, stars, Milky Way) **and** by the manual sun angles.

**Files:** `astronomy.{h,cpp}`, `atmosphere_model.{h,cpp}`, the azimuth readout in
`application_weather.cpp`, `weather_preview.cpp`.

**Effect on presets:**
- **North–south placement is restored.** Every preset's Sun is back on the side of the scene it was on
  before the night sky, so the same walls are lit.
- **East–west is mirrored relative to the old engine.** This is unavoidable: the old "north +Z, east
  +X" was a mirror image no real sky can follow, and reproducing it would reverse every constellation.
- **The one built-in preset with a manual azimuth** (golden-hour cumulonimbus) changes from 255° to
  105°, which is exactly its old world direction. The change is in the preset file and in the
  built-in definition, with a comment. It is explicit, not silent.
- **Wind direction** was never part of the change and is untouched.

**New tests:**
- Facing north (+Z), east (−X) is on the right, i.e. not mirrored, and the manual and astronomical
  east agree (dot 1.00000).
- Manual angles give the astronomical Sun's direction (dot 1.0000000).

**GPU (`R2_orientation_baseline_prefix_fixed.png`):**
- Partly cloudy, 14:00, courtyard:
  - B1 lights the upper wall.
  - The pre-fix build lit nothing in this view (Sun on the other side).
  - The fixed build lights the same wall, at its other end (the east–west mirror).
- Golden hour: B1 and the fixed build are identical.

**Internal consistency was never broken:** Sun disc, shadow maps, cloud lighting, sky cube and SH sky
light all take the same world vector.

### R3 – GPU cost of the sky / cloud march: **PARTLY RECOVERED, VERIFIED**

**Change:** the night-only per-sample terms are skipped while they cannot matter. These are uniform
branches, decided on the CPU with the same relative test the Moon's cloud self-shadowing march already
used: below 1e-4 of the sunlight at cloud altitude, which every daytime frame meets at any Bortle
class. Skipped terms:
- the Moon's air scattering, cloud-shadow visibility, far-field and cirrus terms
- the Moon term inside `groundIrradianceTotal()`, which runs per cloud sample
- the Moon's diffuse term in `cloudAmbient`
- the skyglow field (new flag in `skyglowColour.w`; always on for the skyglow diagnostic view)

The Sun's beam is no longer looked up where its visibility is 0 (inside cloud).

**Files:** `weather_common.glsl`, `sky_common.glsl`, `clouds.glsl`, `weather_renderer.cpp`.

**Measured** (golden-hour sky view, same preset, two runs each):

| | B1 | Before | After |
|---|---|---|---|
| Sky View | 1.18 ms | 2.16 ms | **1.56–1.61 ms** |
| Frame | 3.35 ms | 4.84 ms | **4.07 ms** |

Over the whole daytime matrix (21 paired runs) the frame cost is **+15% median** over B1 (range −1% to
+29%; Bistro ≈ +0–10%). Before, it was +30–80%.

**Ruled out by experiment:**
- FP32 sky buffers: FP16 measured the same.
- The Milky Way / airglow lookup.
- The Moon's cone-march copy.
- A single-instance beam loop: slower.

**Remaining:** about 0.4 ms on Sky View, most likely register pressure / code size from the
night-sky branches. Pinning it down needs a shader profiler (Nsight / RGP); not done.

### R4 – fp16 banding at night, shadow pass for a sub-horizon key light: **FIXED EARLIER, NOW IN THE DEV BUILD**

The fixes were in the source since 11:13–11:16; the dev build you ran predated them. The dev build is
rebuilt.

### S1 – Sun disc visible through opaque cloud: **FIXED, VERIFIED**

This also affects the Moon and the stars. It was present in B1 already, so it is older than the night
sky.

| | |
|---|---|
| **Stage** | Sky march → compositing. |
| **Root cause** | The lit march stops once the view ray is 99.7% opaque. That is correct for the sky's own radiance, but it left the ray's stored cloud transmittance at ~0.003. The composite dims the Sun disc (~3e5 × the sky), the Moon and the stars by that value, so the Sun showed as a white dot through the overcast deck (optical depth 11.8) and through a heavy-rain deck of optical depth 56 (true transmittance e^-56). |
| **Change** | For the camera's sky view only (`gExactCloudTransmittance`), the march continues **density-only** after the cut-off (coarse steps, base shape, no lighting) until the cloud transmittance is below 1e-7 (where even the Sun disc falls under the sky) or the ray leaves the layer. The disc compositing is unchanged. |
| **Files** | `sky_common.glsl`, `sky_render.comp` |
| **Verified** (`S1_sun_through_clouds_B1_before_after.png`) | The Sun is gone behind the overcast and rain decks, and still visible through the cumulus gap. Sky View: overcast 1.39 ms, heavy rain 1.44 ms. |

### R6 (part) – bright speckles along overcast decks near the horizon: **FIXED (same cause as S1), VERIFIED VISUALLY**

The speckles were light added behind rays cut off at 0.003 transmittance. With the exact transmittance
they are gone. Evidence: `R6_horizon_speckles_before.png` (current then, B0) and
`R6_horizon_after_and_march_steps.png`.

## 4. Not changed: decisions and judgements left to you

**R5 – golden-hour cumulonimbus composition (morning overhaul).**
- The preset's clear radius now clears the sun-facing half of the sky. That produces the isolated
  towers with flat, haze-faded bottoms; B0 had a continuous wall.
- It was added deliberately: with a homogeneous field, the towers between a low Sun and the scene
  block it, and the lit faces go dark (the "golden storm" fix).
- It is a composition control active only with `clear_radius > 0`, i.e. in this preset.
- Not reverted. Evidence: `R5_cumulonimbus_B0_B1_current.png`. If you prefer B0's wall of towers,
  remove the sun-side term in `weather_map.comp` (marked "since 2026-11-23").

**R6 – full-depth decks (morning overhaul).**
- When cover is above 0.85, stratus and stratocumulus fill the layer: uniform overcast instead of B0's
  structured deck with gaps.
- It was added because the heavy-rain deck was a 0.7 km sheet that let about half the daylight through.
- Not reverted. Evidence: `R6_stratus_B0_B1_current.png`.

**Cloud shapes ("rock-like towers", blocky silhouettes).** The density field is byte-identical before
and after the night sky; cumulus and towering cumulus are also visually identical to B0. The "rock"
look is the cumulonimbus composition above (R5); no change in the noise, erosion, profiles or
step sizes was found.

**S2 – horizon cutoff.**
- No geometric cutoff was found in cumulus, towering cumulus or stratus horizon views. The explicit
  clouds blend into the statistical far field.
- The abrupt cases seen were the R5 composition and the S1/R6 speckles.
- The entry/exit-distance diagnostic views were not built.

**S3 – night clouds too orange / too bright.** Measured, physically plausible:

| Night | Sky illuminance |
|---|---|
| Clear, Bortle 4 | 0.0025 lux |
| Clear, Bortle 8 | 0.045 lux (consistent with 18.0 mag/arcsec² at the zenith) |
| Overcast, Bortle 8 | 0.21 lux (4.8× clear) |

Kyba et al. measured cloud amplification of 3–10× in Berlin, with overcast city nights comparable to
full moonlight. The hue is the default skyglow colour (3200 K, adjustable). The Milky Way does not
light clouds noticeably now (R1).

**S4 – exposure.**
- Exposure is applied once (audit in §2). Nights reach the +16 EV clamp where intended (dark
  adaptation).
- **Thunderstorm**: noon under optical depth 147 gives 121 lux; the image is near-black at +1.9 EV in
  both B1 and current. That is the morning overhaul's deliberate partial adaptation ("a storm stays
  darker"). Physically dark, but probably too dark on a display. Not changed (`T_storm.png`).

## 5. Validation (Phase D)

- **CPU:** `--weather-test` 77/77 (astronomy, photometry, the new frame checks, weather).
- **GPU (raster):** 44 runs of the current build + 21 B1 comparison runs + earlier A/B sets. All exited
  cleanly with **0 Vulkan validation errors**. Scenarios (`validation_scenarios.txt`):
  - daytime: clear midday, overcast midday, golden hour, sunset
  - night: civil twilight, astronomical twilight, clear moonless, full Moon, Bortle 1, Bortle 8
  - weather: heavy rain (day and night), cumulus, cumulonimbus, towering cumulus, stratus
  - cameras: courtyard, roof sky view, Bistro, horizon-facing, vertically up

  Results with exposure and GPU ms: `validation_results.txt`.
- **Tiles:** `T_val_day_court.png` (B1 | current), `T_val_night.png`, `T_val_clouds.png` (B1 | current
  horizon views).
  - Caveat: in the golden-hour row of `T_val_day_court.png` the B1 image read the updated preset (105°)
    in its old convention, so it is not a valid comparison. The valid one is in
    `R2_orientation_baseline_prefix_fixed.png` (identical).
- **Zero validation errors were not taken as proof of correctness.** Every fix above was checked
  against images and measured values.
- **Not done:**
  - path tracer (no approval)
  - RenderDoc captures (not needed: the root causes were found in code and confirmed by experiment)
  - 16 × 2 full scene coverage. Bistro was run for 9 scenarios; nights in Bistro raster remain black
    (no point lights; open item from the night-sky report).

## 6. Remaining issues

1. **R3:** ~0.4 ms Sky View overhead by day (+15% frame median) still unexplained; needs a shader
   profiler.
2. **R5 / R6** morphology decisions (above).
3. **Thunderstorm exposure** (above).
4. **Bistro raster nights** are black (no point lights).
5. **Path tracer:** untested with any of these changes. Its night images still lack the pre-exposure
   (P = 1).
6. The **east–west mirror** of sun paths relative to the pre-night-sky engine is permanent by
   necessity (R2).
