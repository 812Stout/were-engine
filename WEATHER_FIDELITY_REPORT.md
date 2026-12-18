# Weather visual fidelity and bug-fix pass (2026-11-15)

**Nothing in this pass has run on the GPU.** Everything below was built, compiled (all 142 SPIR-V
shader variants) and checked with CPU-only tools: the weather test, the CPU port of the sky and
cloud shaders (`weather_preview`), a CPU replay of the sky reconstruction, and a CPU hydrology run
on the real Sponza and Bistro geometry. GPU timings, validation-layer cleanliness and the in-engine
look are unverified. The earlier GPU-timeout system crashes (CRASH_INVESTIGATION_REPORT.md) are not
assumed to be resolved. Section 7 is the staged GPU test plan; each stage needs your go-ahead.

Each finding is marked **confirmed** (reproduced, measured or read unambiguously in the code) or
**hypothesis** (plausible, not demonstrated).

---

## 0. Your runs this morning (evidence used)

- **09:26-09:39, Sponza, path tracer, weather on (partly cloudy, then 16 and 35 mm/h rain): shut
  down cleanly.** The `[TRAIL]` lines show 8-22 ms per frame, the slowest submit-to-present 25 ms
  after start-up, and no warnings except the "previous run did not shut down" notice. Sponza with
  weather and rain ran for 13 minutes without a slow frame.
- **09:24-09:25 (the run before it): the process stopped responding.** Its log
  (`sponza_renderer.crash-20261115-092627.log`) ends at 09:25:54 with an ordinary status line
  (weather on, 9 ms frames). Windows Error Reporting logged **AppHangTransient** for
  sponza_renderer.exe at 09:26:26. The display did not drop and the PC did not restart, and there
  is no process dump. Every 2-second wait on the GPU fence and the swapchain logs a warning, and
  none was logged, so the main thread was stuck somewhere else: a driver call (submit, present) or
  CPU code. **Cause unknown.** The only remedy available offline was diagnostics, so a main-thread
  hang watchdog was added (section 3.8): the next such hang writes a process dump and names the
  stage.

---

## 1. Root causes of the visual defects

### 1.1 Sky checkerboard / diagonal crosshatch: **confirmed**
`sky_resolve.comp`. In quarter-rate mode (the default) one pixel of each 2 x 2 block is marched per
frame. Fresh samples are therefore 2 pixels apart, and the 3 x 3 neighbourhood used to clamp the
history around a freshly marched pixel contained only that pixel. The clamp box had zero width, the
history was clamped to the new sample, and **no temporal accumulation happened at all**. The screen
showed raw single-sample marches. Their jitter is interleaved gradient noise (IGN), which is
diagonally structured by design and relies on accumulation to disappear. Two smaller faults made it
worse:
- the per-pixel jitter advanced by 4 x 0.618 = 0.472 per march, an almost alternating sequence
- IGN was evaluated on a sub-lattice it is not designed for
- the lighting cube map had the same per-update problem (0.708 per update)

Measured with a CPU replay of the GPU pipeline (`weather_preview --reconstruct`: half-resolution
march, quarter-rate pattern, resolve, 200 static frames, compared with a 32-jitter converged
reference):

| Partly cloudy, view pitched 30 degrees | Before | After |
|---|---|---|
| Clear-sky error (relative RMSE), 400 x 224 | 7.95 % | 1.13 % |
| Clear-sky error (relative RMSE), 640 x 360 | 8.60 % | 1.78 % |
| Error image | diagonal stripes everywhere | fine unstructured noise; horizontal dashes at distant cloud edges |

Images: `docs/weather_fidelity/sky_reconstruction.before(.error).png` and `.fixed(.error).png`
(error x 5 around grey).

### 1.2 God rays: bright narrow vertical columns ("waterfalls"), fragmented shafts, abrupt steps
- **Confirmed: vertical light columns.** `cloudSunVisibility` (`sky_common.glsl`) projects a point
  along the sun onto the cloud-base plane, where the shadow map is stored, but only for points
  *below* the base (`rise = max(base - h, 0)`). Points inside the cloud layer were looked up at
  their own column. A gap in the shadow map therefore lit a vertical column of air reaching the
  layer top, 6-12 km tall. Reproduced in the CPU preview: towering cumulus showed a bright
  vertical beam in the sky that vanishes when the cloud-shadowed haze is switched off, and is gone
  after the fix. The golden-hour view toward the sun lost a thin bright vertical streak between
  two towers.
- **Confirmed: undersampled, statically patterned cloud shadow map.** The map took 20 steps along
  the sun, up to 1.5 km apart at a low sun, with a fixed IGN jitter per texel. It therefore carried
  a frozen diagonal noise pattern, and the haze projected it into the sky as fragmented shafts.
  Against a 256-step reference: sun-visibility error 0.070 before and 0.010 after.
  Texel-to-texel noise was 0.0099 before and 0.0011 after, where the real variation is 0.0007:
  the old map was about 14 times noisier than the clouds themselves.
- **Confirmed: too few haze samples.** 10 samples covered the air in front of the clouds, up to
  140 km for a horizontal ray, so one shadow-map lookup stood for kilometres of haze. Switching the
  shadowed haze off halved the golden-hour clear-sky noise (4.9 % to 2.2 %): it was the largest
  noise source.
- **Physics: multiple scattering followed the per-point shadow.** That made lit columns stand
  against near-black haze. Multiply scattered light travels kilometres, so it now follows the
  regional cloud cover. This is a deliberate change of look: shadowed haze is somewhat brighter,
  and shafts are single-scattering beams.
- **The "light steps" setting (UI) does not affect god rays.** Investigated: it sets the cone
  march toward the sun for cloud self-shadowing only. The shafts come from the shadow map and the
  haze samples, which have their own step counts. Not a cause.

### 1.3 Repetitive, similarly sized clouds; too little coverage: **confirmed**
`weather_map.comp` / `clouds.glsl`. One cell field and one profile family per preset, one cloud
base for every cloud, and a coverage threshold that assumed the cell field is uniformly
distributed (it is not).

Measured with `weather_preview --cloud-stats`. Columns on a 100 m grid over 24 x 24 km are marched;
connected cloudy columns form clouds; sky cover is the share of the sky above 10 degrees whose
cloud transmittance is below 0.5.

| Preset (coverage setting) | Sky cover before → after | Thickness before → after (mean ± sd, CV) | Cloud diameter CV before → after |
|---|---|---|---|
| Partly cloudy (0.52) | **0.07 → 0.42** | 429 ± 97 m, CV 0.23 → 370 ± 216 m, CV 0.58 | 0.77 → 1.42 |
| Towering cumulus (0.48) | 0.42 → 0.53 | CV 0.53 → 0.49 | 0.81 → 0.79 |
| Golden-hour cumulonimbus (0.58) | 0.42 → 0.37 | CV 0.75 → 0.79 | 1.70 → 1.64 |
| Overcast (0.97) | 0.93 → 0.93 | | |
| Light / heavy rain (0.92 / 1.0) | 0.85 / 0.99 → 0.84 / 0.96 | | |
| Thunderstorm, snow | 1.00, 0.92 → 1.00, 0.93 | | |
| **Fog (0.85)** | **0.11 → 0.76** | | |

The Fog preset now shows the low cloud deck its parameters ask for. That is a visible change.

**Hypothesis, not addressed: "large formations repeat across the horizon."** I could not reproduce
or measure this. The 3D shape-noise texture tiles every 4.2 km x cloud scale; per-cell noise offsets
hide the tiling, and the new regional fields change the arrangement, but the tiling itself is
unchanged.

### 1.4 White circular rings in rain: **confirmed**
`weather_composite.comp`, function `splash()`. A screen-space overlay painted expanding rings in
sky colour, at 45 % opacity, over every exposed up-facing pixel within 25 m. It was a placeholder.
The real ripples are in `weather_surface.glsl` (`rippleGradient`), and they are untouched.

### 1.5 Sheltered ground completely dry with a sharp edge: **confirmed**
`hydrology.h/.cpp` stored only the top-most surface of each grid cell. Ground under a roof did not
exist in the simulation, and `applyWeatherSurface` returned early for any point below its cell's
top surface. Sheltered ground was therefore dry by construction, and the wet/dry boundary followed
the cover's outline cell by cell (0.2 m cells in Sponza). Separately, bilinear filtering mixed roof
and street values at edges.

### 1.6 Too little runoff on walls and slopes: **confirmed**
There was no runoff model for walls. They had a static wetness streak pattern, and water flow
existed only on up-facing surfaces.

---

## 2. What was changed, file by file

| File | Change |
|---|---|
| `shaders/sky_resolve.comp` | Clamp statistics from the fresh samples of a 5 x 5 window (always 4-9 in quarter-rate mode); the box always contains the current sample; shared `reproject()` |
| `shaders/sky_render.comp` | Quarter rate: jitter per 2 x 2 block advancing once per march, the block's 4 pixels a quarter apart; cube faces: jitter advancing once per update; march-steps diagnostic |
| `shaders/cloud_shadow.comp` | 12-32 steps of at most ~300 m, white-noise jitter changing every frame, exponential history in cloud space (ping-pong maps, exact texel shift) |
| `shaders/sky_common.glsl` | In-layer points projected along the sun to the base (vertical-column fix); air in front of the clouds: 15 samples in the first 25 km plus 5 beyond (was 10 over all of it); `marchSteps` output; volumetric-only diagnostic |
| `shaders/weather_common.glsl` | `regionalSunVisibility()`; multiple scattering follows it at 70 %; diagnostic-view constants; `weatherHeat()` |
| `shaders/weather_map.comp` | Rewritten: second map (base, local type, density, erosion); regional coverage / type / cell-size / base fields; two cumulus cell scales with a skewed depth distribution; stratocumulus packed cells; stratus sheets; presence calibrated against measured field quantiles; minimum depth follows the cell field |
| `shaders/clouds.glsl` | Per-column base and top; family-weighted profiles and fill; horizontal stretch for stratiform; density and erosion multipliers from map 2 |
| `shaders/weather_composite.comp` | Splash overlay removed; aerial perspective uses an unslanted open-sky test; drips (`dripsAlongRay`); 8 diagnostic views |
| `shaders/weather_surface.glsl` | Two-layer sampling (`hydroLayerTexel`: each neighbouring cell contributes the layer the point lies on); rain occlusion follows the wind slant; `wallFoot` (splash-up / capillary zone, also under cover); `surfaceRivulets` / `wallRunoff`; impact ripples on films and below drip lines. `rippleGradient` and `flowGradient` unchanged |
| `src/weather/hydrology.h/.cpp` | Sheltered-ground nodes; node links (open ground ↔ ground under a cover, roofs over their edges); shelter distance and direction (Dijkstra); wind-driven rain (cover height x wind / 6.5 m/s) and impact spray; drip rate where water falls more than 0.5 m; ground chosen by flood fill from open ground (`chooseShelteredGround`); cover height from the ceiling directly above; texels in 2 rows per cell, water + drip as half floats |
| `src/renderer/weather_renderer.h/.cpp` | Weather map 2 (bindings 9 / 22); two cloud shadow maps plus history (binding 23); raw sky samples for the history view (binding 24); hydrology texture 2 x height; diagnostic view and exposure compensation in the uniforms; history reset when the view changes |
| `src/renderer/render_settings.h` | `WeatherDebugView` |
| `src/core/application_weather.cpp` | Ground-candidate query (lowest 4 of up to 16 up-facing surfaces, each with its ceiling); scene ground level and wind passed to the hydrology; "Diagnostic view" combo; sheltered-ground statistics; `--weather-debug` |
| `src/core/hang_watchdog.h/.cpp` (new), `main.cpp`, `application.cpp`, `application_explore.cpp`, `renderer.cpp` | Main-thread hang watchdog with named stages; `--watchdog-test` |
| `src/weather/weather_test.h/.cpp` | 7 new checks; texel check for the new layout; `--hydrology-scene` |
| `tools/weather_preview/weather_preview.cpp` | Kept in step with the shaders; `--reconstruct`, `--cloud-stats`; `WEATHER_V1=1` renders the previous version for comparisons |
| `README.md`, `docs/weather_fidelity/*` | Documentation, before / after images (CPU preview), hydrology maps |

---

## 3. How the fixes work

1. **Sky.** The resolve compares the history only against samples marched this frame, from a
   window that always contains several of them. The jitter is stratified within each 2 x 2 block
   and advances once per march, so the exponential history now averages about 19 marches per pixel.
2. **God rays.**
   - Every haze sample traces back along the sun to the cloud base before looking up the shadow
     map, so shafts slant with the sun.
   - The shadow map converges over frames to a smooth optical depth. Clouds are fixed in cloud
     space and the map centre moves in whole texels, so the history stays exact.
   - The near haze, where shafts can exist, gets its own samples.
   - Multiply scattered light is regional.
3. **Clouds.**
   - Each column of the weather map carries its own cloud base, top, family, density and erosion.
   - Regional fields of 15-36 km create clear gaps and denser areas, patches of a different cloud
     type, different cell sizes and a varying cloud base.
   - Cumulus come from two cell scales; their depth is skewed so most are shallow and a few
     tower; a column takes the taller of the two cells, so tops are continuous.
   - Stratocumulus are packed shallow cells; stratus are smooth, horizontally stretched sheets.
   - Coverage is calibrated so that the sky cover follows the preset's coverage value.
   - Lighting, phase functions and multiple scattering are unchanged.
4. **Splash rings.** Removed. Raindrop impacts are drawn on the surfaces themselves:
   - existing ring ripples on puddles
   - weaker rings on thin water films
   - rings below drip lines, driven by the simulated drip rate
5. **Sheltered ground and transitions.**
   - The grid has a second layer for the walkable ground under each cover, found by flooding out
     from open ground near the scene's ground level. Surfaces under floors and upper storeys are
     never reached.
   - Water flows between open and sheltered ground by water-surface height, and roof water falls
     over the edge onto the ground below.
   - Wind-driven rain reaches in up to ceiling height x wind speed / 6.5 m/s on the windward side,
     and spray wets the first ~30 cm.
   - Shading samples the layer each point lies on, and noise breaks up the wet/dry boundary along
     pores and joints instead of grid cells.
   - Rain streaks are occluded along the wind slant, so rain still appears under the windward edge
     of a cover.
6. **Runoff.**
   - Walls and slopes facing rain, or below a surface carrying water, get rivulets that follow the
     fall line: thin streams near the top edge merging into wider ones further down, meandering,
     breaking into segments and pulsing.
   - The rivulets are smooth water with a rounded cross-section (normal tilt, low roughness).
   - The lowest ~30 cm of walls wet from the ground at their foot.
   - Drips fall from cover edges in the composite: each pixel walks the view ray through the grid
     within 12 m, at most 64 cells, and draws drops falling freely from the edge height,
     motion-blurred like the rain streaks.
7. **Diagnostic views** (F10 > Weather > Diagnostic view, or `--weather-debug`):
   - cloud coverage and type at the cloud layer
   - cloud march steps (heat map)
   - temporal history: marched this frame, filled from history, size of the temporal correction
   - volumetric light: the haze alone, with cloud shadows
   - rain exposure and shelter
   - wetness and standing water
   - runoff: flow direction and speed, wall rivulets
   - drip rate

   Debug colours are compensated for the exposure. They are not saved with the settings.
8. **Hang watchdog.** The main loop names each stage it enters:
   - window events, update
   - fence wait, image acquire, command recording
   - `vkQueueSubmit2`, `vkQueuePresentKHR`, after-render

   If no frame completes for 10 s, the dump is written first, then the log names the stage and the
   dump file (`sponza_renderer.hang-<date>-<time>.dmp`, next to the log), once per run. Scene loads
   pause it, and it never terminates the program.

---

## 4. Tests performed (all CPU-only)

| Test | Result |
|---|---|
| Release and dev builds (C++ and all 142 SPIR-V variants through glslang) | Clean, no errors or warnings |
| `--weather-test`, release and dev | **44 passed, 0 failed** (37 earlier checks plus 7 new) |
| New: sheltered ground found under a 3 m cover | 240 of 240 cells |
| New: spray wets the edge and fades inward, ground rising toward the cover (no inflow), calm | wetness 1.00 at 0.1 m inside, 0.48 at 0.4 m, 0.00 at 3 m |
| New: roof runoff drips at the eave | 0.16 mm/s below the edge |
| New: water runs in under the cover when the ground falls toward it | 77 l standing, wetness 1.00 at 1 m inside |
| New: wind-driven rain only on the windward side (6 m/s) | rain share 1.5 m inside: 1.00 wind in, 0.00 wind out |
| New: water conserved over both layers | 0.107 l unaccounted of 124 l |
| Sky reconstruction replay (`--reconstruct 200`) | Section 1.1 |
| Cloud statistics, all 10 presets, old and new | Section 1.3 |
| Shadow map against a 256-step reference | Section 1.2 |
| CPU preview renders old / new | `docs/weather_fidelity/*_before.png` / `*_after.png` |
| `--hydrology-scene` Sponza (182 x 119 cells of 0.2 m) | 8,614 sheltered cells; after 10 min of 20 mm/h with 5 m/s wind: open ground 100 % wet, sheltered ground 53 % wet, 0.39 m³ standing under cover, drips 2.3 l/s, worst worker update 7.5 ms. Maps: `hydrology_sponza_*.png` |
| `--hydrology-scene` Bistro exterior (CPU only, no GPU) | 17,317 sheltered cells, 72 % wet, drips 116 l/s, worst worker update 44 ms |
| `--watchdog-test`, release and dev | dump written (0.1 MB) 1.6 s after the heartbeat stopped; stage named in the log |

The scene runs exposed and fixed two faults in my own first implementation:
- **Wrong ground under covers.** The ground was taken as the lowest surface under the cover. In
  Sponza that is geometry under the floors, so the arcades never connected to the courtyard (0 %
  wet). Fixed with the flood fill.
- **Wrong cover height.** The cover height was measured to the building roof instead of the arcade
  ceiling. That gave about 11 m of wind-driven reach, wetting whole arcades. Fixed by recording the
  ceiling above each ground surface.

The preview also exposed two artifacts of the new cloud model (hollow rings, box-like walls), fixed
before the final measurements. The box-like walls also existed, to a lesser degree, in the old
model.

## 5. Not tested

- **Anything on the GPU:**
  - frame times
  - validation layers
  - descriptor layout with the new bindings 9 / 22 / 23 / 24
  - two-row hydrology texture upload
  - shadow-map ping-pong
  - all visuals in the engine
  - drips, rivulets and every diagnostic view
  - DLSS Ray Reconstruction's reaction to the rivulet and ripple normals
- **Camera motion in the sky reconstruction** (the replay uses a static camera).
- **Interactive controls** (the Diagnostic view combo, the stats line): never operated.
- **The watchdog inside a real stalled frame.** Only the simulated stall was tested.

---

## 6. Known limitations, unresolved issues, performance

**Limitations and open issues**
- The GPU-timeout crashes (2026-11-14) and the 09:25 hang (2026-11-15) are **unexplained**.
- Remaining sky noise after the fix: about 1-2 % in clear partly-cloudy sky, about 5 % at
  golden-hour cloud edges and shafts. This is Monte Carlo noise of the cloud march and is not
  patterned.
- Horizon repetition: hypothesis only, not addressed (section 1.3).
- The rasterizer still has no wet surfaces, cloud shadows or rivulets; it now also has no splash
  overlay.
- Sheltered ground needs a connection to open ground within 0.35 m in height per cell. Floors
  behind a step higher than 35 cm, and upper storeys, get no sheltered layer: they stay dry, as
  before.
- No drains are authored for Sponza or Bistro, so roof water stays on the ground. After a long
  heavy rain it spreads widely under level arcades (Sponza after 10 min: 53 % of the sheltered
  ground wet).
- Rivulets are a material-scale pattern, not transported water: they do not track individual
  sills or cornices. Drips fall only where the simulation sees water leaving a cover edge, and only
  within 12 m of the camera.
- Changed looks:
  - Fog preset: 11 % → 76 % sky cover.
  - Partly cloudy: much more cloud.
  - Shadowed haze: brighter.

**Expected performance (unmeasured; GPU profiler zones named in brackets)**
- *Sky View* and *Sky Cube Face*: more cloud in view (partly cloudy covers 6 times more sky), one
  extra texture fetch per density sample, and 10 more haze samples per ray. The CPU preview of the
  same partly-cloudy view went from 1.0 s to 1.7 s (+70 %); a similar relative rise is likely for
  cloudy presets on the GPU. Quarter-rate marching is unchanged.
- *Cloud Shadow Map*: 20 → 12-32 steps per texel (32 for tall layers at a low sun), plus the extra
  fetch.
- *Weather Map*: three more cell-field evaluations, regional noise and a second output: probably
  about 2 times this small pass.
- *Weather Composite Pass*: drips walk up to 64 grid cells per pixel while it rains.
- Path tracer, weather variant: up to 8 instead of 4 grid fetches per surface hit, plus rivulet math
  on walls in rain.
- Hydrology worker thread: about 2 times the step cost (Sponza ≤ 7.5 ms, Bistro ≤ 44 ms per
  8-step update), off the render thread.
- VRAM: about +9 MiB (weather map 2, second shadow map); the hydrology texture doubles (Sponza
  0.7 MiB, Bistro 4.4 MiB, plus staging).

---

## 7. Staged manual validation plan (each stage needs your approval)

Rules for every stage:
- Use Sponza only. Bistro waits until all Sponza stages pass.
- Vsync on (`--vsync 1`), release build, no other GPU load (VR, recording).
- Stop at once if the display flickers, a frame takes over 1 s (log warning), the log shows a
  watchdog error, or the PC behaves unusually.
- Send `build\release\bin\sponza_renderer.log` (and any `*.hang-*.dmp`) after each stage.

| Stage | Command (from `build\release`) | What to check |
|---|---|---|
| A (CPU, safe anytime) | `bin\sponza_renderer.exe --weather-test`, `--watchdog-test`, `--hydrology-scene assets\scenes\main1_sponza\NewSponza_Main_glTF_003.gltf` | 44 passed; "dump written"; maps produced |
| B | `bin\sponza_renderer.exe --no-ray-tracing --vsync 1 --weather partly_cloudy` | Rasterizer, 2 min. Clear sky smooth, no crosshatch. Clouds varied, some overhead. F10 > Weather > Diagnostic view: **Temporal history** mostly blue and green with dim green in clear sky; **Cloud coverage** shows mixed hues. Note the F1 frame time |
| C | `bin\sponza_renderer.exe --render-mode pt --vsync 1 --weather partly_cloudy` | Path tracer, 3 min. Same sky checks; cloud shadows on the courtyard; F5 dumps the profile: send the weather zone times |
| D | `... --render-mode pt --vsync 1 --weather golden_hour_cumulonimbus` | Look toward the sun: soft, slanted shafts, no bright vertical columns. **Volumetric light** view shows continuous beams |
| E | `... --render-mode pt --vsync 1 --weather heavy_rain` | No white rings. Ripples in puddles. After 1-2 minutes the arcade floor near the courtyard wets irregularly while deeper parts stay drier. Rivulets on courtyard walls; drips along the eaves. Views: **Rain exposure**, **Surface wetness**, **Water runoff**, **Drips** |
| F | Repeat C with the F10 "Scattering quality" slider at 48 and at 128 | Frame times and look, to choose a default |
| G (later) | Bistro, only after B-F pass and with your explicit go-ahead | |

If a stage misbehaves, the log's `[TRAIL]` lines and the watchdog / GPU-hang lines will say what
the engine was doing; please send them before trying anything else.
