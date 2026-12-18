# Were Engine: Phase 7 report

**Photorealistic atmosphere, volumetric clouds, dynamic weather, hydrology and weather audio**

Date: 2026-11-14 · Hardware: RTX 5060 Ti 8 GB (not exercised) · Build: Visual Studio / CMake / vcpkg, dev and release

## Read this first: what was and was not verified

The brief forbade launching the renderer or running any GPU work while you were away, after a
previous session ended in a monitor signal loss and a shutdown. **Nothing in Phase 7 has run on
the GPU.** What I could verify without it:

| Check | Result |
|---|---|
| Dev and release builds (MSVC /W4, every shader through glslang) | Both clean: no errors, no warnings |
| `--weather-test`: 36 CPU-only checks of the atmosphere, presets, transitions, lightning, hydrology and weather audio (offline mixer, no device) | 36 / 36 pass in both builds |
| `weather_preview`: a CPU port of the sky and cloud shaders, rendered to PNG (`docs/phase7`) | Used to find and fix six real defects and to tune the look against your five photographs |
| GPU passes: frame cost, Vulkan validation, the in-engine look, path tracer integration, raster composite | **Not run**. Runtime tests to run are listed at the end |
| Existing suites (`--self-test`, `--pt-audit`, `--explore-test`, quality benchmark) | **Not run** (GPU). Weather is off by default and the default path tracer variants contain no weather code, but this is unverified |

Everything below marked *implemented* is compiled and, where possible, CPU-tested. *Untested* means
it exists in code that has not executed on the GPU.

## Reference photographs

I loaded and examined all five images in `references for game engine/weather/` (the folder name
differs from the brief's `references/weather/`):

1. **Golden cloud wall** (`7b2bd990…jpg`).
   - A wide mass of cumulonimbus towers with dozens of overlapping rounded lobes.
   - Sun-facing lobes are golden-yellow; undersides and the lower deck are deep blue-grey.
   - Taller towers rise above a darker lower layer; the clear sky above is a saturated blue.
2. **Pink-orange tower** (`9d84b0ba…jpg`).
   - A cauliflower tower with fine billows, lit warm pink-orange from the left.
   - The right side falls into deep purple-blue shadow against a deep blue sky.
   - Strong directional lighting: each lobe is lit on one side and shaded on the other.
3. **Sunlight across a storm cloud** (`d85114e8…jpg`).
   - A large irregular cloud with bright golden highlights on its upper sun-facing parts.
   - Grey-blue body and dark fragments below; torn, soft edges.
4. **Isolated sunset cumulus** (`majestic_by_photowizard…jpg`).
   - A cauliflower silhouette whose sunlit edge glows nearly white-gold.
   - Dark underside and haze; the sky is a blue-grey evening sky.
5. **Sun behind clouds** (`wp5530185.jpg`).
   - A low sun partly hidden by dark backlit clouds.
   - Bright golden rims (forward scattering) and crepuscular rays.
   - A strongly warm, hazy atmosphere.

What they share, and what the implementation reproduces from physics rather than filters:
- Warmth comes from sunlight that has crossed a long air path.
- Shadows are cool because the shaded sides see the blue sky dome.
- The cauliflower structure is multi-scale billowing.
- Contrast between lit and shaded lobes comes from self-shadowing plus forward scattering.
- Blue haze sits between the viewer and distant towers.

`docs/phase7/golden_side.png`, `golden_away_from_sun.png` and `golden_towards_sun.png` are the
CPU-preview results for the showcase preset. They capture the character of references 1, 2, 4
and 5: golden lobed towers, blue-grey shading, a deep blue sky and backlit rims toward the sun.
They are not yet as finely detailed as the photographs; see "Known limitations".

## 1. Features implemented

| Area | Implemented | GPU-verified |
|---|---|---|
| Physically based atmosphere: Rayleigh, Mie, ozone, transmittance LUT, multiple-scattering approximation, aerial perspective, ground fog | Yes | No |
| Sun colour and strength from the atmosphere; sun disc with limb darkening, dimmed by clouds | Yes | No |
| Volumetric clouds: weather map, height profiles, convective towers, anvils, multi-scale erosion, wind drift and shear, evolution | Yes | No (CPU port renders) |
| Cloud lighting: self-shadowing, dual-lobe phase, 4-octave multiple scattering, Beer-Lambert, powder, zenith-sky ambient, lightning | Yes | No (CPU port renders) |
| Temporal accumulation with variance-clipped history, quarter-rate marching, geometry masking | Yes | No |
| Crepuscular rays from a cloud shadow map (in-scattering is shadowed; no screen-space streaks) | Yes | No |
| Cloud shadows on the scene (path tracer) | Yes | No |
| Lighting cube for the path tracer (sky light, reflections, miss shader) | Yes | No |
| Auto exposure (photographer-style metering) | Yes | CPU-tested |
| 10 presets incl. golden-hour cumulonimbus; physically ordered transitions; save/load | Yes | CPU-tested |
| Hydrology: wetting, pooling, runoff, drains, evaporation, roof occlusion, volume conservation | Yes | CPU-tested |
| Wet materials, puddles with ripples, flowing water, wind-driven wall wetting, snow cover (path tracer) | Yes | No |
| Rain streaks (photometric opacity, never blue), roof and scene occlusion, splashes, snow flakes | Yes | No |
| Weather audio: rain beds, shelter, surfaces, drains, runoff, thunder delay and filtering, wind coupling | Yes | Offline mixer CPU-tested |
| Weather developer UI (every control in the brief) | Yes | No (compiles) |
| GPU safety: frame limiter, fence watchdog, bounded shader loops | Yes | No |

## 2. Files changed

**New**

| File | Purpose |
|---|---|
| `src/weather/weather_params.{h,cpp}` | All weather quantities as one interpolatable struct (35 floats), 10 presets, blending, preset files |
| `src/weather/atmosphere_model.{h,cpp}` | CPU atmosphere: transmittance, sun irradiance, sky irradiance, zenith radiance, solar position |
| `src/weather/weather_system.{h,cpp}` | Transitions with physical lags, sun, wind and gusts, cloud drift, lightning, auto exposure, deck transmittance |
| `src/weather/hydrology.{h,cpp}` | Surface water simulation, drains, `HydrologyWorker` thread with lock-protected snapshots |
| `src/weather/weather_test.{h,cpp}` | `--weather-test` (CPU only) |
| `src/renderer/weather_renderer.{h,cpp}` | GPU resources, descriptor set (also path tracer set 4), passes, hydrology upload |
| `src/audio/weather_audio.{h,cpp}` | Weather sound |
| `src/core/application_weather.cpp` | CLI options, per-scene hydrology build, per-frame update, Weather UI tab |
| `shaders/weather_common.glsl` | Uniforms, bindings, atmosphere functions |
| `shaders/clouds.glsl` | Cloud density and lighting |
| `shaders/sky_common.glsl` | Sky integration (air, clouds, air), cloud sun visibility |
| `shaders/weather_surface.glsl` | Hydrology lookups, wetness, puddles, ripples, flow, snow |
| `shaders/weather_lut.comp`, `weather_noise.comp`, `weather_map.comp`, `cloud_shadow.comp` | Transmittance LUT, 3D noise, weather map, cloud shadow map |
| `shaders/sky_render.comp`, `sky_resolve.comp`, `weather_composite.comp` | Camera-view sky / cube faces, temporal resolve, final composite |
| `tools/weather_preview/weather_preview.cpp` | CPU reference renderer (separate executable) |
| `assets/weather_presets/*.txt` (10) | The built-in presets as files |
| `assets/weather_config/README.md` | Drainage file format (no drains invented) |
| `docs/phase7/*.png` (10) | CPU-preview gallery |

**Modified:**
- `CMakeLists.txt`: new sources, shaders, the `_wx` ray generation variants and the `weather_preview` target.
- `src/main.cpp`: options.
- `src/core/application.{h,cpp}`: members, frame hook, settings, frame limiter.
- `src/core/application_explore.cpp`: hydrology lifetime and weather-audio init.
- `src/core/application_ui.cpp`: the Weather tab.
- `src/renderer/renderer.{h,cpp}`:
  - Weather init and resize; prepare and composite recording.
  - Weather sun and exposure.
  - Depth made sampleable; the HDR target is always storage-capable.
  - Fence watchdog and lighting-hash policy.
- `src/renderer/path_tracer.{h,cpp}`: set 4, the weather flag and the weather variant bit.
- `src/renderer/render_settings.h`: `WeatherRenderOptions`, frame pointers.
- `shaders/pathtrace.rgen`, `pathtrace.rmiss`, `pt_common.glsl`.
- `README.md`.

About 6,600 new lines, including the 900-line preview tool.

## 3. Cloud rendering architecture

### Frame structure (all compute)

**Prepare passes**, before path tracing or the raster scene pass:
- Hydrology upload, at most every third frame and only when changed.
- Transmittance LUT (256×64), rebuilt only when turbidity or fog changes.
- Weather map: 1024², a 160 km window snapped to texels so it never swims.
- Cloud shadow map: 512², 40 km, 20 samples along the sun.
- One 256² sky-cube face per frame, blended into its previous content.

**Composite passes**, after the HDR image exists:
- **Sky view:** half resolution, a quarter of its pixels per frame. Pixels whose 4×4 full-res
  footprint is entirely geometry are skipped (most of the screen in Sponza or the Bistro interior).
- **Sky resolve:** direction reprojection with variance clipping in YCoCg; history is shortened
  during lightning.
- **Weather composite:** full-resolution sky and sun disc, aerial perspective on geometry, rain and
  snow, splashes.

### Density

- **Weather map.** Convective cells are a smooth maximum over the 3×3 neighbouring Worley cells,
  each with its own radius and strength; this keeps the field continuous. Cells group into clusters
  that raise towers much more than they fill the gaps between them, producing walls of towers of
  different heights, anvils where towers reach the top, and stratiform fields for low cloud types.
  The showcase preset can clear the air within N km of the observer; this is a composition control,
  documented as such.
- **Height profile.** A sharp flat base (the condensation level), a full body and a rounded top.
  Stratiform decks occupy the lower third of the layer.
- **Shape.** 128³ noise: Perlin-Worley plus three Worley octaves. **Every channel is standardised
  to mean 0.5, σ 0.2** using measured statistics of the generator. The classic folded Perlin-Worley
  sat between 0.9 and 1.0 for 97% of samples, which made every tower a smooth extruded cylinder;
  the CPU preview exposed this.
- **Detail.** 32³ Worley, wispy at the base and inverted (billowy) higher up. The fill factor rises
  from cumulus (0.56) to cumulonimbus cores (0.74) to near-solid decks at overcast (0.9).

### March

- **Steps follow distance:** 40 m near, plus 0.25% of the distance, rather than the length of the
  layer crossing. Billows are 100–500 m at any view angle.
- **Empty space** is crossed in 4× steps without detail noise.
- **Every loop is bounded:** 4× the step budget in the view pass.
- **Livelock fix:** a coarse probe that finds cloud steps back and must take more fine steps than it
  stepped back before going coarse again. The first version could livelock; the CPU preview showed it.

## 4. Atmospheric lighting

- **Constants** are Bruneton / Hillaire values for 680, 550 and 440 nm. Turbidity scales the
  aerosols, and ground fog is a grey exponential layer.
- **Shared model:** the CPU computes the same transmittance for the sun at the ground and at 3 km,
  and the GPU uses it per sample from the LUT. At the showcase sun (3°) the light reaching 2.5 km is
  (1, 0.50, 0.18) and at 8 km (1, 0.64, 0.43). Lower cloud parts turn orange first and the tops stay
  golden, so clouds do not all turn orange at once.
- **Cloud lighting:**
  - Sun term: air transmittance at the sample × a cone march toward the sun (6 segments, 3.2 km) ×
    a dual-lobe Henyey-Greenstein phase (forward 0.82, back −0.2).
  - Multiple scattering: 4 octaves with a = 0.6, b = 0.4, c = 0.5. With 3 octaves at 0.5, cloud
    interiors were nearly black.
  - Ambient from above: the zenith sky radiance (×1.6 for the dome), blended toward the deck's
    transmitted light under overcast. This is what gives shaded flanks their blue-grey; the
    hemispherical average is warm-grey at golden hour.
  - Ambient from below: the ground, at albedo 0.15.
- **Crepuscular rays:** air samples below the deck read the cloud shadow map, so the haze is sunlit
  only where gaps let sunlight through. The map fades into its average over its outer quarter; a hard
  edge drew false shafts.
- **Light under a deck:** two-stream diffuse transmittance T = 1 / (1 + 0.75 τ (1 − g)), about 0.35
  under a stratus deck and about 1% under a cumulonimbus. It drives the light reaching the ground,
  the haze and the exposure. Multiple-scattered sunlight in the air is shadowed by the deck as well.
- **Auto exposure:** keyed 92% on the sunlit clouds and 8% on horizontal illuminance, with 25%
  compensation. At noon this gives about 0 EV, golden hour about +0.8 EV, overcast about +0.75 EV
  and a thunderstorm about +1.8 EV. A horizontal meter had pushed golden hour to +3 EV, bleaching the
  lit clouds in the tone curve's shoulder and turning the sky white.
- **HDRI:** preserved. Weather is off by default; with weather on, the HDR maps still provide the
  rasterizer's ambient light.

## 5. Rain and water simulation

**Grid.** The grid stores the top-most surface rain can reach under each cell: one downward ray per
cell against the collision world, up to 384², with cells of at least 0.2 m. This gives rain occlusion
for free: a surface well below its cell's top height is under a roof and stays dry. The same test
stops falling streaks under roofs.

**Per fixed 0.5 s step** of simulated time (hydrology time scale 30× by default, adjustable):
1. **Rain** adds depth = rate (mm/h) × dt.
2. **Wetting:** porous surfaces absorb the first 0.4 mm (wetness 0 → 1) before water stands.
3. **Routing:** water flows to lower neighbours by water-surface difference (terrain + micro-relief
   + water). The scheme is stable, limited so no cell gives more than it holds, faster on slopes,
   and leaves a 0.05 mm surface-tension film in place. The micro-relief (6–28 mm of deterministic
   noise) is why puddles form in irregular patches.
4. **Drains** take water up to their capacity.
5. **Evaporation:** sun, wind and a base rate; standing water first, then the surface dries.

Snow accumulates and melts into the water budget.

**Measured (CPU test):**
- 10 simulated minutes of 20 mm/h on a 40 × 40 m plaza (160² cells) took 0.65 s of CPU.
- The 6 cm basin holds 37 mm while the open slope holds 0.43 mm; the drain takes 0.27 m³.
- Water balance: 5.33 m³ rained = standing + drained + evaporated + absorbed, with 0.000 m³
  unaccounted.
- One simulated hour of sun reduced the puddle area from 0.31 to 0.13.
- In the engine the simulation runs on a worker thread and costs no render-thread time.

**Rendering (path tracer, at every path vertex, so reflections of wet surfaces are wet too):**
- Porous materials darken (to 0.42× at full porosity) and get only slightly glossier.
- Non-porous materials keep their albedo and get a smooth film.
- Puddles have irregular edges and become smooth water (roughness 0.015) over darkened submerged
  material.
- Raindrop impacts add ring ripples (3.5 cm wavelength expanding at 0.25 m/s, decaying in about
  0.7 s, two offset layers).
- Flowing water adds ripples scrolling along the runoff direction.
- Walls facing into the wind get rain streaks.
- Snow covers up-facing surfaces.
- Reflections are real path-traced reflections; there are no decals.

**Rain streaks (both renderers).** Drops are transparent lenses showing the sky (Garg & Nayar), so
they are about as bright as the average sky radiance, plus a forward-scattered sun glint. They are
never blue.
- Drop sizes are 0.7–3.5 mm with terminal velocities from Atlas et al. (1973).
- Slant follows the wind. Opacity = diameter / pixel footprint × diameter / streak length, with
  exposure 1/50 s.
- That physical opacity is almost invisible on screen, so a **visibility factor of 4 is applied by
  default and labelled as a boost** (1 = strictly photometric, slider in the UI).
- Splashes are crowns on exposed up-facing ground; snow flakes are opaque, diffuse and wobble.

## 6. Drainage system

- **File format:** `assets/weather_config/<scene>_drains.txt`, kinds `street_drain`, `gutter`,
  `downspout`, `channel` and `sewer_inlet`, with position, catchment radius and capacity in l/s.
  The README in that folder documents it.
- **No drains were authored for the bundled scenes**, as the brief requires: none of the models
  contain drain geometry, and measured positions would be needed.
- **Without drains,** water still flows downhill, pools in depressions, leaves the modelled surface
  through holes and edges, and evaporates.
- **Drain inflow** is simulated per drain and drives positional audio.

## 7. Audio system and missing assets

**Found and used** (`assets/audio/ambience/rain`, classified by file name):

| Recording | Category | Processing |
|---|---|---|
| `700358 rain-and-thunder-ambience.flac` | Rain bed | Loop 16.1–48.0 s, chosen between thunder claps |
| `877125 ambience_rain_thunder.wav` | Rain bed (second, decorrelated) | Loop 5.8–65.8 s |
| `652690 thunder-strike.ogg` | Nearby thunder | Normalised |
| `238806 thunder8.wav`, `744722 thunder-07.wav` | Distant thunder | Normalised |
| `571551 water-flowing-from-a-pipe-into-the-sewer.mp3` | Gutter / downspout flow | Dynamics flattened (no transient-free stretch of 10 s) |
| `water-in-sewer-6.wav` | Underground drainage | Loop |
| `wind/` (existing) | Wind | The existing wind model, now driven by the weather's wind speed, direction and gustiness |

**Behaviour:**
- Rain level grows with log(rate) and drifts slowly (±1.5 dB).
- Rain is open-air under open sky; under cover, a 1.1 kHz low-passed sheltered layer takes over.
  This uses the existing sky-openness probe, and is tested both ways.
- Thunder is delayed by distance / 343 m/s (tested: 2.92 s for 1 km), attenuated, and low-passed
  from 16 kHz down to 180 Hz with distance. It is panned to the strike, with random sample and pitch
  and no immediate repeats.
- The four nearest drains with inflow play positional flow plus a low-passed underground layer.
  Moving runoff near the listener adds a flow layer.
- Birds fall silent and the park ambience is masked in rain. The user's levels are restored when
  weather turns off.

**Missing recordings.** These categories are silent until recordings are supplied in
`assets/audio/weather/<category>/`; the UI lists them.

| Category | Folder name |
|---|---|
| Light rain | `rain_light` |
| Rain on concrete | `rain_concrete` |
| Rain on metal | `rain_metal` |
| Rain on glass | `rain_glass` |
| Rain on rooftops | `rain_roof` |
| Rain into puddles | `rain_puddle` |
| Wind gusts | `wind_gust` |
| Water entering storm drains | `storm_drain` |

Stand-ins, stated in the UI:
- **Light rain** uses a 700 Hz high-passed copy of the heavy bed.
- **Rain on rooftops** uses the second bed, low-passed.

Whether any of this sounds natural can only be judged by listening; the tests measure signal
levels and logic.

## 8. Weather UI controls

The **Weather** tab of the developer UI (F10) contains:

- **Presets:** enable weather; choose a preset; transition, apply instantly, or jump to the golden-hour showcase; transition progress; transition duration.
- **Sun and time:** time of day or manual elevation / azimuth; latitude; sun-path rotation; time flow; freeze.
- **Clouds:** type, coverage, density, base, top, convective development, erosion, anvil, cell size, cirrus.
- **Quality:** scattering quality (view steps), light steps, cube steps, quarter-rate sky.
- **Wind:** speed, direction, gustiness.
- **Rain and surfaces:** rain intensity, snow, wetness override, puddle accumulation, drainage intensity, hydrology time scale.
- **Precipitation:** streak / splash toggle, wet-material toggle, streak visibility, camera exposure time; "Dry everything".
- **Hydrology statistics:** grid size, wet %, puddle %, max depth, volumes, drain flow, step time.
- **Atmosphere:** turbidity, fog density, fog height, sun intensity, auto exposure, exposure compensation.
- **Storm:** lightning frequency; "Lightning now"; "Close strike".
- **Audio:** weather audio volume; live gains; recordings list and missing categories.
- **Saved presets:** name and save; load from `assets/weather_presets`.
- **GPU memory** used by the weather.

All edits apply at runtime. Settings persist through `sponza_settings.ini` as `weather.*`.

## 9. Performance changes

- **Weather off** (the default): no weather GPU work; `recordPrepare` returns early. The path tracer
  without weather uses variants that do not contain the weather code. Phase 6 measured a 2.8 ms
  register-pressure cost from dormant branches, so weather is a compile-time variant (`_wx`), making
  96 ray generation shaders. The rest of the cost is one extra bound descriptor set and a hydrology
  thread idling on a condition variable.
- **Weather on:** the costs below are estimates, not measurements. Scaling the CPU preview's
  throughput suggests the sky view could cost roughly 10 ms at full rate with mostly sky on screen.
  Quarter-rate marching (on by default) and geometry masking were added for this, and should bring it
  to about 2–4 ms in sky-heavy views and much less indoors.

  | Pass | Estimated cost |
  |---|---|
  | Weather map | ~0.3 ms |
  | Cloud shadow map | ~0.5 ms |
  | Cube face (one per frame) | ~1 ms |
  | Composite | ~1 ms |

  Measure with the GPU profiler zones `Weather Prepare`, `Sky View`, `Sky Resolve` and
  `Weather Composite Pass`.
- **VRAM:** about 45 MB at 1080p:
  - Weather map 8 MB, shape noise 8 MB, sky views 12 MB, scene distances 8 MB.
  - Cube 3 MB, hydrology up to 7 MB with staging.
- **Path tracer with weather:** one extra shadow-map fetch per sun sample. Wet-surface shading costs
  a few hydrology fetches per vertex, plus ripple evaluation (18 small iterations) on puddle pixels
  only.
- **History:** the denoisers keep their history through gradual weather change: moving cloud
  shadows, drying and ripples. Only jumps reset it: a preset switch or a large edit. Reference
  accumulation resets on any weather change; freeze the weather for converged references.

## 10. GPU stability findings (software audit)

**Possible software contributors found, and mitigations:**
1. **Uncapped frame rate without vsync.** Several test modes turn vsync off and present in immediate
   mode, so the GPU runs flat out at hundreds of fps with large, fast power swings. On a marginal
   power supply or a poorly seated 12V-2x6 connector, that load pattern can trip protection.
   *Mitigation:* a CPU frame limiter at 240 fps by default when vsync is off. It is off for
   benchmark, self-test, measurement and quality runs so their numbers stay comparable. Use
   `--fps-cap 60` for safer testing.
2. **Long single dispatches.** Reference accumulation can trace up to 64 samples per pixel in one
   `vkCmdTraceRaysKHR`, and the quality benchmark uses 16 spp per frame. Approaching the Windows GPU
   timeout (TDR, 2 s) resets the driver and blanks the display briefly. *Not changed:* splitting
   dispatches is listed under remaining work; avoid very high samples-per-frame settings until then.
3. **Infinite fence waits.** A hung GPU froze the application forever (`UINT64_MAX` waits).
   *Mitigation:* a watchdog that waits in 2 s slices, logs, and after 20 s reports a GPU hang and
   exits.
4. **New shader loops** are all bounded. The cloud march, light march, noise, ripple and
   precipitation loops have fixed or capped iteration counts, so the weather passes cannot hang the
   GPU however the parameters are set.

**Conclusion, stated plainly.** A software hang or GPU timeout normally gives a black screen,
a driver reset or an application freeze. It does not normally cut system power. **A monitor
signal loss followed by a full shutdown points to hardware protection rather than an engine bug.**
That means the power supply's over-current or over-power protection, triggered by GPU transients,
or a thermal shutdown, or a connector fault.
- RTX 50-series cards are known for large millisecond-scale transients.
- This machine runs Windows build 10.0.26300, an Insider-channel build, so driver and OS
  instability is also plausible.
- **Stability has not been verified;** that needs runtime evidence.

Suggested checks:
- Event Viewer: Kernel-Power 41, plus any WHEA or LiveKernelEvent entries around the time.
- Power supply rating against the RTX 5060 Ti's transient behaviour.
- Connector seating.
- GPU temperatures under load.
- Whether the shutdown happened in an uncapped (vsync-off) mode.

## 11. Compilation and validation results

| Check | Result |
|---|---|
| `build.bat dev` | Exit 0; no errors or warnings (MSVC /W4 /permissive-) |
| `build.bat release` | Exit 0; no errors or warnings |
| Shaders | All new compute shaders and all 96 ray generation variants compile with glslang (`--target-env vulkan1.3`); `pathtrace.rmiss` with the weather set |
| `--weather-test`, dev and release | **36 / 36 pass**, about 5 s, CPU only |

The 36 checks cover:
- **Atmosphere:** midday sun brightness, sunset reddening, no sun below the horizon, turbidity, blue sky, altitude whitening, sun path.
- **Presets:** file names, the golden preset, blending, angles across 360°, file round trip.
- **Transitions:** clouds before rain, completion, wind drift, exposure behaviour, lightning rate.
- **Hydrology:** wetting, depression pooling, roof shelter, drains, volume conservation, flow, drying, texel validity.
- **Audio:** decoding, classification, thunder scheduling and delay, bus signal, shelter both ways.

**Defects found and fixed with the CPU preview before any GPU run:**
1. Shape noise saturated: towers were smooth extrusions. Fixed by standardised channels.
2. The coarse/fine march could livelock and render no clouds. Fixed.
3. Coverage saturation and hard Worley seams in the weather map. Fixed with a smooth cell maximum.
4. Exposure blew golden hour to white. Fixed with photographer-style metering.
5. The hemispherical ambient made shadows brown. Fixed with zenith sky ambient.
6. The shadow-map edge drew false light shafts. Fixed with an edge fade.

Also fixed: overcast decks had holes and storms were lit too brightly (deck transmittance, shadowed
air multiple scattering).

## 12. Known limitations

**Not verified on the GPU at all:** performance, validation cleanliness, temporal stability, the
look in the engine (the CPU preview has no TAA, no half-resolution upsampling, and no scene), the
interaction with DLSS-RR, and the rain composite's appearance.

**Rendering:**
- **Rasterizer:** sky, clouds, weather sun, aerial perspective and precipitation, but no cloud
  shadows, no wet materials, and ambient light from the HDR maps, which do not match the weather
  sky. The path tracer is the full-fidelity mode.
- **Detail versus the photographs:** the towers are convincingly shaped and lit in the CPU preview,
  but the finest billows are softer than in the references (noise resolution 128³ / 32³, step
  sizes). Thunderstorm skies carry a slightly warm cast, and clear sunsets look a little pale.
- **Clouds are a single layer** between base and top, plus cirrus as a textured shell. There are no
  separate stratocumulus-under-cumulonimbus layers, and no flying through clouds with full quality
  (the camera is assumed below the deck).
- **Clouds fade out** beyond about 65 km (the weather-map window), so the band within about 1° of
  the horizon is haze rather than distant towers.
- **Fog and god rays** in the composite use the cloud shadow map and a roof test. They are not
  shadowed by scene geometry: no volumetric shafts through windows.

**Precipitation, water and drainage:**
- Precipitation is screen-space layers on cylinders around the camera. The drops do not parallax
  with camera translation, and the streak visibility boost is artistic.
- Splashes and puddle ripples are procedural. They are not tied to individual simulated drops.
- Hydrology resolution is 0.2–0.5 m: sub-cell puddle shapes are procedural noise.
- Rain falls straight down onto the grid: no wind-blown rain under roof edges.
- No drains are authored for the bundled scenes.

**Audio:**
- Several recordings are missing (section 7).
- No reverb.
- Thunder is placed by direction only.

## 13. Required runtime tests (for you, with the GPU)

Run these in order of increasing load. Use vsync on (the default), keep the window windowed,
watch temperatures and stop at anything unusual.

1. **CPU check.** `bin\sponza_renderer.exe --weather-test` should print `36 passed, 0 failed`.
2. **Raster smoke test:** `--weather golden_hour_cumulonimbus` (Sponza, rasterizer).
   - The log should show "Weather renderer ready".
   - There should be no Vulkan validation errors; dev builds enable validation.
   - Look for sky, clouds and sun colour.
3. **Path tracer:** `--render-mode pt --weather golden_hour_cumulonimbus` on Bistro Exterior.
   - Compare with `docs/phase7/golden_*.png`.
   - Check the GPU profiler zones (F10 → Profiling) for the weather passes.
4. **Rain:** `--render-mode pt --weather heavy_rain` on Bistro Exterior.
   - Wait 1–2 minutes; wetting and puddles develop at 30× time.
   - Then switch to Clear and watch the scene dry.
   - Check that streaks are occluded under the awnings and that splashes appear.
5. **Transitions and UI:** cycle every preset with "Transition"; try the time flow; save and load a preset.
6. **Audio:** rain level outdoors versus under an awning; thunder delay after lightning; listen for audible loops.
7. **Regression suites, weather off:**
   - `--self-test`, `--pt-audit`, `--explore-test`.
   - The Phase 6 quality benchmark: results should match Phase 6 within noise.
8. **Validation:** a validation-layer run with weather on in both renderers. Watch especially for
   descriptor image-layout messages (the depth and HDR layout transitions are new).
9. **Stability:** 10 minutes of weather on in path-traced mode with vsync on, then with `--vsync 0`
   (240 fps cap).

## 14. Remaining work

- **Run section 13,** then tune the GPU costs: step counts, the cube refresh rate, and
  quarter-rate behaviour on fast turns.
- **Rasterizer parity:** cloud shadows and wet materials in the raster shaders; regenerating the
  raster's irradiance maps from the weather cube.
- **Dispatch splitting** for high samples-per-frame reference accumulation (TDR safety).
- **Cloud detail:** higher-resolution detail noise, curl-noise distortion, a second cloud layer,
  and flight through clouds.
- **Precipitation:** a world-anchored drop field (parallax), wind-blown rain under overhangs, and
  rain on glass.
- **Content:** measured drain points for the Bistro scenes, and the missing recordings (section 7).
- **Volumetric god rays** shadowed by scene geometry (ray-queried froxels).
