# Weather lighting overhaul (2026-11-23)

Goal: the sun, the sky, the clouds, precipitation and the scene are lit as **one** physical system.
No weather prescribes a colour or a brightness factor. Trigger: a heavy-rain run at 6 am (your log
of 05:57 today) showed golden, sunlit cloud bases through a closed storm deck.

**Testing scope.** I verified everything below on the CPU: `--weather-test`, and `weather_preview`,
the CPU port of the sky and cloud shaders. On the GPU I ran the **raster** renderer only, as you
allowed: `--no-ray-tracing --render-mode raster`. **The path tracer was not run.** Its weather
shaders compile and use the same functions (cloud shadow map, sky cube), but no path-traced image
of this work exists yet.

## 1. Root causes of the "golden storm at dawn"

I reproduced all of these in `weather_preview` (`docs/weather_lighting/preview_2_*.png`, left
column):

1. **Truncated sun paths.**
   - Cloud lighting marched only ~3-11 km towards the sun (6-8 doubling cone steps).
   - The cloud shadow map stopped after 30 km, and treated a sun below ~3 deg as 3 deg high.
   - At 6 am the sun's path through a storm deck is 100-200 km long. Any gap in the first few km
     lit the cloud bases and the ground with full orange sunlight.
2. **Haze heuristics.** `airInscatter` added multiple-scattered sunlight as `sun x 0.4 / 4 pi x
   max(0.1, visibility)`: at least 10 % of the low sun's orange light, under any deck, in all
   directions. That was the uniform yellow band along the whole horizon. The regional sun
   visibility had a floor of 0.15 under full overcast (`1 - 0.85 x overcast`).
3. **Clear horizon band.** The explicit clouds ended at the weather map window (~65-70 km). Below
   ~0.5 deg elevation, every deck had a clear strip of sky, sunlit at dawn, with the sun disc
   visible under the deck.
4. **Thin "storm" clouds.** The heavy-rain preset (coverage 1, layer 0.6-5 km) produced a ~0.7 km
   stratocumulus sheet of mean optical depth ~8 (measured). That lets about half the daylight
   through, a bright overcast rather than a rain deck.
5. **Rain as grey fog.** The precipitation presets carried a large `fog_density` instead of the
   rain's own extinction.
6. **Rasterizer ignored the weather's light.** It used the weather's sun without cloud shadows,
   and the HDR environment's sky light and reflections under any weather.

## 2. What was implemented

| Area | Change | Files |
|---|---|---|
| Shared extinction | `airAt()` = molecules + aerosols + ozone + mist + **falling rain / snow** (below the cloud base, grey, forward-peaked phase g 0.86 / 0.78). Rain from geometric optics over the Marshall-Palmer distribution: sigma = pi N0 / Lambda^3 (0.56 / 2.09 / 3.42 per km at 2 / 16 / 35 mm/h). Snow from Gunn-Marshall with aggregate cross sections (~4 per km at intensity 0.7). The transmittance LUT (rebuilt when rain changes) and the CPU sun use the same media. | `weather_common.glsl`, `atmosphere_model.*`, `weather_lut.comp` (via `airAt`), `weather_renderer.cpp` |
| Higher-order haze scattering | Replaced the sun x 0.4 term by single scattering of the **measured** 4-pi-average sky radiance (isotropic approximation). The haze under a deck is lit by the deck itself. | `weather_common.glsl` (`airInscatter`) |
| Cloud layer statistics | New pass `cloud_layer.comp`. It measures, per altitude (32 bins), the cloud fraction, mean cloud chord and in-cloud extinction of the **actual** density field. 64 lines x 96 samples per bin, on the sun side of the camera, refreshed every second frame and blended. From these it computes the **statistical beam transmittance** from each altitude out of the layer (binary Markov mixture of cloud and gaps, closed-form 2x2 matrix exponential, 48 segments up to 400 km). It also gives the mean optical depth above and below each altitude. | `cloud_layer.comp`, `cloud_optics.*` (CPU twin) |
| Sun through clouds | Cone march (near) x far-field transmittance from where it ends (all octaves). Cloud shadow map: true path geometry at any sun elevation, explicit for <= 30 km plus the statistical rest. Regional sun visibility = far field at the base (no floor). | `clouds.glsl`, `cloud_shadow.comp`, `sky_common.glsl` |
| Diffuse light in clouds | Two-stream: sky + scattered sunlight from the layer top, through tau above, T = 1 / (1 + 3/4 (1 - g) tau). Eddington escape function for the beam's diffuse part. Ground bounce through tau below. 3D escape factor width / (width + height) for finite clouds. Replaces the zenith-sky "ambientTop" and the 0.35..1 base darkening heuristic. | `clouds.glsl` (`cloudAmbient`) |
| Deep decks | Where the cover closes (local cover 0.85..1, coverage 0.75..1), stratiform columns fill the layer and convective ones sit on a deck filling half of it. Heavy rain: mean tau ~54 (was ~8). Partly cloudy and the cumulus presets are unchanged. | `weather_map.comp` |
| Horizon | The view ray's layer crossing beyond the explicit march is integrated statistically: mean extinction per altitude, mean cloud radiance from the far-field sunlight + diffuse light. | `sky_common.glsl` (`integrateCloudFarField`) |
| Measured sky light | New pass `sky_lighting.comp`: order-2 SH of the sky cube (4096 samples of mip 2) gives the irradiance on an up-facing surface, the 4 pi average radiance and CPU feedback. Used by the haze, the cloud ground bounce, the ground in the cube, rain / snow / drip lighting and the rasterizer. Copied to a per-slot readback buffer and read after the slot's fence; `WeatherSystem::setGpuLighting` replaces the CPU estimates with it. | `sky_lighting.comp`, `weather_renderer.*`, `weather_system.*`, `application_weather.cpp` |
| Sky cube mip chain | Box-filtered blit chain (9 mips) every frame, for rough reflections. | `weather_renderer.cpp` |
| Rasterizer | New `mesh_pbr*_wx.frag` variants (weather set bound as set 3, `m_weatherPipelineLayout`). Sun x cloud transmittance at the point, SH sky light, reflections from the cube mips, wet surfaces (`applyWeatherSurface`), a coarse sky-visibility estimate from the hydrology roof test. | `mesh_pbr.frag`, `renderer.*`, `CMakeLists.txt` |
| Scene lights under weather | Lights without an authored intensity (all Sponza lanterns) use a photometric default of 0.009 units/sr (a 600 lm lantern) while weather is on. The non-weather default of 6 is ~32,000 cd per lantern in the weather's absolute units, and outshone daylight under a storm deck. Slider: F10 > Weather > Scene lanterns. Saved as `weather.lantern_intensity`. | `render_settings.h`, `renderer.cpp`, `application*.cpp` |
| CPU model | Precipitation in the sun's beam. Layer estimate (cover, chord, tau) + Markov gap probability + two-stream diffuse light as the prior before the first GPU readback. Sky irradiance at the layer top. Removed the hard metering switch at -1 deg. | `weather_system.*`, `cloud_optics.*`, `atmosphere_model.*` |
| Exposure | `exposure_adaptation` (new parameter, default 0.35): the share of the log-illuminance change that auto exposure compensates. The meter keys on sunlit surfaces the camera can see, using the sunlight that actually arrives there, or on the deck's radiance under overcast. Floor lowered to 0.002. Exposure stays an artistic control and never replaces lighting. | `weather_params.*`, `weather_system.cpp` |
| Presets | Rain / snow presets: fog is now mist only (heavy rain 0.25 -> 0.08 /km, thunderstorm 0.35 -> 0.1, light rain 0.08 -> 0.05, snow 0.5 -> 0.1). The precipitation provides its own extinction. Golden-hour preset: its clear-air composition control now also clears the half of the sky towards the low sun, as in the reference photographs. | `weather_params.cpp`, `weather_map.comp` |
| Raster sky visibility | Coarse estimate from the hydrology roof test (5 taps, floor 0.25) so arcades are not lit by the full sky dome | `mesh_pbr.frag` |
| Validation tooling | F10 > Weather > **Lighting diagnostics**: solar elevation, direct sun, cloud beam transmittance (here / region), cloud optical depth and cover, diffuse transmittance, diffuse sky light vs clear sky, ground illuminance, extinction and visibility, rainfall, exposure. The same values go to the log every 10 s. Diagnostic views `sun_transmittance`, `extinction`, `cloud_depth`. `weather_preview` mirrors everything and prints `DIAG` / `HDR` lines; new flags `--sun-elevation --sun-azimuth --rain --coverage --flat-ground`, `WEATHER_PROFILE=1`. 14 new `--weather-test` checks (58 total). | `application_weather.cpp`, `weather_composite.comp`, `render_settings.h`, `weather_test.cpp`, `tools/weather_preview` |
| Synchronisation fix | Weather barriers named the ray tracing shader stage even without the ray tracing pipeline feature (VUID-VkMemoryBarrier2-*StageMask-07946, 20 errors per run with `--no-ray-tracing`). This predates this work: weather had never run with `--no-ray-tracing` under validation. The stage is now included only when ray tracing is enabled. | `weather_renderer.cpp` |

## 3. How weather now affects sunlight and sky radiance

- **Direct sun on a surface** = solar constant x air transmittance (LUT: Rayleigh, Mie, ozone,
  mist, rain column) x cloud transmittance at that point (shadow map: explicit near, statistical
  far) x cos. A storm deck at any sun elevation gives ~0. Broken clouds give local sunlit patches
  that move with the clouds. A low sun is long-path reddened, and blocked when the field towards
  it is cloudy.
- **Sky radiance** = clear-air single scattering + the clouds along the view ray (each lit by its
  own sun transmittance and diffuse light) + higher orders from the measured sky. Clouds occlude
  and modify the sky. The clear-air solution itself is unchanged: same constants, same LUT.
- **Diffuse light** reaching the ground and the scene is measured from the rendered sky. Under a
  deck it is the deck's radiance, which follows from the two-stream transmittance of its optical
  depth.
- **Precipitation** adds extinction and grey forward scattering to the same air medium. Distant
  contrast falls as exp(-sigma d): heavy rain gives transmittance 0.58 / 0.33 / 0.11 / 0.012 at
  0.25 / 0.5 / 1 / 2 km.
- **Transitions:** every input is a blended weather parameter. The statistics and the sky light
  are temporally blended on the GPU, and exposure adapts at 0.8 / s. Sweeps show no steps (§6).

## 4. Performance

Measured on the RTX 5060 Ti, raster, 1280 x 720, Sponza:
- **Weather Prepare** (all prepare passes): ~1.07 ms average with statistics every frame. Your log
  from 05:57 showed ~0.5 ms for the old prepare. The individual zones of the compute passes are
  not trustworthy (work is attributed to the zone where the next barrier waits).
- Refreshing the cloud statistics every second frame changed the prepare time from 1.04 to 1.01 ms
  (heavy rain), so the statistics pass is cheap. The extra ~0.5 ms with clouds comes from the
  richer per-sample cloud lighting in the sky cube face (far-field and diffuse lookups,
  statistical horizon segment). Clear sky: prepare 0.52 ms.
- Whole raster frame at 1280 x 720 with weather: 3.5-4.7 ms GPU (clear noon 3.5, heavy rain
  courtyard 4.6, partly cloudy sunset 3.8). Weather Composite 0.3-1.4 ms depending on how much
  cloud is in view. The cost to the path tracer was not measured: it adds one profile fetch per
  cloud shadow lookup.
- Sky lighting is a single 256-thread workgroup. The mip chain is ~0.03 ms.
- New memory: a 32 x 2 RGBA32F profile, a 192-byte SSBO, 2 x 192-byte readback buffers, and sky
  cube mips (+33 % of 3 MiB ~ 1 MiB). No per-frame allocations.
- Per cloud sample, the march adds 2-3 lookups into a 64-texel texture and some ALU. The
  rasterizer's weather variant adds 5 hydrology fetches and an SH evaluation per fragment.

## 5. Remaining approximations and limitations

- **Path tracer not run** (by your instruction). Its `_wx` variants compile with the new shared
  functions. Its cloud shadows and sky light now include all of the above, but there are no
  images or timings. The SPIR-V hash changed, so the rt_compile_guard will re-probe.
- The far field assumes the cloud statistics measured within ~74 km on the sun side hold along the
  whole path (horizontal homogeneity), and a Markov (exponential-chord) cloud geometry. Diffuse
  light uses the area-mean optical depth (or the sample's own column, whichever is larger), not
  real 3D radiative transfer. The 3D escape factor is a geometric estimate.
- Higher scattering orders in the haze use one isotropic average radiance at the camera (no
  altitude or angular dependence), one frame behind the sky cube (a closed loop that converges
  within a few frames).
- Rain evaporation below the base is ignored. Snow cross sections use a fixed aggregate factor.
  Drops in the near field (streaks within ~14 m) overlap the volumetric rain by < 3 % extinction.
- Raster: SH sky light without real occlusion; the hydrology roof test only approximates sky
  visibility. Reflections are box-filtered mips, not a GGX prefilter. No sky occlusion for
  reflections indoors.
- No moon, stars or night sky: night scenes stay black apart from scene lights. With physically
  calibrated lanterns (weather on), night is very dark; raise *Scene lanterns* or *Exposure
  adaptation* if wanted.
- Overcast at noon renders near white: the deck is ~1.4x the clear sky's mean radiance, as it
  physically is, and sits in the ACES shoulder. It has structure in HDR (p95/p05 2.2), but little
  survives tone mapping.
- Storm decks look uniform: tau 50-160 and 2-3.4 /km of rain extinction hide base structure.
  Lightning (not in the preview) is their main variation.
- The golden-hour showcase now depends on its composition control clearing the sun side. In a
  homogeneous cumulonimbus field, the far field correctly blocks a 3 deg sun from the towers.

## 6. Validation results

### CPU: `--weather-test`

58 / 58 passed. New checks:
- Rain and snow extinction values.
- Markov limits, and the closed form against direct integration (0.04408 vs 0.04408).
- Two-stream behaviour.
- Storm darkness at noon, 6 am and near sunset.
- Rain visibility.
- Exposure: opens for rain, but the rendered ground stays at 0.22x of clear.
- GPU feedback overrides the estimates.
- Continuity: largest step 0.23 stops for 0.1 deg of sun elevation from -6 to +10 deg (clear and
  heavy rain); 0.02 stops for 0.01 of coverage.

### CPU: `weather_preview` scenarios

Before = the build from the start of this session, after = this build.
Images: `docs/weather_lighting/preview_*.png` (left before, right after); `DIAG` / `HDR` text in
`docs/weather_lighting/preview_after/`. Values are the GPU-equivalent model on the CPU (ground =
total horizontal illuminance in renderer units; clear noon = 15.3).

| # | Scenario | Sun | Beam T (here / region) | Cloud tau | Ground E (% of clear noon) | Sky HDR mean | Exposure | Result |
|---|---|---|---|---|---|---|---|---|
| 1 | Clear midday | 45 deg | 1 / 1 | 0 | 15.3 (100 %) | 0.73 | -0.03 EV | Blue sky essentially unchanged, sunlit ground |
| 2 | Clear sunrise | 2.7 deg | 1 / 1 | 0 | 0.61 (4 %) | 3.0 (sun in view) | +0.57 | Warm glow around the sun. The old uniform yellow band all round the horizon is gone; it was an artefact. |
| 3 | Partly cloudy sunset | 3.2 deg | 0.02 / 0.02 | 1.5 | 0.38 (2.5 %) | 0.21 | +0.77 | Cloud tops facing the sun warm, the rest lavender-grey in sky light. Before: every cloud and the horizon golden. |
| 4 | Overcast midday | 45 deg | 0 / 0.08 | 11.2 | 2.49 (16 %) | 0.86 | +0.91 | Bright, nearly white deck. Ground at 16 % of clear (real overcast: 10-30 %). |
| 5 | Heavy rain, 6 am | 0 deg | 0 / 0 | 54 | 0.0030 (0.02 %) | 0.0006 | +4.30 | Dim blue-grey deck. No sun, no golden bases, no clear horizon. Visibility 1.8 km. Before: orange-lit bases, holes in the deck, sun disc under the deck. |
| 6 | Heavy rain, noon | 45 deg | 0 / 0.0007 | 51 | 0.25 (1.6 %) | 0.049 | +2.08 | Grey, diffuse, horizon lost in the rain (real: 1-5 klux = 1-5 %) |
| 7 | Thunderstorm near sunset | 4.2 deg | 0 / 0 | 161 | 0.0004 | 0.0001 | +4.28 | Night-dark and uniform. Before: golden-lit cloud field. |
| 8 | Twilight, dense cloud | -4.2 deg | - | 11 | 0.0012 | 0.0003 | +4.62 | Dark purple-grey from the twilight sky above the deck. Before: pink-lit patches that a sun at -4 deg cannot reach. |
| r | Golden-hour showcase | 3 deg | 1 / 1 | 0 (sun side) | 0.65 | 0.24 | +0.54 | Golden tower faces kept (composition control) |
| r | Partly cloudy afternoon | 38 deg | 1 / 0.57 | 1.3 | 15.1 | 1.31 | +0.19 | Bright cumulus, softer bases than before (ground bounce now counted) |

The preview iterates the closed sky-light loop to convergence (< 1 % change; rain needs ~10
iterations because the optically thick rain is lit by the sky it is part of). Converged, it agrees
with the GPU measurement: heavy rain at noon gives sky light 0.246 (CPU) vs 0.252 (GPU), and
optical depths 51.3 / 53.6 / 161 vs 51.4 / 53.4 / 158.8. The first un-converged preview runs
overestimated cloudy sky light by up to 1.8x; the table uses converged values.

Continuity sweeps (`docs/weather_lighting/sweeps_before_meter_fix.txt` plus the rerun):
- Sun from -6 to +30 deg: light is smooth and monotonic.
- Exposure across the horizon in heavy rain: +4.23 / +4.10 / +3.99 / +3.86 EV at -1 / -0.5 / 0 /
  +0.5 deg. Before the meter fix it jumped 1.7 EV.
- Coverage 0.5 -> 1 for heavy rain: smooth after widening the deck onset.

### GPU: raster mode, Sponza, validation layer on

All runs: Sponza, `--no-ray-tracing --render-mode raster --validation --vsync 1 --no-settings`,
1280 x 720, 2400 frames, screenshot at the end. Logs: `docs/weather_lighting/gpu_raster_logs/`.
Screenshots: `docs/weather_lighting/gpu_raster_1.png` (clear noon, clear sunrise, partly cloudy
sunset, overcast, heavy rain 6 am from the roof and in the courtyard) and `gpu_raster_2.png` (heavy
rain noon, storm sunset, dense-cloud twilight, the `extinction` and `sun_transmittance` views,
overcast).

- **Validation:** 0 errors, 0 warnings in all 13 runs after the stage-mask fix. The first batch
  had 20 errors per run, all VUID-VkMemoryBarrier2-*StageMask-07946. Raster self-test
  (`--self-test --no-ray-tracing`, weather off): exit 0, 0 validation errors.
- **Measured lighting** (log lines `Lighting (measured)`) matches the preview:

| Scenario | GPU: beam T here / region, tau, sky E, ground E, EV |
|---|---|
| Clear noon | 1 / 1, 0, 1.49, 15.28, -0.03 |
| Clear sunrise | 1 / 1, 0, 0.44, 0.62, +0.57 |
| Partly cloudy sunset | 0.022 / 0.022, 1.4, 0.38, 0.39, +0.77 |
| Overcast noon | 0 / 0.08, 11.2, 2.48, 2.48, +0.91 |
| Heavy rain 6 am | 0 / 0, 53.4, 0.004, 0.004, +4.22 |
| Heavy rain noon | 0 / 0.0006, 51.4, 0.25, 0.25, +2.08 |
| Thunderstorm sunset | 0 / 0, 158.8, 0.001, 0.001, +4.54 |
| Twilight overcast | -, 11.3, 0.001, 0.001, +4.62 |

- **Lanterns:** the first GPU batch showed the courtyard golden under heavy rain at 6 am and at
  noon. That light came from the scene lanterns (default 6 units ~ 32,000 cd), not from the sky.
  With the photometric default (0.009 = 600 lm) the courtyard is dim grey with small warm pools at
  the lanterns.
- **Visually:** the heavy-rain courtyard is dark grey with wet, reflective paving. Overcast is
  neutral and diffuse. The thunderstorm near sunset and the dense-cloud twilight are nearly black
  at the default `exposure_adaptation` 0.35 (lightning not captured). That is physically
  consistent (< 0.01 % of clear-noon light), but it may be darker than wanted for gameplay. 0.5-0.6
  brightens storms without touching the lighting.
- **Not tested on the GPU:** the path tracer (by instruction), long runs, lightning, transitions
  in real time (only the CPU sweeps and the WeatherSystem checks), Bistro.
