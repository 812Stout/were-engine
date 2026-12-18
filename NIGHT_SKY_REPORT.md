# Night sky, astronomy and artificial lighting (2026-11-23)

> **Superseded in part (2026-11-23, later the same day): see `RENDERING_REGRESSION_RECOVERY.md`.** The world
> frame is now north = +Z, east = -X (not north = -Z); sky assets use format v2 with a value scale in the header;
> cloud transmittance for the Sun / Moon / stars is exact behind opaque decks; the night-only shader terms are
> skipped by day.


This work extends the weather / atmosphere system ([WEATHER_LIGHTING_REPORT.md](WEATHER_LIGHTING_REPORT.md)).
It adds absolute astronomical time, the real Sun and Moon, a textured Moon of the true size that
also lights the scene, catalogue stars, the real Milky Way, airglow, light pollution through the
actual air, dark-adapted exposure with an optional night-vision response, and photometrically
calibrated scene lights.

**Testing scope.** I ran CPU tests (`--weather-test`, 76 checks) and the GPU **raster** renderer
(`--no-ray-tracing --render-mode raster`, validation layer on), as you allowed. **The path tracer
was not run.** Its shaders compile with the new shared code: the key light (Moon at night) drives
its light sampling and cloud shadows.

## 1. Asset inspection (`assets/sky`, Stage 1)

All four assets are present. They are converted offline by `tools/sky_assets` (new target
`sky_assets`, CPU only, ~7 s) into `assets/sky/generated/`. The originals are never written.
Measurements are in `assets/sky/generated/ASSET_REPORT.md`.

| Asset | Actual file | Format found | Source / licence | Projection, encoding | Calibrated? | GPU form |
|---|---|---|---|---|---|---|
| Star catalogue | `milky way/bsc5.json` | JSON, 9096 entries (RA/Dec sexagesimal strings, Vmag, B-V, HR) | Yale Bright Star Catalogue 5th rev. ed. (Hoffleit & Warren 1991, NASA ADC / CDS), freely redistributable | J2000 equatorial | V magnitudes: yes. 310 stars have no B-V (0.6 assumed) | `stars.bin`: RA, Dec, V, B-V, HR, then an SSBO (J2000 unit vector, illuminance in units, B-V colour) |
| Milky Way | `milky way/starmap_2020_4k.exr` | 4096 x 2048 half RGB, ZIP, no chromaticities | NASA SVS 4851 "Deep Star Maps 2020" (Gaia DR2, Hipparcos-2, Tycho-2), NASA media, public domain with credit | Plate carree, **J2000 equatorial, RA 0h at the centre, RA increasing to the left** (determined by matching the 200 brightest catalogue stars: mean log10 contrast 1.89 vs 0.41-0.48 for the other conventions) | Linear values but **not linear in stellar flux**: aperture photometry of 2713 stars (V 3-5.5) gives a slope of -0.31 per mag instead of -0.40. Calibrated at the median (V ~4.3). Checks of the diffuse field: north galactic pole 23.8, median 22.8 mag/arcsec^2, consistent with integrated-starlight measurements (Leinert et al. 1998). Brightest star clouds possibly 0.5-1 mag too bright. | Catalogue stars removed (annulus median; 7.6 % of the map's flux, else double counted), re-projected to RA increasing with u, 2048 x 1024 RGBA16F, 12 mips, radiance in renderer units |
| Moon colour | `moon/lroc_color_16bit_srgb_4k.tif` | 4096 x 2048 RGB16, LZW, ICC "sRGB IEC61966-2.1" | NASA SVS 4720 CGI Moon Kit (LROC WAC mosaic), public domain with credit | Plate carree, longitude -180..180 centred on 0 (sub-Earth meridian), north up | **No**: display-adjusted (mean linear value 0.48; the real normal albedo is ~0.12). Used as an albedo pattern normalised to near-side mean 1. Brightness comes from the lunar photometric phase law instead. | sRGB decoded, 2048 x 1024 RGBA16F, 12 mips |
| Moon elevation | `moon/ldem_16.tif` | 5760 x 2880 float32, uncompressed, km relative to 1737.4 km | NASA SVS CGI Moon Kit (LRO LOLA LDEM 16 px/deg), public domain with credit | Same as the colour map | Yes (km) | Normals (east, north, up) by central differences at 2048 x 1024 (~5.3 km/px), no exaggeration, 2048 x 1024 RGBA16F, mips renormalised |

There is no BC6H encoder available offline: RGBA16F is used, 3 x 16 MiB plus mips.

## 2. Findings before modifying code (Stage 1)

**Architecture.**
- The weather renderer already had a sun-only design: the transmittance LUT, cloud shadow map,
  cloud cone march and far field, sky cube with SH sky light, and the composite.
- The rasterizer had a weather shading variant (set 3); the path tracer reads the weather set
  (set 4).
- There was no astronomy: the sun came from an equinox-only formula, with no date or longitude.
- **Conflict found: the world frame was mirrored.** North was +Z and east +X, and with the
  right-handed camera (screen right = forward x up), east appeared on the left when facing north.
  With only a sun this is invisible; with stars every constellation would have been mirrored.
  North is now -Z. Side effect: for the same time and azimuth, the sun path is mirrored relative
  to the scenes compared with before.

**Why the artificial lights were too bright** (measured in the "before" runs):
1. **Sponza:** 23 lantern point lights with glTF intensity 0. The engine used a default of 6
   units/sr. In the absolute units (1 unit = 5333 lux, the same scale as the HDR environments'
   ~10-25 units of midday sun), that is ~32,000 cd per lantern, ~500x a real 600 lm lantern (48 cd).
   That is why warm pools lit the shaded arcades in full daylight.
2. **Non-physical falloff:** a 9 m range window, (1 - d^4/R^4)^2 / d^2, cut the light by 60 % at 7 m.
3. **Bistro:** no point lights at all (one directional light). All lamps are emissive textures with
   factor 1, i.e. up to 5333 cd/m^2: plausible for lamp globes and bulbs, ~10x too bright for
   back-lit shop signs.
4. **glTF candela intensities** were used without unit conversion (none of the bundled scenes
   author them).
5. **No exposure model without weather** (fixed EV), so nothing related a lamp's brightness to
   daylight.

**Ruled out as causes:**
- Bloom: there is no bloom pass.
- Double counting: the rasterizer only does direct + IBL, and the path tracer has fixture-aware
  light sampling.
- Tone mapping.

## 3. Implementation

| Stage | What | Files |
|---|---|---|
| 2 Astronomy | Absolute UTC from date + local clock + UTC offset. Julian day / calendar, Delta T, IAU 1982 sidereal time, nutation (main terms), IAU 1976 precession, Sun (Meeus 25), Moon (ELP-2000/82, 60 largest terms), topocentric parallax, refraction (Saemundsson), optical libration and axis position angle (Meeus 53), lunar body frame, phase, Allen phase law, earthshine, J2000 -> world and galactic frames, B-V / temperature -> colour (Planck x CIE 1931). Double precision; the calendar advances with accelerated time through the Julian day (no drift). | `src/weather/astronomy.*`, `weather_params.*` (year, month, day, utc_offset, longitude, observer_elevation, bortle, skyglow_scale, skyglow_temperature), `weather_system.*` |
| 3 Moon | Analytic disc of the true topocentric size. LROC albedo + LDEM normals in selenographic coordinates (libration, axis). Lommel-Seeliger shape normalised every frame so the disc delivers exactly the phase-law illuminance (opposition surge included). Earthshine from Earth's albedo 0.30 and phase. LUT transmittance (dims and reddens near the horizon, no tint) x cloud transmittance. **Moonlight is a second celestial light**: same LUT, its own far-field cloud transmittance (profile row 2), cloud diffusion, moonlit sky above clouds, haze single scattering (lunar aureole). **Key light** = the light with more direct illuminance on the ground: it casts the shadows (shadow maps, ray queries, the path tracer's light sampling, the cloud shadow map); the other light is unshadowed (raster). Cloud cone march per light with explicit weights from their illuminance at 3 km: both are marched only where they are within 0.2..0.8 of each other (twilight), < 1e-4 skipped. No doubled cost, no abrupt switch. | `weather_composite.comp`, `clouds.glsl`, `sky_common.glsl`, `weather_common.glsl`, `cloud_layer.comp`, `cloud_shadow.comp`, `mesh_pbr.frag`, `common.glsl`, `renderer.cpp` |
| 4 Artificial light | Photometric units everywhere (with and without weather): unauthored lights = isotropic lamps of `lights.lamp_lumens` (600 lm = 48 cd = 0.009 units/sr); glTF candela converted; inverse square with a range where the illuminance falls to 0.001 lux (~219 m for 48 cd: the window is negligible where light matters). Bistro shop signs calibrated to 500 cd/m^2 (name-based, documented); lamp parts keep ~5333 cd/m^2. Emissive inventory logged at load. **No day/night switching**: a lamp emits the same flux at noon. | `render_settings.h`, `renderer.cpp`, `scene_loader.cpp`, `fbx_loader.cpp`, `application*.cpp` |
| 5 Stars | 9096 BSC stars: one compute thread per star (J2000 -> world, refraction, LUT transmittance with wavelength-dependent extinction, unjittered projection), energy-conserving 3 x 3 Gaussian splat (sigma 0.55 px) into a fixed-point r32ui accumulation. The composite divides by the pixel solid angle (radiance) and applies the cloud transmittance; stars are occluded by the Moon disc. 0.004 ms. | `star_splat.comp`, `weather_composite.comp`, `weather_renderer.cpp` |
| 6 Milky Way | The calibrated, star-cleaned map sampled through world -> J2000 (precession + sidereal rotation + latitude), behind the full transmittance of the sky integration (air, haze, precipitation, clouds). | `weather_common.glsl`, `sky_common.glsl` |
| 7 Light pollution | Bortle class -> total zenith brightness (21.95 .. 17.5 mag/arcsec^2) minus natural (21.95) = artificial target in reference air (turbidity 2). Modelled as an upward light field L0 exp(-h / 2 km) **scattered by the actual air** (Rayleigh, aerosols, mist, rain, snow) in the shared `airAt` medium, and lighting cloud bases from below through `cloudAmbient`. Haze, fog and rain brighten skyglow; an overcast deck over a city glows; over a dark site clouds go dark. Colour from a CCT (default 3200 K). Natural: airglow 22.4 mag/arcsec^2 at the zenith with van Rhijn brightening; diffuse starlight from the map. | `weather_common.glsl`, `clouds.glsl`, `weather_system.cpp` |
| 8 Exposure | GPU **scene meter** (log-average luminance of the final HDR frame, read back) together with the natural-light key: a lantern-lit square at night is exposed by what the camera sees. Exposure curve: the daylight share `exposure_adaptation` (0.35) rises to 0.95 per stop below ~1/32 of midday (dark adaptation), limited to EV 16. Full Moon ~ EV +12.5. Light adaptation 2 /s, dark adaptation 0.35 /s. **Night vision** (tone mapper, perceptual, optional, on by default): rod luminance (Jensen 2000) blended in between 3 and 0.01 cd/m^2. Desaturation only, no added blue tint. | `scene_meter.comp`, `weather_system.cpp`, `tonemap.frag`, `post_process.*` |
| 11 Debug | F10 > Weather > **Night sky**: date, UTC offset, longitude, latitude, elevation, Bortle, skyglow intensity / colour, Moon / stars / Milky Way / night-vision toggles. Readouts: UTC, JD, LST, Sun and Moon altitude / azimuth, Moon phase, diameter, libration, moonlight lux, key light, sky brightness (lux, cd/m^2, mag/arcsec^2), artificial zenith brightness, EV. Views: `stars`, `milky_way`, `moon`, `skyglow`, `direct`, `indirect` (+ the existing `extinction`, `sun_transmittance`, `cloud_depth`). Log line every 10 s with the sky state. | `application_weather.cpp`, `render_settings.h` |

## 4. Validation

### Astronomy (CPU, `--weather-test`, 76 / 76 pass)

Against the worked examples of Meeus, *Astronomical Algorithms*:

| Check | Error |
|---|---|
| Julian day (7.a) | exact |
| GMST (12.a / 12.b) | 9e-8 deg |
| Sun (25.a) | < 0.0001 deg |
| Moon (47.a) | lambda 0.0001, beta 0.002 deg, distance 19 km; RA 0.0006, Dec 0.0019 deg |
| Libration and axis (53.a) | l -1.206 / b 4.192 / P 15.07, vs -1.206 / 4.194 / 15.08 |
| Illuminated fraction (48.a) | 0.6786, exact |
| Precession (21.b) | < 0.00001 deg |

Also checked:
- Galactic centre and pole directions.
- Meridian star at the zenith.
- Sun rises in the east and culminates in the south at 45 N.
- Facing north, east is on the right (sky not mirrored).
- Full Moon 2026-01-03: 0.273 deg semi-diameter, phase angle 3.3 deg, Mare Crisium towards the
  west limb.
- New Moon 2026-01-18: phase angle 176 deg.
- Determinism.
- Full Moon 0.31 lux outside the air; Vega 2.47e-6 lux.
- B-V colours; refraction 0.48 deg at the horizon.
- Bortle ordering monotonic.

### GPU (raster)

Setup:
- Release build, Sponza and Bistro Exterior, 1280 x 720, `--no-ray-tracing --render-mode raster
  --validation --vsync 1`, 1500 frames per run.
- Latitude 45 N, longitude 0, UTC clock. Preset files: `docs/night_sky/presets/`.
- Logs: `docs/night_sky/logs/`. Image tiles: `docs/night_sky/`.

Runs:
- 37 matrix runs (11 scenarios x Sponza courtyard / Sponza roof sky view / Bistro, plus 4 daylight
  "after" shots) and 9 re-runs after fixes.
- **All exited cleanly with 0 Vulkan validation errors and 0 warnings.**

| # | Scenario | Sky state (log) | Exposure (courtyard / sky view) | Result |
|---|---|---|---|---|
| 1 | Clear midday | sun 44.9 deg; crescent Moon up (3 % lit, unshadowed second light) | -0.03 | Blue sky. Courtyard lit by sun and sky, **no lantern pools** |
| 2 | Overcast midday | sun 44.9 deg | +0.67 | Bright deck, neutral courtyard |
| 3 | Sunset (partly cloudy) | sun +1.7 deg | +0.97 | Golden cloud tops, lavender shaded clouds; courtyard in shadow |
| 4 | Civil twilight | sun -2.9 deg (key light: the crescent Moon, 0.0002 lux) | +3.67 | Purple / pink twilight sky, dim courtyard |
| 5 | Astronomical twilight | sun -15.4 deg | +9.3 / +16 | Dark sky, first stars; courtyard lit by the lanterns |
| 6 | Clear moonless night (Bortle 4) | Moon -63 deg | +9.3 / +16 | Stars; faint warm skyglow; lantern-lit courtyard |
| 7 | Clear full-Moon night | Moon 61.7 deg, 99.4 % lit, **0.556 deg** (near perigee), **0.231 lux** on the ground; key light Moon | +9.1 / +12.5 | Deep navy moonlit sky, fewer stars. In the courtyard the lanterns (~12 lux at 2 m) outshine the Moon, as they would |
| 8 | Rural dark sky (Bortle 1) | artificial zenith none | +16 | Black, star-filled sky (the winter Milky Way is faint in this view) |
| 9 | Strong urban light pollution (Bortle 8) | artificial zenith 18.03 mag/arcsec^2 | +12.9 (sky view) | Orange-brown glowing sky, only the brightest stars |
| 10 | Heavy rain at night (Bortle 6) | rain 16 mm/h | +9.2 | Wet paving reflecting the lanterns. Sky: the deck lit from below by the city glow scattered by the rain |
| 11 | Overcast city night (Bortle 8) | deck over the city | +9.1 | Cloud base glows orange-brown from the city light (cloudAmbient "up" term) |

**Defects found and fixed by these runs:**
1. **Precision.** In the first night images the darkest skies showed banded contours: night radiance
   (~1e-8 units) is below half-float precision.
   - Fixed with pre-exposure of the HDR target (x 2^EV in the rasterizer and the composite, / in the
     tone mapper).
   - Sky view and sky cube moved to FP32.
   - The Milky Way map is stored x 1e6.
   - Before / after: `gpu_sky_night_before_preexposure_fix.png` vs
     `gpu_sky_night_after_preexposure_fix.png`.
2. **Shadow pass on moonless nights.** It rendered the cascades from below the ground for a Sun 61 deg
   under the horizon: 9-12 ms. It is now skipped when the key light delivers nothing; the roof view
   dropped from 18.8 to 1.9 ms.
3. **CPU cost.** The Moon's sky-irradiance prior was recomputed every frame (~60 s for 900 frames);
   it is now cached.

**Daylight artificial lighting (before / after):** `before_daylight_lights.png` vs the "after"
images in the courtyard tiles.
- Sponza without weather: the warm lantern pools on the shaded arcades in full daylight are gone.
- The lanterns now deliver ~12 lux at 2 m (600 lm) against ~15,000-80,000 lux of daylight, so they
  are invisible by day and dominant at night, with no day/night switch.

**Bistro (raster):** the lamp globes glow (5333 cd/m^2) and the signs are calibrated (500 cd/m^2).
Bistro has **no point lights**, so in the rasterizer its street lamps light nothing: the night street
is black around blown-out globes. In the path tracer the emissive lamps light the street through
emissive light sampling (not run here). Raster-only proxy lights generated from the emissive lamp
meshes would fix this, but they would touch the light list the path tracer shares; this is left open.

**GPU time (raster, 1280 x 720, quiet GPU):**
- Star splat: 0.004 ms. Scene meter and night-sky terms: within noise.
- Sky views: 1.0-2.1 ms per frame at night, 4.0-4.8 ms by day (clouds).
- Courtyard nights: 2.3-4.4 ms.
- Some matrix runs (s10 Bistro, s11) measured 10-23 ms because another engine instance (started
  separately, PID 29872) was using the GPU at the same time. Re-runs with the same settings were
  normal (4.3 / 1.9 ms).

## 5. Approximations and limitations

- **Path tracer:** not run. It uses the key light only: the second celestial light is ignored, which
  is negligible except in a narrow twilight band. It gets moonlight shadows when the Moon is key.
- **Ephemeris:** truncated ELP (~0.002 deg here, ~0.01 deg worst case). No nutation or aberration for
  stars (~0.01 deg). Delta T from a polynomial. No proper motion for catalogue stars (<= 0.02 deg by
  2026). Physical libration ignored (~0.04 deg). Refraction is applied to the Sun, Moon and stars but
  not to the Milky Way map (<= 0.5 deg near the horizon, invisible in a diffuse field).
- **Moon disc:** Lommel-Seeliger with phase-law normalisation, not a full Hapke model. The albedo map
  is a display-adjusted pattern. Earthshine uses Earth's Bond albedo 0.30 with a Lambert phase (no
  weather on Earth). The Milky Way behind the disc is not removed (negligible next to the Moon's
  radiance).
- **Milky Way:** the source map is not flux-linear for stars. The diffuse field is calibrated at
  V ~4.3 and checked at the galactic pole and median. Bright star clouds may be 0.5-1 mag too bright.
  4096-px source, 0.18 deg texels.
- **Stars:** Gaussian splat at screen resolution: no PSF / glare growth for bright stars, no
  scintillation.
- **Skyglow:** a horizontally homogeneous upward light field with a 2 km scale height. No spatial
  variation (a city on one side) yet. The Bortle mapping is an approximation of published class
  descriptions.
- **Scene lights:** one lumen value for all unauthored lamps (no IES profiles; isotropic). Bistro has
  no point lights, so its lamps light the scene only in the path tracer (emissive light sampling).
  In the rasterizer they glow but cast no light, and the street is black at night (open item: raster
  proxy lights).
- **Pre-exposure:** applies to the rasterizer and the composite with weather on. The path tracer
  keeps P = 1, so its night images would still be limited by half-float precision in the HDR target.
  To check when path tracing is approved.
- **Exposure:** the dark-adaptation curve and its rates are a perceptual model. EV 16 is the
  adaptation limit (moonless rural nights stay dark by design). The night-vision response is
  perceptual and optional.
- **Night:** no zodiacal light, planets, satellites or aurora.
- **CPU preview:** `weather_preview` does not model the night sky (day-sky reference only).
