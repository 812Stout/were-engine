# Sponza Renderer

## DLSS integration status (2026-11-17)

DLSS Ray Reconstruction is the default backend on supported hardware. Saved settings and
`--denoiser custom|dlss-rr` choose the backend normally; no experimental opt-in is required.
NGX extension discovery and initialization are enabled normally for hardware ray tracing,
including availability checks so the backend can be changed in the UI. The custom denoiser
remains selectable and is the fallback when DLSS is unavailable.

A failed NGX creation/evaluation aborts frame recording instead of
submitting partial work or treating undefined output as a valid frame. Motion-vector reprojection
rejects invalid/near-zero clip W, NaN/infinity, and values outside the half-float storage range in
both reconstruction backends. The rejected vector is finite and points outside the history image.

`--render-safety-test` exercises the shared shader arithmetic, saved backend settings, and evaluation guard
without creating a window, initializing Vulkan, or running NGX. It can be run in either build.
The status trail now labels disabled validation as `off (not checked)` and reports the actual
reconstruction backend. Two recorded display-loss incidents stopped making GPU progress during
DLSS Ray Reconstruction. Their root cause remains unproven; no GPU test was run for this correction.
The existing DLAA resolution, preset selection, guide generation, and SER compatibility guard are retained.

Vulkan 1.3 renderer for Intel Sponza 2.0 with built-in debugging and profiling: a rasterizer
and a progressive path tracer on hardware ray tracing.

- **Phase 1:** renderer, scene loading and debug tooling.
- **Phase 2:** block-compressed textures, cascaded sun shadows, HDR environment lighting,
  FXAA, a Dear ImGui developer interface and extended diagnostics.
- **Phase 3:** hardware ray tracing (acceleration structures, ray-traced sun shadows, a
  progressive path tracer), the Cook-Torrance GGX BRDF, and parallax occlusion mapping.
- **Phase 4:** real-time path tracing: an SVGF-style spatiotemporal denoiser with temporal
  anti-aliasing, importance sampling of point lights, emissive triangles and the HDR
  environment, per-light fixture handling, consistent alpha masking across all renderer paths,
  shader execution reordering, lazy allocation, and image-comparison tests against converged
  references.
- **Exploration and audio (an extension, not a rendering phase):** the Amazon Lumberyard Bistro
  (FBX, DDS textures), a first-person exploration mode with collision, and scene audio
  (miniaudio): birds, ambience, environmental wind, microphone wind buffeting and footsteps.
- **Phase 5:** geometry-aware audio propagation (covered outdoor places stay outdoors,
  obstruction / transmission / diffraction per sound), physically based glass and transmission
  in the path tracer (glTF transmission / IOR / volume), denoiser changes against smearing in
  motion, a ReSTIR DI evaluation, culling and debug-menu fixes for path tracing (measured by an
  automated control audit), and before/after benchmarks of four scenes.
- **Phase 6:** NVIDIA DLSS Ray Reconstruction as the path tracer's default denoiser (the custom
  SVGF-style denoiser stays as the fallback), and a reproducible image-quality benchmark that
  compares moving-camera sequences of all four scenes against 2048-sample references (PSNR, SSIM,
  detail, temporal error, still-camera flicker, GPU time, VRAM).

## Requirements

- Windows, Visual Studio 2022 or newer with the C++ workload (provides MSVC, CMake and Ninja)
- A Vulkan 1.3 GPU and driver. Ray tracing additionally needs `VK_KHR_acceleration_structure`,
  `VK_KHR_ray_tracing_pipeline`, `VK_KHR_ray_query` and `VK_KHR_deferred_host_operations`.
  Without them the renderer runs as a rasterizer and the ray tracing controls are disabled
  with the reason shown. `VK_EXT_ray_tracing_invocation_reorder` (shader execution
  reordering) is used when present.
- A `vcpkg` checkout, which `build.bat` downloads into `vcpkg/` (or set `WERE_VCPKG_ROOT` in `local.bat` to use another one). No Vulkan SDK is needed: headers, the
  validation layer, the GLSL compiler and Dear ImGui come from vcpkg, and Vulkan itself is
  loaded at runtime through volk (the system loader is always used).

### System requirements to run it

Only one machine has ever run this engine: the development PC (RTX 5060 Ti 8 GB, Ryzen 5 5500,
32 GB RAM, Windows 11). The "recommended" column is that machine; the "minimum" column is derived
from what the code requires and from measured memory use, and is **not tested on such hardware**.

| | Minimum (untested estimate) | Recommended (the tested machine or better) |
| --- | --- | --- |
| GPU, path tracer | Hardware ray tracing with Vulkan 1.3: GeForce RTX 2060 / Radeon RX 6600 XT / Arc A750 class, 6 GB VRAM. Expect well under 30 fps at 1080p. | GeForce RTX 5060 Ti 8 GB or faster. More than 8 GB VRAM gives headroom for Bistro with weather. |
| GPU, rasterizer only (`--no-ray-tracing`) | Any Vulkan 1.3 GPU with 4 GB VRAM (`--max-texture-size 2048` for Sponza) | Same as above |
| DLSS Ray Reconstruction | Not needed: without an NVIDIA RTX GPU the built-in denoiser is used | NVIDIA RTX GPU with a current driver |
| CPU | 4 cores, 64-bit | 6 cores / 12 threads (Ryzen 5 5500 class) or better |
| RAM | 16 GB | 32 GB |
| OS | Windows 10 or 11, 64-bit | Windows 11, a release build (not an Insider preview), current stable GPU driver |
| Storage | 10 GB for the scenes and texture cache | SSD |
| Power supply | The wattage the GPU manufacturer specifies for the card | Same, with the card's power connector fully seated |

Measured on the recommended machine (path tracer, 1 sample per pixel, 4 bounces, 1920x1061,
without weather): 15-24 ms of GPU time per frame (42-65 fps) and 1.6-2.3 GB of VRAM, depending on
the scene. The path tracer keeps the GPU at 100 % load by design, like any ray-traced game. The
cost of the Phase 7 weather has not been measured yet.

## Build

```bat
build.bat            rem release: validation and assertions off (default)
build.bat dev        rem optimized + validation layer + assertions
```

The first configure builds the dependencies listed in `vcpkg.json` (about 15 minutes, once). `.vdb` fire sequences need the optional `vdb` feature: set `WERE_CMAKE_ARGS=-DVCPKG_MANIFEST_FEATURES=vdb`.
Output: `build\<preset>\bin\sponza_renderer.exe`, with shaders and the validation layer beside it.

## Run

```bat
build\dev\bin\sponza_renderer.exe
build\dev\bin\sponza_renderer.exe --ui --camera 0
build\dev\bin\sponza_renderer.exe --render-mode pt --camera 1
build\dev\bin\sponza_renderer.exe --render-mode pt --denoise-compare 1 --camera 1
build\dev\bin\sponza_renderer.exe --shadow-technique compare --camera 1
build\dev\bin\sponza_renderer.exe --pom-test-material floor_01 --camera 0
build\dev\bin\sponza_renderer.exe --self-test
build\dev\bin\sponza_renderer.exe --scene assets\test_scenes\alpha_test\alpha_test.gltf ^
    --environment assets\scenes\main1_sponza\textures\kloppenheim_05_4k.hdr --alpha-test
build\release\bin\sponza_renderer.exe --benchmark --vsync 0 --camera 0 --width 1920 --height 1080
build\release\bin\sponza_renderer.exe --explore
build\release\bin\sponza_renderer.exe --scene assets\scenes\Bistro_v5_2\BistroExterior.fbx --explore
build\release\bin\sponza_renderer.exe --explore-test --switch-scene assets\scenes\Bistro_v5_2\BistroExterior.fbx
build\dev\bin\sponza_renderer.exe --help
```

The scene defaults to the fire demo in `assets/test_scenes`, and the HDR environment to the `.hdr`
found next to the scene. Large scenes (Intel Sponza, Bistro) are not in the repository: put them in
`assets/scenes/`.

### Texture cache

Textures are decoded, mip-mapped, BC7/BC5 compressed and cached in `cache/`. The first launch
with a given size cap takes about 7 s at 2048 px and about 16 s at 4096 px. After that, start-up
takes under 1.5 s.

`--max-texture-size 0` uses the original 4096 px textures. With compression that needs 1.5 GB of
VRAM and renders as fast as 2048 px.

### Automated runs

- `--self-test` runs a scripted 1080-frame sequence. It covers resizes, minimize and restore,
  vsync, every debug view, every developer-UI tab, shadow-map recreation, texture reloads, FXAA,
  tone mapping, the BRDF validation, the acceleration structures, every shadow technique, both
  timing experiments, parallax mapping with a generated and an external height map, the path
  tracer's reference accumulation (every restart reason, the cases that must not restart, debug
  views, resize and minimize, the sample limit, sampling variants), lazy allocation, and the
  Phase 4 reconstruction: history kept under camera motion, disocclusion after a camera cut,
  history rejection thresholds, bit-identical restarts (reconstruction and reference), the
  frame-to-frame stability of the denoised against the raw image, agreement of the light
  sampling strategies, GPU memory, every denoiser view, the comparison mode and settings-file
  round trips. It exits with code 2 on Vulkan validation errors and 3 on any logged error or
  failed check. With `--no-ray-tracing` the ray tracing steps fall back to rasterization.
- `--alpha-test` (with `assets/test_scenes/alpha_test`, see *Alpha-masked geometry*) compares
  the rasterizer's albedo with the path tracer's and shadow-map visibility with ray-traced
  visibility, and fails if they differ.
- `--hdr-capture <file.pfm>` saves the last frame's HDR image; `--hdr-reference <file.pfm>`
  compares it with a reference and logs relative MSE, tone-mapped RMSE / PSNR, SSIM and the
  mean luminance ratio; `--stability-frames <n>` logs the mean frame-to-frame change over the
  last n frames. With `--camera-yaw` / `--camera-pan` / `--camera-dolly` (per frame) these
  give repeatable quality measurements of still and moving cameras.
- `--benchmark` averages 480 frames after a 120-frame warm-up and logs `BENCHMARK` lines:
  renderer and techniques (including the path tracer's sampling and reconstruction settings),
  acceleration structures, config, CPU/GPU time, per-pass GPU times, draw calls and triangles,
  VRAM, denoiser history statistics and start-up time.
- `--measure shadows|pom` runs the A/B timing experiment for that feature (300 measured frames
  per variant after 40 settling frames), logs `MEASURE` lines and exits.
- `--validate-brdf` validates `shaders/pbr_brdf.glsl` on the GPU and exits with 0 if it passed.
- `--explore-test` drives the exploration mode with scripted input (1600 frames at a fixed
  1/60 s step) and checks walking and sprinting speed and cadence, jumping, landing, falling,
  crouching, a wall stopping the player, free-fly switching and, by measuring what each audio
  bus actually outputs, the audio: footsteps audible while walking and silent while standing
  or airborne, landings audible, a bird call audible and its left/right balance flipping when
  the listener turns, continuous ambience, varying environmental wind, buffeting facing into
  the wind but not away from it, no clipping, smooth gain changes. With `--switch-scene` it
  loads another scene at the end and checks that the audio keeps playing, that the wind is
  quieter in the more enclosed place, and that the transition is smooth. Audio is mixed offline
  in lockstep with the simulation (no device). Exit code 5 on a failed check.
- `--audio-capture <file.wav>` mixes the audio offline in lockstep with the frames and writes
  it to a 16-bit WAV (with `--explore-test`: the test's soundtrack, to listen to).
- The exploration test also (Phase 5) finds a covered outdoor place automatically (a roof
  within reach overhead, open views along the ground) and checks that ambience, wind and a bird
  call stay audible there, that emitters behind obstacles are quieter and low-passed, that
  there is no drop-out between covered and open, and the propagation CPU cost (1900 frames).
- `--pt-audit` renders the path tracer in state A and B for every developer control (71:
  lighting, path tracer, denoiser, raster-only controls, every debug view, the material
  inspector) with the same deterministic seed and compares the images: controls that apply must
  change the path-traced image, raster-only ones must leave it bit-identical, exposure / tone
  mapping are compared on the final image. Exit code 6 on a mismatch.
- `--glass-test` (with `assets/test_scenes/glass_test`, generated by
  `tools/make_glass_test_scene.py`; `--environment off --look-at 0 1.7 4 0 0.9 -4`) measures
  transmission against a render of the same scene without the panes: clear thin glass,
  frosted glass, a tinted volume (Beer-Lambert per channel) and sunlight through a pane.
  Exit code 7 on a failed check.
- `--look-at-material <name>` starts looking at a visible instance of a material; `--culling
  0|1` switches raster frustum and shadow-caster culling; `--pt-ris <n>` the experimental RIS.
- `--denoiser custom|dlss-rr` picks the reconstruction (default `dlss-rr`, which falls back to
  the custom denoiser where DLSS-RR is unavailable); `--rr-preset 0|4|5|6` the DLSS-RR preset
  (driver default, D, E, F; default D); `--specular-signal 0|1` and `--halton-jitter 0|1` the
  two experimental options of the custom denoiser (both off by default, see below).
- Quality benchmark (see [Image-quality benchmark](#image-quality-benchmark-phase-6)):
  `--quality-path assets/bench_paths/first_person.txt --quality-dir <dir>` evaluates the current
  settings along the camera path against the references in `<dir>`; with `--quality-reference
  [--quality-ref-spp 2048]` it renders those references instead. `--quality-label <name>` names
  the configuration in `<dir>/results.csv` and `summary.csv`, `--quality-save-hdr` also writes the
  checkpoint images (PFM), `--quality-capture <from> <to>` writes every frame of a range as JPEG.
  The Bistro Interior Wine scene has no point lights (emissive only): benchmark it with
  `--exposure 3`.

## Controls

| Input | Action |
| --- | --- |
| Right mouse (hold) or Tab | Mouse look |
| W A S D, Q / E | Move, down / up |
| Shift / Alt, mouse wheel | Fast / slow, change speed |
| 1 - 9 | Jump to a camera defined in the scene |
| F1 | Text overlay: off, compact, full |
| F2 | Scene debug draw (bounds, lights, cameras, grid) |
| F3 (Shift+F3) | Next (previous) debug view |
| F4 | Wireframe |
| F5 | Dump the CPU and GPU profile to the log |
| F6 | Shadows on/off |
| F7 | FXAA on/off |
| F8 | Shadow map previews |
| F9 | Shading model: legacy Blinn-Phong / PBR |
| F10 | Developer UI (Dear ImGui) |
| + / - | Exposure +/- 0.5 EV |
| F | Freeze the culling frustum |
| G | Drop a timed debug marker |
| C / K / P / V | Culling, vertex colours, profiling, vsync |
| T | Rasterizer / path tracer |
| R | Restart the path tracer's accumulation |
| H | Sun shadow technique: shadow maps, ray traced, split-screen comparison |
| J | Parallax occlusion mapping on/off |
| F12 | Screenshot to `bin\screenshots` |
| X | Exploration mode on/off (see below) |
| Esc | Release the mouse (exploration, Tab); otherwise quit |

Exploration mode (X, or `--explore`):

| Input | Action |
| --- | --- |
| Mouse | Look around (captured; Esc releases it, a left click captures it again) |
| W A S D | Walk |
| Shift | Sprint |
| Ctrl | Crouch |
| Space | Jump |
| 1 - 9 | Respawn below a scene camera |
| X | Back to the free-fly camera (it stays where the eyes were) |

While the developer UI has the mouse or keyboard, the camera and hotkeys ignore that input
(F10 always works).

## Developer UI (F10)

The UI has eight tabs:

- **Rendering:** renderer, debug view, vsync, FXAA, sky, wireframe, culling, camera.
- **Lighting & PBR:** shading model, sun, environment, ambient, point lights, exposure and tone
  mapper.
- **Shadows:** technique, cascade count, resolution, distance, split, stabilization, PCF, bias,
  previews and a cascade table.
- **Ray Tracing:** device support, renderer selection, sun radius, shadow technique with bias,
  soft shadows and the comparison split, the shadow timing experiment, the path tracer
  (progress / history, reset, samples per frame, bounces, sample limit, sun sampling, point
  light sampling strategy, environment and emissive sampling, Russian roulette, radiance clamp,
  deterministic seeds), denoising and temporal reconstruction (see below), ray tracing GPU
  timings per pass with the denoiser's history statistics, and the acceleration structure
  statistics.
- **Parallax Mapping:** enable, quality preset, height scale, layer counts, self-shadowing,
  distance fade, debug views, height map assignment per material, the test material, the
  parallax timing experiment and the limitations.
- **Textures & Memory:** size cap and compression with an explicit reload, plus VRAM budget and
  breakdown (including acceleration structures and the path tracer's images).
- **Debug Views:** diagnostic views with legends and the debug overlays.
- **Profiling:** profiler toggles, frame-time graphs, per-pass GPU timings with history,
  pipeline statistics and CPU scopes.

How settings are applied:

- Settings apply immediately. Shadow resolution, vsync, texture settings and height map
  assignments recreate their GPU resources safely.
- Features that are not available are disabled with the reason shown.
- Settings are saved to `bin\sponza_settings.ini` on exit and with *Save settings*.
  Command-line options override the file. Automated runs never read or write it.
- Window layout is kept in `bin\imgui_layout.ini`.
- While the UI is hidden it costs nothing: no ImGui frame is built and no pass is recorded.

## Ray tracing

### Acceleration structures

Built once at start-up from the rasterizer's vertex and index buffers (no copy of the geometry):

- one bottom-level structure per glTF mesh (115), with one triangle geometry per primitive
  (405) so every primitive keeps its material;
- one top-level structure with one instance per mesh node of the scene graph, carrying that
  node's world transform (Sponza: 115 instances, 3.75 million triangles);
- opaque materials are flagged opaque; alpha-masked and blended ones, and the glass and bulbs
  of light fixtures (see *Light sampling*), run the any-hit shader (or the candidate loop of
  the ray queries). Sponza: 48 non-opaque geometries (4 blended, 44 fixture parts);
- builds are batched through one scratch buffer, then compacted. The scratch buffer is freed
  after the build. On Sponza the BLAS shrink from 222 MiB to 81 MiB.

A hit finds its primitive through `instanceCustomIndex + geometryIndex`, which indexes a small
table holding first index, vertex offset, material and flags. The scene is static: nothing is
rebuilt or refitted per frame.

### Ray-traced sun shadows

The rasterizer's fragment shader traces sun shadow rays with ray queries against the same
top-level structure. *Shadows > Technique* (or H) selects shadow maps, ray traced, or a
split-screen comparison with a movable divider. The *Shadow difference* debug view shows where
the two techniques disagree.

- Hard shadows use one ray per fragment. Soft shadows sample the sun's disc with 1-16 rays per
  fragment. They are not denoised; FXAA hides some of the noise.
- Ray origins are offset along the geometric normal (scaled to the position's magnitude, plus
  a world-space bias) to avoid self-intersection.
- Alpha-masked surfaces are alpha tested per candidate. Blended surfaces cast no shadow, the
  same as in the shadow maps.
- Shadow maps are not rendered while ray-traced shadows are active.

### Path tracer

*Rendering > Renderer* (or T) switches to the path tracer: a ray tracing pipeline with ray
generation, closest-hit, any-hit, miss and shadow-miss shaders.

- Materials use the same metallic-roughness model and the same BRDF file as the rasterizer:
  Cook-Torrance GGX specular plus energy-conserving Lambert diffuse.
- Sampling: GGX visible-normal sampling for the specular lobe, cosine sampling for the diffuse
  lobe, chosen by a Fresnel-weighted probability. The pdf is always the pdf of the combined
  strategy.
- With shader execution reordering (`VK_EXT_ray_tracing_invocation_reorder`, used when the
  device supports it; `--no-ser` turns it off) the ray generation shader regroups threads by
  the material their radiance ray hit before shading: 17-25 % faster on Sponza.
- Russian roulette from bounce 2 (configurable), an optional clamp on indirect radiance (off by
  default because it biases the image), NaN/Inf rejection, ray-cone texture LOD.
- FXAA is never applied to the path-traced image; exposure and tone mapping are.
- Debug views rendered from the first hit: albedo, shading and geometric normals, roughness,
  metallic, emissive, ray count per path and accumulated sample count.

#### Light sampling

Every path vertex samples the sun, optionally the sky, and one local emitter, each combined
with BSDF sampling where the emitter can also be hit:

- **Sun:** a disc of the configured angular radius, next-event estimation + BSDF rays, power
  heuristic. Either can be switched off; all combinations converge to the same image.
- **Point lights:** one per vertex, picked in a single pass over the lights by weighted
  reservoir sampling. *Power-weighted* (default) weights each light by its unoccluded
  contribution, intensity x falloff x cosine; *Uniform* (Phase 3) picks any light in range with
  equal probability. Measured at 64 samples per pixel: power-weighted has 2.5x less error for
  13 % more time (2.2x the efficiency).
- **Light fixtures:** Sponza's point lights sit inside lanterns whose glass and bulb are opaque
  meshes. At load time each light's fixture is identified: the glass and emissive primitives
  of the small mesh instance whose bounds contain the light (22 of 23 lights; the "HDRI_SKY"
  light has none). Those primitives are built non-opaque and the any-hit shader lets shadow rays
  towards *that* light, and only those, pass through them. The lantern's metal frame and every
  other surface still cast shadows. This replaces Phase 3's "light source radius" workaround,
  which ignored all geometry within 0.35 m of every light.
- **Emissive triangles:** every triangle of an emissive material is collected in world space
  with an alias table proportional to luminance(emission) x area, so a hit's pdf is
  luminance(emission) / total power - no lookup needed for MIS. Emissive triangles compete with
  the point lights for the vertex's local shadow ray in proportion to emitted power (Sponza's
  bulbs, behind lantern glass, get about 1 %).
- **Environment:** an alias table over a 512 x 256 grid of the HDR (luminance x sin theta, sun
  disc clamped out because the analytic sun carries it), MIS with BSDF rays that escape,
  optionally only up to a given bounce. Off by default: on Sponza the sky enters through the
  courtyard opening and cosine-weighted BSDF rays already find it; the extra incoherent shadow
  ray per vertex measured lower efficiency (error x time) at every bounce limit tried. The code
  is compiled into a separate pipeline variant, created the first time it is enabled, so the
  default pipeline does not carry it.

All strategies are unbiased; the self-test checks that uniform, power-weighted, power +
environment and power without emissive sampling agree in mean luminance within 3 % at 64
samples (measured: within 0.4 %).

#### Reference accumulation and spatiotemporal reconstruction

Two ways to turn samples into an image (*Ray Tracing > Denoising and temporal reconstruction*):

- **Reference accumulation** (denoising and temporal accumulation both off): the unbiased
  progressive mean of Phase 3. It restarts whenever anything the image depends on changes,
  including the camera.
- **Reconstruction** (default): an SVGF-style denoiser in Vulkan compute (no vendor SDK). The
  ray generation shader writes the demodulated illumination (radiance minus primary emission,
  divided by the primary albedo) and a G-buffer: albedo, emission, geometric normal + view
  depth, motion vector. Then, each pass with its own GPU timer:

  | Pass | What it does |
  | --- | --- |
  | Denoise Temporal | reprojects history with the motion vectors (bilinear, 3x3 fallback); a texel is reused only if its depth and normal match (relative depth tolerance plus a slope term for jittered samples on inclined surfaces; normal cosine threshold). Accumulates illumination and its luminance moments, and the plain radiance mean, with weight 1/n up to a history cap (lower for surfaces that move on screen). Where nothing moved, the radiance mean always continues from the pixel's own history - exactly the reference accumulation. |
  | Denoise Variance | variance of the accumulated mean; a 7x7 bilateral estimate for histories under 4 frames |
  | Denoise A-Trous 1..n | edge-avoiding wavelet iterations (taps 1, 2, 4, 8, 16 px apart): plane-distance, normal and variance-scaled luminance edge-stopping |
  | Denoise Composite | albedo x filtered illumination + emission, moving to the plain radiance mean as the history grows; debug views; raw / denoised split screen |
  | TAA | resolves the sub-pixel jitter with a variance-clipped, linearly blended history; fades out where the history is long |

  Camera motion keeps the history (reprojection), lighting, scene and path tracing setting
  changes discard it. A still camera converges to the reference: after 256 frames the
  temporal-only output matches the reference accumulation (relative MSE 0.0151 vs 0.0147 against
  a 4096-sample image).

Controls: denoising (spatial) on/off, temporal accumulation on/off, quality (Low: 3 iterations
3x3, Medium: 5 iterations 3x3, High: 5 iterations 5x5, or custom), edge-stopping strengths,
history caps (still / moving), history rejection thresholds (depth, normal), TAA on/off and
weight, sub-pixel jitter, raw | denoised comparison with a movable divider, and buttons for the
raw, temporal, denoised, variance, history length and motion vector views. The tab shows every
pass's GPU time, the reconstruction total, the share of pixels whose history was reused or
disoccluded, the mean history length, and the frames of history at a still camera.

Images are allocated the first time a mode needs them: nothing before the path tracer is
used, the sample and accumulation images for reference accumulation, the denoiser images for
reconstruction (329 MiB in total at 1920x1061). They are recreated on resize; a frame allocates
nothing.

## Glass and transmission (Phase 5)

Materials carry transmission, IOR, thin-walled, thickness and attenuation (colour, distance).
glTF scenes read `KHR_materials_transmission`, `KHR_materials_ior` and `KHR_materials_volume`
(no thickness means thin-walled). FBX has no such data: materials named *glass* become thin
glass (IOR 1.5; *frosted* / *frozen* get roughness 0.45 or more), the Bistro's red and white
wine become absorbing volumes. Opaque and alpha-masked materials are unchanged (Sponza renders
bit-identically to Phase 4). The material inspector (Lighting tab, or `--look-at-material`)
edits these values live.

In the path tracer:

- **Thin smooth glass** reflects by Fresnel (dielectric, unpolarized) and lets the rest pass
  without bending: a path continues straight through with transmission x base colour x
  (1 - F) per pane; shadow rays do the same (any-hit), so sunlight falls through windows.
- **Thin rough (frosted) glass** scatters the transmitted part around the straight direction
  (GGX lobe of the roughness): the scene behind it blurs.
- **Volumes** refract with a GGX dielectric BTDF (reflection / refraction chosen by Fresnel,
  total internal reflection), track the medium they are in and absorb by Beer-Lambert
  (`exp(-distance * -ln(colour) / attenuation distance)`).
- At the camera ray's hit, a smooth pane's reflection is traced as one extra ray and the denoiser
  sees the surface behind the pane (otherwise the glass would hide what is behind it).

The rasterizer blends transmissive materials with an opacity that falls with transmission (an
approximation, no refraction). `--glass-test` checks transmission against a reference render;
measured: clear pane 0.945 of the reference (Fresnel loss on two surfaces of a 1.5 IOR pane is
0.92), tinted volume R / G / B 0.234 / 0.536 / 0.856 (expected from the attenuation colour
0.25 / 0.6 / 0.95 and the surface losses), sun under a glass pane 0.931 vs 0.209 under an opaque
slab.

## DLSS Ray Reconstruction (Phase 6)

The default reconstruction of the path tracer is NVIDIA DLSS Ray Reconstruction (DLSS-RR): one
neural pass that denoises and anti-aliases the 1-sample-per-pixel output, the technique behind
the "ray reconstruction" of current path-traced games. It runs in DLAA mode (input and output at
the render resolution - no upscaling, so nothing is gained by rendering fewer pixels).

- **SDK.** The NGX/DLSS SDK v310.9.16 from github.com/NVIDIA/DLSS, used unmodified from
  `sdk_downloads/dlss` (CMake option `WERE_DLSS_SDK_DIR`; headers, `nvsdk_ngx_d.lib`,
  `nvngx_dlssd.dll` copied next to the executable). Without it the engine builds and runs with the
  custom denoiser only. Licence: the NVIDIA RTX SDKs License (accepted for this project). It
  restricts the SDK to NVIDIA GPUs, requires NVIDIA attribution (splash screen / about box /
  credits) and a notification to NVIDIA before a commercial release, and the integration guide
  says the SDK's DLLs must not be shipped in a public release without a distributable DLL from
  NVIDIA. Nothing here is distributed.
- **Requirements at run time.** An NVIDIA RTX GPU, a driver with DLSS-RR (580 or newer), the
  extensions NGX asks for (`VK_NVX_binary_import`, `VK_NVX_image_view_handle`,
  `VK_KHR_push_descriptor`, `VK_KHR_buffer_device_address`: enabled when offered). Anything
  missing: the UI says why and the custom denoiser runs.
- **Inputs** (`pathtrace_*_rr.rgen`, its own shader variant so the other modes pay nothing):
  noisy radiance; diffuse albedo; specular albedo (directional albedo of the GGX lobe); world-space
  shading normal + linear roughness; linear view depth; motion vectors (pixels, to the previous
  frame, without jitter); specular hit distance from one opaque ray query along the mirror
  direction for surfaces with roughness < 0.6; world-to-view and (D3D-convention) view-to-clip
  matrices. Sky: albedo 0.5, normal 0, depth 1e5, hit distance 65504.
- **Jitter.** One Halton (2, 3) offset per frame for the whole image (64 phases); DLSS gets the
  negated offset. The sign was measured: the other three combinations scored 0.2-1.1 dB lower and
  flickered 2-8 times more on a still camera.
- **Preset.** D by default: on the benchmark it beat the driver default F by 1.0 dB (Sponza), 5.1 dB
  (Bistro Exterior), 2.7 dB (Interior) and 1.1 dB (Wine) with lower temporal error, for about
  1 ms more. E flickers least on a still camera. Selectable in the UI and with `--rr-preset`.
- **Cost** (RTX 5060 Ti, 1920x1061): 6.8-7.0 ms per frame with preset D, 5.8-6.0 ms with F.
  Memory: the guide images take 89 MiB including the path tracer's sample image; the process uses
  390-430 MiB less than with the custom denoiser, whose history images are larger.
- **Debug and history.** The custom denoiser's own views (raw, temporal, variance, history,
  motion) switch to the custom path. A reset (lighting, scene or settings change) passes
  `InReset`. DLSS-RR is not bit-identical between two runs (about 56 dB apart); the control audit
  compares its items against that noise floor.

### Custom denoiser (fallback)

The SVGF-style denoiser of Phases 4 and 5 is unchanged by default. Two options were built and
measured on the benchmark, and are off by default because they did not pay for themselves:

- **Separate specular signal** (`--specular-signal 1`, variant `_split`): the light arriving
  through the specular lobe at the camera ray's hit is demodulated by the specular albedo and
  denoised separately - reprojected through the reflected point (mirror hit distance) and
  filtered within a roughness-limited footprint. Exact split (the remodulated sum is the same).
  Result: +0.01 dB on Bistro Exterior and Interior, -0.09 dB on Sponza, for 2.5-5 ms more ray
  dispatch time. These scenes give it nothing to do: 97 % of Bistro Exterior's pixels have
  roughness >= 0.7 and under 3 % are below 0.45.
- **Halton jitter** (`--halton-jitter 1`): +0.02 dB (Sponza) / +0.16 dB (Exterior), slightly less
  temporal error, slightly more still-camera flicker - within noise.

## Image-quality benchmark (Phase 6)

`assets/bench_paths/first_person.txt` is a first-person camera path relative to each scene's
start view (metres scaled by the scene's world scale, 60 frames per second): standing still
(history builds up), walking forward 1.5 m, turning right 40 degrees, a snap turn of 90 degrees
in 6 frames (sudden rotation, large disocclusion), strafing 0.8 m, standing still. Six
checkpoints (walk, turn, 2 and 12 frames after the snap, strafe, still) are compared against
references of the same camera poses accumulated with 2048 samples per pixel (unbiased reference
mode).

- **PSNR / SSIM** of the tone-mapped image (exposure applied), at each checkpoint.
- **Detail**: gradient magnitude of the output over the pixels where the reference has a clear
  edge, divided by the reference's (1 = as sharp, lower = blurred; the 2048-sample reference
  still carries some noise, so absolute values stay below 1).
- **Temporal error**: frames c and c + 1 against their references, mean |change of the output -
  change of the reference| (0..255): flicker, lag and ghosting while moving.
- **Still flicker**: mean frame-to-frame change over the last 60 still frames (0..255).
- **GPU time / VRAM**: averages over the path, excluding the frames that were read back.

Results (RTX 5060 Ti, 1920x1061, 4 bounces, path averages; "custom" is the Phase 5 denoiser):

| Scene | Reconstruction | PSNR | SSIM | Detail | Temporal error | Still flicker | GPU frame | Ray dispatch | Denoise | VRAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sponza | custom, 1 spp | 33.53 dB | 0.836 | 0.295 | 1.88 | 0.094 | 17.1 ms | 14.2 ms | 2.8 ms | 1549 MiB |
| | DLSS-RR D, 1 spp | **36.09 dB** | **0.870** | 0.355 | **1.47** | **0.049** | 21.4 ms | 14.3 ms | 6.9 ms | 1116 MiB |
| | DLSS-RR F, 1 spp | 35.08 dB | 0.861 | 0.364 | 1.57 | 0.055 | 20.5 ms | 14.4 ms | 6.0 ms | 1116 MiB |
| | custom, 2 spp | 32.77 dB | 0.835 | 0.300 | 1.91 | 0.095 | 31.7 ms | 28.8 ms | 2.8 ms | 1549 MiB |
| | DLSS-RR D, 2 spp | 36.55 dB | 0.873 | 0.353 | 1.44 | 0.042 | 36.2 ms | 29.1 ms | 7.0 ms | 1116 MiB |
| Bistro Exterior | custom, 1 spp | 36.97 dB | 0.945 | 0.558 | 1.27 | 0.099 | 23.7 ms | 20.8 ms | 2.8 ms | 2319 MiB |
| | DLSS-RR D, 1 spp | **41.77 dB** | **0.976** | **0.741** | **0.63** | **0.030** | 27.5 ms | 20.6 ms | 6.8 ms | 1928 MiB |
| | DLSS-RR F, 1 spp | 36.71 dB | 0.954 | 0.696 | 1.08 | 0.030 | 26.6 ms | 20.6 ms | 5.8 ms | 1928 MiB |
| | custom, 2 spp | 37.38 dB | 0.949 | 0.557 | 1.21 | 0.089 | 43.4 ms | 40.5 ms | 2.7 ms | 2319 MiB |
| | DLSS-RR D, 2 spp | 42.70 dB | 0.980 | 0.762 | 0.58 | 0.026 | 47.6 ms | 40.6 ms | 6.9 ms | 1928 MiB |
| Bistro Interior | custom, 1 spp | 37.31 dB | 0.937 | 0.456 | 1.25 | **0.040** | 15.9 ms | 12.7 ms | 3.0 ms | 1608 MiB |
| | DLSS-RR D, 1 spp | **41.40 dB** | **0.959** | 0.530 | **0.87** | 0.057 | 20.0 ms | 12.8 ms | 7.0 ms | 1217 MiB |
| | DLSS-RR F, 1 spp | 38.68 dB | 0.951 | 0.537 | 1.05 | 0.042 | 18.9 ms | 12.8 ms | 6.0 ms | 1217 MiB |
| | custom, 2 spp | 37.62 dB | 0.939 | 0.454 | 1.22 | 0.037 | 29.0 ms | 25.8 ms | 3.1 ms | 1608 MiB |
| | DLSS-RR D, 2 spp | 41.85 dB | 0.958 | 0.531 | 0.88 | 0.082 | 33.5 ms | 26.3 ms | 7.0 ms | 1217 MiB |
| Bistro Interior Wine (+3 EV) | custom, 1 spp | 33.68 dB | 0.861 | **0.269** | 1.95 | 0.063 | 15.4 ms | 12.2 ms | 3.0 ms | 1627 MiB |
| | DLSS-RR D, 1 spp | **36.75 dB** | **0.888** | 0.201 | **1.47** | 0.035 | 19.8 ms | 12.6 ms | 7.0 ms | 1236 MiB |
| | DLSS-RR F, 1 spp | 35.63 dB | 0.885 | 0.207 | 1.58 | **0.021** | 18.6 ms | 12.5 ms | 6.0 ms | 1236 MiB |
| | custom, 2 spp | 34.73 dB | 0.875 | 0.252 | 1.84 | 0.055 | 28.3 ms | 25.1 ms | 3.1 ms | 1627 MiB |
| | DLSS-RR D, 2 spp | 37.27 dB | 0.891 | 0.208 | 1.41 | 0.033 | 32.6 ms | 25.4 ms | 7.0 ms | 1236 MiB |

What it shows:

- DLSS-RR D is better than the custom denoiser in every scene on PSNR (+2.6 to +4.8 dB), SSIM and
  temporal error while moving (-22 to -50 %), and also better than the custom denoiser given twice
  the samples at about 1.5 times DLSS-RR's frame time - at equal or lower cost it wins.
- Right after the snap turn (disocclusion) the difference is largest: e.g. Bistro Exterior 2 frames
  after the snap 41.1 vs 37.2 dB, temporal error 0.11 vs 0.58; Wine 37.6 vs 31.3 dB.
- It costs 4-5 ms more per frame than the custom denoiser (6.8-7.0 ms vs 2.7-3.0 ms).
- Exceptions: still-camera flicker in Bistro Interior is higher with DLSS-RR D (0.057 vs 0.040;
  preset F 0.042); the detail measure in the dark Wine scene is lower (0.20 vs 0.27: smoother dark
  areas, part of the custom value there is residual noise).
- Brightness: DLSS-RR's output is 6-9 % darker than the reference in Sponza (mean ratio 0.91-0.94
  at the checkpoints; custom 0.93-0.98) - mostly in the dimly lit corridors (heavy-tailed indirect
  light whose outliers both denoisers suppress) and on tiny bright highlights. In Wine the still
  checkpoint is 8 % brighter. Bistro Exterior / Interior: within 3 %.
- More rays help both: 2 spp adds 0.5-0.9 dB to DLSS-RR at twice the ray cost. With 1 spp the
  custom denoiser even scores lower at 2 spp in Sponza (its variance-guided filter filters less
  when the variance drops).

## Weather, atmosphere and clouds (Phase 7)

**Untested on the GPU.** Phase 7 was built while the GPU had to stay idle; see
[PHASE7_REPORT.md](PHASE7_REPORT.md) for what was verified, and how, and for the runtime tests
still to run. Weather is **off by default**: the HDR environment lights the scenes as before.

Enable it in the developer UI (F10, **Weather** tab) or on the command line:

```bat
bin\sponza_renderer.exe --scene assets\scenes\bistro\Exterior\exterior.fbx --render-mode pt --weather golden_hour_cumulonimbus
bin\sponza_renderer.exe --render-mode pt --weather heavy_rain
bin\sponza_renderer.exe --weather partly_cloudy --weather-time 9.5
bin\sponza_renderer.exe --weather-test        REM CPU-only checks, no window and no GPU
```

| Option | Effect |
|---|---|
| `--weather off` | Start without weather even if the saved settings enable it |
| `--weather <preset>` | Enable weather with a preset: `clear`, `partly_cloudy`, `towering_cumulus`, `golden_hour_cumulonimbus`, `overcast`, `light_rain`, `heavy_rain`, `thunderstorm`, `fog`, `snow`, or a file name from `assets/weather_presets` |
| `--weather-file <file>` | Enable weather from a preset file |
| `--weather-time <h>` | Time of day; the sun follows the clock |
| `--weather-freeze` | No weather animation, for converged reference renders |
| `--weather-test` | CPU-only weather, atmosphere, hydrology and weather-audio checks; exit code 0 = passed |
| `--weather-debug <view>` | Diagnostic view: `cloud_coverage`, `march_steps`, `history`, `volumetric`, `rain_exposure`, `wetness`, `runoff`, `drips`, `sun_transmittance`, `extinction`, `cloud_depth` (also F10 > Weather > Diagnostic view) |
| `--hydrology-scene <file> [scale]` | CPU only: builds the water grid on a scene's geometry, rains for 10 simulated minutes and writes top-down maps `hydrology_<scene>_layers.png` / `_ground.png`; no window, no GPU |
| `--watchdog-test` | CPU only: checks that the main-thread hang watchdog writes a process dump |
| `--gpu-hang-test` | CPU only: runs the GPU-hang handler that a 20 s frame-fence or swapchain-acquire timeout uses; it must log the report and end the process with exit code 70 instead of unwinding (a normal shutdown would wait on the hung GPU without a timeout) |
| `--fps-cap <fps>` | Frame limiter without vsync: 240 by default in interactive runs, off for measurement runs, 0 = off |

### What it does

- **Atmosphere.** Physically based scattering: Rayleigh, Mie (turbidity) and ozone in a spherical
  shell, with a transmittance lookup table and an approximation of multiple scattering. The sun's
  colour and strength come from its path through the air, which is why golden-hour light is golden.
  It also provides aerial perspective, ground fog and crepuscular rays: the haze is lit only where
  the cloud shadow map lets sunlight through, along the sun direction, and the multiply scattered
  light follows the regional cloud cover (so shafts are soft single-scattering beams, not glowing
  columns). Auto exposure meters like a photographer, keyed on the sunlit clouds.
- **Volumetric clouds.** The layered noise model of Horizon Zero Dawn / Nubis:
  - Two weather maps: presence, cloud top, anvil, and per column the cloud base, the local cloud
    type (stratus, stratocumulus, cumulus, cumulonimbus), density and erosion.
  - Regional fields vary the coverage (clear gaps and denser areas), the cloud type around the
    preset's, the cell size and the condensation level. Cumulus come from two cell scales with a
    skewed depth distribution (many shallow clouds, a few towering); stratocumulus are packed
    shallow cells, stratus thin sheets; cumulonimbus walls and anvils from clusters.
  - Height profiles with flat bases and rounded tops.
  - Standardised Perlin-Worley shape noise, eroded by Worley detail: wispy bases, cauliflower tops.
  - Wind drift, wind shear and slow evolution.
- **Cloud lighting.**
  - The sun is filtered by the air at each sample's altitude, so low cloud parts turn orange first.
  - Beer-Lambert cone march toward the sun, a dual-lobe Henyey-Greenstein phase function and
    4-octave multiple scattering.
  - Shaded sides are lit by the zenith sky, which makes them blue-grey.
  - Lightning flashes inside the deck.
- **Rendering.**
  - The camera view is marched at half resolution, a quarter of its pixels per frame, then
    accumulated temporally (history clipped against the fresh samples of a 5 x 5 neighbourhood).
  - Pixels hidden by geometry are skipped.
  - A rotating 256² cube map supplies the path tracer's sky light and reflections.
  - A 40 km cloud shadow map (accumulated over frames in cloud space) shadows the scene in the
    path tracer and lights the haze.
- **Rain, snow and surfaces (path tracer).**
  - Rain occlusion comes from the hydrology grid and follows the wind's slant. Ground under a
    cover takes its water from the sheltered layer of the grid: wet where water flowed in, where
    wind-driven rain or impact spray reached it, dry deeper inside; the wet / dry boundary is
    irregular, not the cover's outline.
  - Porous materials darken and non-porous ones get a smooth water film.
  - Puddles form in real depressions and are smooth water with raindrop ripple rings and flow
    ripples along the runoff; impact rings also appear (weaker) on thin water films and below drip
    lines.
  - Wind-driven rain wets the walls facing into the wind; rivulets run down exposed walls and
    slopes (thin near the top edge, merging further down, fed by rain and by water running over the
    edge above); the lowest ~30 cm of walls wet from the ground at their foot, also under cover.
  - Snow cover builds on up-facing surfaces.
- **Precipitation (both renderers).** Transparent streaks, about as bright as the sky, with
  opacity from drop size and motion blur; never blue. Streaks are occluded by the scene and by
  roofs (slanted with the wind), snow flakes in snow, and drips fall from the edges of covers where
  the hydrology has water running off them.
- **Hydrology.** A 2D grid of the scene's top surfaces plus the ground under covers, simulated on
  a worker thread:
  - Rain wets surfaces, then pools, and water flows downhill between cells - also from open ground
    in under arcades, awnings and balconies, and off roof edges onto the ground below (recorded as
    drips).
  - Wind-driven rain reaches sheltered ground up to cover height x wind speed / fall speed from the
    opening on the windward side; impact spray wets the first ~30 cm under any edge.
  - Authored drains (`assets/weather_config/<scene>_drains.txt`) swallow water up to their capacity.
  - Sun and wind dry the surfaces after the rain.
  - Water volume is conserved; this is tested.
- **Audio.**
  - Rain beds loop over stretches without the thunder claps baked into the recordings.
  - Under cover a muffled sheltered layer takes over, and drains are positional loops.
  - Thunder arrives at distance / 343 m/s, low-passed with distance.
  - The weather's wind drives the wind ambience, and birds fall silent in rain.
  - Missing recordings are listed in the UI and in the report.
- **Presets and transitions.** Ten presets, including the dedicated golden-hour cumulonimbus
  showcase. Transitions blend every parameter in a physically ordered way: clouds build before
  rain, and rain stops before clouds clear. Presets can be saved and loaded from the UI.

**Weather fidelity pass (2026-11-15).** Sky crosshatch fixed (the temporal accumulation did not
accumulate in quarter-rate mode), cloud variety and coverage, god rays (vertical light columns,
undersampled shadow map), placeholder splash rings removed, sheltered ground, runoff and drips,
diagnostic views. Details, measurements and the GPU test plan:
[WEATHER_FIDELITY_REPORT.md](WEATHER_FIDELITY_REPORT.md); before / after images in
`docs/weather_fidelity`. Not run on the GPU yet.

`build\dev\bin\weather_preview.exe` is a CPU port of the sky and cloud shaders that renders
presets to PNG without a GPU. It produced every image in `docs/phase7` and was used to tune the
look against the reference photographs.

### Weather lighting overhaul (2026-11-23)

The atmosphere, the clouds and the scene are now lit as one system; no weather sets a colour or a
brightness factor. Details, validation and the remaining approximations:
[WEATHER_LIGHTING_REPORT.md](WEATHER_LIGHTING_REPORT.md).

- **One extinction model.** `airAt()` (weather_common.glsl) holds molecules, aerosols, ozone,
  mist and falling rain / snow. The sky march, the aerial perspective of geometry, the
  transmittance LUT (the sun's colour and strength) and the CPU's sun all use it. Rain extinction
  comes from the Marshall-Palmer drop size distribution (2.1 /km at 16 mm/h, visibility ~1.8 km),
  snow from the Gunn-Marshall distribution. The precipitation presets' fog is mist only.
- **The sun through the clouds.** Beer-Lambert cone march near each cloud sample, then the
  statistical transmittance of the rest of the path through the layer (up to hundreds of km at a
  low sun). It uses a binary Markov mixture of cloud and gaps, with the cloud fraction, chord and
  extinction measured per altitude from the real density field (`cloud_layer.comp`, on the sun
  side of the camera). The cloud shadow map stores the whole path. Before, the march stopped after
  ~3-11 km (clouds) or 30 km (shadow map), so a dawn sun shone under any storm deck.
- **Diffuse light.** Two-stream transmittance (1 + 3/4 (1 - g) tau)^-1 of the optical depth above a
  cloud sample, with a 3D escape factor for finite clouds. Deck bases are lit by what the deck
  transmits. Closed decks (local cover -> 1) are deep nimbostratus-like layers, not thin sheets.
- **Measured sky light.** `sky_lighting.comp` projects the rendered sky cube onto spherical
  harmonics every frame. The haze's higher scattering orders, the clouds' ground bounce, rain
  drops, the ground and the rasterizer's diffuse light all use it, so a dark deck darkens
  everything under it. The removed heuristics include multiple scattering at 10 % of the sun's
  light under any cloud, and a 5 % regional sun floor. A readback feeds the CPU (exposure,
  drying, UI).
- **Both renderers.** Path tracer: the sun times the cloud shadow map (whole path), sky light from
  the cube. Rasterizer (PBR shading with weather): new `mesh_pbr*_wx` variants bind the weather set.
  They give a cloud-shadowed sun, SH sky light, reflections from the sky cube's mip chain and wet
  surfaces. Before, the rasterizer kept the HDR environment's lighting under any weather.
- **Scene lanterns under weather.** Lights without an authored intensity (all Sponza lanterns) use
  a photometric 600 lm default (`weather.lantern_intensity` 0.009, F10 > Weather > *Scene
  lanterns*). The non-weather default (6, ~32,000 cd in the weather's absolute units) outshone the
  daylight under a storm deck. The rasterizer also estimates sky visibility from the hydrology
  roof test.
- **Exposure** is separate from the physics. `exposure_adaptation` (default 0.35) is the share of
  a change in illuminance that auto exposure compensates, so storms stay darker than a clear day.
  The meter keys on sunlit surfaces the camera can see, or on the deck itself under overcast.
- **Debug controls:** F10 > Weather > *Lighting diagnostics* shows solar elevation, direct sun,
  cloud beam transmittance, cloud optical depth, diffuse sky light, extinction / visibility,
  rainfall and exposure. The same values go to the log every 10 s. The diagnostic views
  `sun_transmittance`, `extinction` and `cloud_depth` were added. `weather_preview` prints
  `DIAG` / `HDR` lines and takes `--sun-elevation`, `--sun-azimuth`, `--rain` and `--coverage`.

### Night sky, astronomy and calibrated lights (2026-11-23)

Details and validation: [NIGHT_SKY_REPORT.md](NIGHT_SKY_REPORT.md).

- **Astronomy** (`src/weather/astronomy.*`): absolute UTC from the weather's date and clock and the
  observer's latitude, longitude and elevation. Sun and Moon come from Meeus' algorithms
  (precession, nutation, topocentric Moon, refraction, libration), checked against his worked
  examples to <= 0.002 deg. **World frame: north = -Z, east = +X** (it was mirrored before).
- **Moon:** the true size and phase. The NASA LROC / LOLA textures are aligned with libration and
  the axis' position angle, with Lommel-Seeliger shading anchored to the lunar phase law, plus
  earthshine. It is a second celestial light: it lights the clouds, haze and scene, and casts the
  shadows when it is the brighter one.
- **Stars and Milky Way:** 9096 Bright Star Catalogue stars as splatted points. The NASA Deep Star
  Maps Milky Way is calibrated and has the catalogue stars removed. Both are rotated by sidereal
  time and dimmed by the same air and clouds as everything else.
- **Light pollution:** a Bortle class sets an artificial light field that the real air scatters, so
  haze, rain and cloud bases react to it. Airglow is included.
- **Exposure:** a GPU scene meter plus a dark-adaptation curve (full Moon ~ EV +12.5, limit EV 16),
  and an optional night-vision (mesopic) response in the tone mapper.
- **Scene lights in photometric units:** lights without an authored intensity are 600 lm lamps
  (`lights.lamp_lumens`; the old default was ~32,000 cd per Sponza lantern). glTF candela are
  converted, attenuation follows the inverse square law, and Bistro's shop signs are set to
  500 cd/m^2.
- **Assets:** `assets/sky` holds the original files; run `build\devin\sky_assets.exe assets/sky`
  to regenerate `assets/sky/generated` (CPU, ~7 s).
- **UI and views:** F10 > Weather > *Night sky*. Diagnostic views `stars`, `milky_way`, `moon`,
  `skyglow`, `direct`, `indirect`. Set the date / place for runs with `--weather-file` (keys `year`,
  `month`, `day`, `time_of_day`, `utc_offset`, `latitude`, `longitude`, `observer_elevation`,
  `bortle`, `skyglow_scale`, `skyglow_temperature`).

### Atmosphere, sky and cloud overhaul (2026-12-02)

Full details are in [ATMOSPHERE_OVERHAUL_REPORT.md](ATMOSPHERE_OVERHAUL_REPORT.md). In summary:

- **Atmosphere:** physically based, following Hillaire 2020, on a spherical planet. Spectrally integrated
  transmittance LUTs (48 wavelengths, CIE 1931 into sRGB; plus a Rayleigh-weighted LUT), a multiple-scattering
  LUT Psi_ms, clear-sky light LUTs, and a sky-view LUT for the air behind the clouds. Aerosols follow the
  Angstrom law; the Earth's shadow has a penumbra.
- **Clouds:** up to 4 independent layers (primary, mid-level altocumulus/altostratus, volumetric cirrus). Each
  has its own weather map, wind drift and shear, anisotropic domain-warped noise, rolls in the base, and an
  optional deck edge.
- **Cloud lighting:** approximate Mie droplet phase function, inter-layer shadows from the large-scale
  distribution, a two-stream cascade between layers, beams entering through the base (lit twilight undersides),
  and blue-noise sampling.
- **Run:** `--weather twilight_deck` is the preset modelled on the reference photographs (sun 1 degree below
  the horizon). `--sky-quality low|medium|high|ultra|reference` (also in F10 > Weather) picks the quality;
  `reference` is full resolution with explicit integration.
- **Compare:** `sky_compare` compares renders with photographs statistically (CIELAB colour distance, palette
  shares, band anisotropy, vertical profile) and makes contact sheets.
- **Tested** on the GPU in raster mode only; the path tracer was not run with the overhaul.

## Volumetric fire, smoke and camera lens (2026-12-11)

Fire is a GPU combustion simulation, or an OpenVDB / NanoVDB sequence (Blender Mantaflow, Houdini), ray marched
with blackbody emission and smoke scattering. It lights the scene in every mode; the path tracer also gives it
traced shadows and reflections. Edit emitters in the developer UI (F10).

| Option | Effect |
| --- | --- |
| `--fire <file\|preset\|off>` | A `.fire` emitter file, or `campfire` `torch` `bonfire` `blaze` `smoke` |
| `--fire-vdb <path>` | A VDB file or folder of frames (`--fire-vdb-y-up` for Houdini) |
| `--fire-at <x> <y> <z>` | Position of that fire |
| `--fire-quality <preset>` | `low` `medium` `high` (default) `ultra` `cinematic` |
| `--fire-bake <folder>` | Write the simulated fire as a VDB sequence |
| `--optics`, `--bloom`, `--lens-flare`, `--white-balance` | Camera lens effects |
| `--tonemapper <name>` | `agx` keeps the colour of flames best; the default is `aces` |

Demo scene: `assets/test_scenes/fire_demo/fire_demo.gltf` (written by `tools/make_fire_demo_scene.py`). Cameras 1-3.

Limits: in raster mode fire lights cast no shadows; smoke receives no bounced light; the tint of glass in front
of a fire is ignored. The Windows build of this feature was ported from Linux and has not been built yet.

## Alpha-masked geometry

All four alpha tests use one definition - base colour texture alpha x material factor x vertex
colour alpha (when vertex colours are on), compared with the material's cutoff: the main pass,
the alpha-tested shadow map pass, the ray queries of ray-traced shadows and the path tracer's
any-hit shader. Blended surfaces are blended in the rasterizer and stochastically transparent
in the path tracer; neither casts shadows. Radiance rays resolve the alpha texture at the ray
cone's mip level, close to what the rasterizer samples; shadow rays use the top mip.

Sponza has no alpha-masked material, so there is a dedicated test scene generated by
`tools/make_alpha_test_scene.py` into `assets/test_scenes/alpha_test/` (glTF + PNGs, no
third-party modules): a floor, a wall, a masked panel with round holes, a masked panel whose
texture is opaque but whose vertex alpha falls from 1 to 0 (its right half must disappear),
a blended panel, an emissive panel and a sun. `--alpha-test` renders it and compares:
albedo raster vs path traced 40.2 dB PSNR / SSIM 0.985 / mean ratio 1.0003, sun visibility on
the floor with shadow maps vs ray queries SSIM 0.983 / mean ratio 0.9996 (0 Vulkan validation
errors).

## Parallax occlusion mapping

Rasterizer only. A material takes part only if it has an explicitly assigned height map.
Sponza ships none, and normal maps are never used as height data (an image that looks like a
tangent-space normal map is refused).

Height maps are assigned without touching the original assets:

- **Parallax Mapping tab:** pick a material, type an image path, *Assign*.
- **Command line:** `--height-map <material>=<image>[,<scale>]` (repeatable).
- **Sidecar file:** `--height-maps <file>`, a text file with one assignment per line:

  ```text
  # material = image [scale]      (white = high, black = deep; scale multiplies the height scale)
  floor_01 = heights/floor_01_height.png
  wall_02  = heights/wall_02_height.png 0.5
  ```

- **Test material:** `--pom-test-material <material>` (or the tab) replaces one material by a
  generated paving-stone material with base colour, normal and height maps derived from the
  same height field.

The implementation is steep parallax mapping with a layered march and linear interpolation of
the last two layers:

- the layer count adapts to the viewing angle between the configured minimum and maximum;
- the height scale is in metres and is converted per material using its measured texture
  density, so the same setting gives the same relief on every surface;
- the march runs along the texture's own u and v directions solved from screen-space
  derivatives, so it is correct for either bitangent handedness;
- texture lookups of height-mapped materials use the derivatives of the undisplaced UV (no mip
  seams where the displacement jumps);
- optional self-shadowing marches towards the sun;
- the effect fades out with distance; clamped samplers clamp the displaced UV;
- presets Low / Medium / High / Ultra set the layer counts (4-16, 8-32, 16-64, 32-128); every
  value can be overridden.

Limitations: the geometry stays flat. Silhouettes, the depth buffer, shadow maps, ray-traced
shadows and the path tracer see the undisplaced surface. Materials carry the height texture
and scale, which is what a later displacement or tessellation path needs.

## Debug views

F3 cycles through them; the Debug Views tab explains each one. Phase 3 added: ray-traced
shadow visibility, shadow difference (shadow maps vs. ray traced), ray count, path tracer
sample count, parallax height and parallax UV displacement. Phase 4 added the reconstruction
views: raw samples, temporal accumulation, variance (relative noise of the accumulated mean),
history length and motion vectors; *Lit* is the denoised result.

Phase 5 added depth (both renderers), direct lighting, indirect lighting and acceleration
structure instances (path tracer). Each view is produced by the rasterizer, the path tracer or
both; the UI lists the others disabled with "(raster only)" / "(path tracer only)", F3 skips
them, and a view the active renderer cannot produce renders *lit* with a note in the overlay
(before Phase 5 such views silently showed the lit image while claiming to be a debug view).

Vulkan has no portable counter for BVH traversal steps, so there is no traversal-cost view.
The ray count view and the overlay's rays per pixel are the closest real measurements.

## Profiling ray tracing

- GPU scopes: *Path Tracing* with *Ray Dispatch* and either *Accumulation* (reference) or
  *Denoise Temporal*, *Denoise Variance*, *Denoise A-Trous 1..n*, *Denoise Composite* and *TAA*
  (reconstruction) inside it.
- The denoiser counts, on the GPU, surface pixels and pixels whose history was reused, and the
  sum of history lengths (read back two frames later, no stall); the UI and `BENCHMARK` lines
  show reuse, disocclusion and mean history.
- Acceleration structure builds are timed with GPU timestamps (BLAS build, compaction, TLAS
  build) and shown in the Ray Tracing tab.
- Ray-queried shadows and parallax mapping run inside the scene pass and cannot have a scope of
  their own. The *Measure ... cost (A/B)* buttons render the variants one after the other and
  report the difference of the measured GPU frame times.

## Shader variants

The path tracer's ray generation shader is compiled with and without shader execution
reordering, and with and without environment sampling (that pipeline is created the first
time environment sampling is enabled), with and without transmission (`TRANSMISSION`, used
when the scene has a transmissive material) and with and without the experimental emissive RIS
(`RIS_SAMPLING`): 16 variants, each pipeline built when first needed. Code that is compiled in
costs registers even when it never runs - the glass code alone made Sponza (no glass) 19-27 %
slower before the variants existed. The shadow pass has a separate vertex shader for
alpha-tested casters, so opaque casters do not fetch vertex colours.

Phase 7 adds a weather dimension (`WEATHER`, file suffix `_wx`): only that variant contains the
sky cube lookups, cloud shadows, wet-surface shading and the scene-distance output for the weather
composite, so the path tracer without weather compiles exactly as before. That makes 96 ray
generation shaders on disk; pipelines are still built only when first needed.

The scene fragment shaders are compiled in four variants: plain, with ray queries
(`RAY_TRACING`), with the parallax march (`PARALLAX_MAPPING`), and with both. Each frame binds
the leanest variant that covers what it does. Code that is compiled in costs time even when no
fragment runs it (on Sponza at 1080p: 0.06 ms for ray queries and 0.14 ms for parallax mapping,
of a 1.2 ms scene pass), so a frame with shadow maps and no height-mapped material renders
exactly as fast as it did before ray tracing and parallax mapping existed.

## Measured performance

RTX 5060 Ti 8 GB, release build, 1920x1061 (a 1920x1080 window's client area), vsync off,
overlay off, 2048 px BC7/BC5 textures, PBR shading, 480 frames after a 120-frame warm-up.
GPU time per frame:

| Configuration | GPU ms |
| --- | --- |
| Path tracer + reconstruction (default), 1 spp, 4 bounces, camera panning, camera 0 / 1 | 15.43 / 15.69 |
| ... still camera, camera 0 / 1 | 16.78 / 16.57 |
| ... Low / High denoiser quality, panning | 14.92 / 17.31 |
| ... without shader execution reordering, panning | 18.57 |
| ... with environment sampling, panning | 20.87 |
| ... at 1280x720, panning | 7.20 |
| Path tracer, reference accumulation, 1 spp, 4 bounces | 14.47 |
| Rasterizer, cascaded shadow maps (default) | 3.26 |
| Rasterizer, ray-traced shadows, 1 hard ray | 2.32 |
| Rasterizer, legacy shading, no shadows, environment or FXAA | 1.02 |

Reconstruction passes at 1920x1061 (panning): temporal 0.58 ms, variance 0.16 ms, five 3x3
a-trous iterations 0.23-0.24 ms each, composite 0.09 ms, TAA 0.13 ms - 2.15 ms in total.
CPU work is 0.1-0.25 ms per frame in every configuration.

GPU memory: the renderer allocates 747 MiB in raster mode (nothing for the path tracer), 814
MiB with reference accumulation (+68 MiB) and 1076 MiB with reconstruction (+329 MiB path
tracer and denoiser images); the process uses 1451 MiB of the 7328 MiB budget.

### Phase 5 before / after

Same machine, 1920x1080 window, default settings of each mode, still camera at the scene's
start view, release builds of the Phase 4 code (before) and the Phase 5 code (after).
Frame = GPU frame time, ray = the path tracer's ray dispatch:

| Scene | Raster frame | Path traced frame | Path tracer ray dispatch |
| --- | --- | --- | --- |
| Sponza | 3.29 -> 3.31 ms | 16.78 -> 17.47 ms | 14.58 -> 14.74-14.97 ms * |
| Bistro Exterior | 1.97 -> 2.11 ms | 18.15 -> 21.12 ms | 16.09 -> 19.05 ms |
| Bistro Interior | 1.35 -> 1.23 ms | 13.38 -> 14.96 ms | 10.95 -> 12.57 ms |
| Bistro Interior Wine | 1.27 -> 1.09 ms | 12.38 -> 14.19 ms | 10.04 -> 11.83 ms |

\* measured after the final payload change (the full-frame benchmark ran just before it: 15.18).
The Bistro scenes now trace glass (windows, bottles, glasses, the wine) instead of treating it
as opaque: more rays continue through the scene, hence the higher cost. Denoise + TAA stays at
2.0-2.4 ms; CPU time per frame 0.2-0.25 ms; process VRAM +7-8 MiB (the larger material table
and the extra pipelines). Raster frustum culling, on / off: Sponza 3.26 / 3.67 ms, Bistro
Exterior 1.93 / 3.05 ms, Interior 1.32 / 1.39 ms, Wine 1.24 / 1.46 ms. The path tracer does no
frustum culling on purpose (off-screen geometry casts shadows and shows in reflections); the
overlay and the UI said otherwise before Phase 5 (they showed the raster draw counts and culling
controls in path-tracing mode). Audio propagation costs 1-8 ms of worker-thread CPU per second.

Measured and not adopted: emissive RIS (16 candidates; wine bar PSNR 36.30 -> 36.71 dB at 12.7
-> 19.2 ms per frame, Sponza no gain), Russian roulette from bounce 1 or 3 instead of 2 (worse
quality per millisecond in at least one scene each).

## Exploration and audio

### Exploration mode

The camera becomes the eyes of an invisible capsule (radius 0.30 m, 1.78 m tall, eyes at
1.65 m) on a collision world built from the scene's opaque triangles (a BVH; alpha-masked and
blended surfaces such as foliage and glass are left out). The simulation runs at a fixed 120 Hz
with interpolation, so it does not depend on the frame rate: acceleration and deceleration,
walking 1.6 m/s, sprinting 2.4 x, crouching (smooth, only stands up where there is headroom),
jumping (one impulse, no jumps in the air), gravity, steps up to 0.35 m climbed and descended
with the camera easing over them, slopes up to 46 degrees, and walls and ceilings stopping the
capsule. Optional subtle head bob follows the gait. A player who falls out of the world returns
to the last place stood on. When the default view of a scene is not above walkable ground (the
Bistro's bounds reach below the street) the view starts at a spawn point on the main walkable
level. Walk speed, sprint speed, mouse sensitivity, camera height, head bob, jump strength and
gravity are in the developer UI's *Exploration / Audio* tab and saved in the settings file.

**Scene scale.** Imported maps do not all honour their unit metadata: the Bistro files say
metres, but their chairs are 1.64-1.70 m tall and their doors 4 m, and `BistroInterior.fbx` is
modelled about 1.46 x smaller than `BistroInterior_Wine.fbx`. The world scale of each scene is
measured from its chairs (median height against a 0.9 m chair; within 15 % the file's units are
trusted) and logged - Bistro Exterior 1.82, Interior 1.29, Interior (wine) 1.88, Sponza 1 - or
set in `assets/scene_config/<scene>.txt` (`world_scale = x`). The whole player is scaled by it
(capsule, eye height, step height, speeds, gravity, stride), so the eyes are 1.65 real metres
above the floor in every map.

Scenes can be switched at runtime in that tab (Intel Sponza and the Bistro files found in
`assets/scenes/Bistro_v5_2`); audio keeps playing while the next scene loads.

### Audio

miniaudio (vcpkg) plays everything; files are decoded once on a worker thread at start-up
(WAV, MP3, FLAC and OGG Vorbis - most of the provided recordings are MP3 and play as they are),
never while rendering. Five buses (ambience, birds, footsteps, wind, buffeting) feed the master
volume; each has a level meter in the developer UI that shows what it actually delivers to the
mixer, and the log reports these levels every 10 s and at exit.

- **Birds:** emitters above rooftops and in tree canopies, placed from the scene geometry
  (downward rays find roofs well above the walkable level; materials named like trees or
  foliage give canopies) or read from `assets/audio_config/<scene>_emitters.txt`. Each calls at
  random intervals: a 1.6-4.2 s excerpt of a bird recording, high-passed at 1.2 kHz (the
  recordings also carry traffic and wind), chosen where the recording is active, with random
  pitch and level. 3D: full level within 8 m, inverse distance beyond, panned by direction.
  A call counts as blocked only when none of three points around the bird is visible (sound
  bends over roof edges); blocked calls play at half level, never silent. At most three calls
  overlap.
- **Ambience:** a continuous stereo bed (a recording in `ambience/traffic|city|nature`, or else
  the longest bird recording - a city park). An open-air layer outdoors and a muffled
  (low-passed) layer indoors crossfade with the listener's surroundings over about 1.5 s;
  outdoors means open sky straight above (steep upward rays), so a street between tall houses
  is outdoors and an arcade is not.
- **Environmental wind:** wind recordings without "mic" in the name, or - as now - derived from
  the microphone wind recording: band-limited to the airy 250-2500 Hz whoosh, its bursts evened
  out, decorrelated left/right. Its level follows a gust model (slowly wandering base strength,
  random gusts that swell over 1.5-3 s, hold and die away), leans towards the side the wind
  comes from, and drops behind buildings (rays upwind and over the rooftops) and indoors, where
  only a faint muffled layer remains.
- **Microphone buffeting:** wind hitting the virtual camera's microphone - a listener effect,
  not a 3D sound. A sub-140 Hz rumble and a 150-900 Hz flutter layer from the microphone
  recording, gated: it starts only when the airflow at the microphone (gust strength x wind
  speed, minus the listener's own motion, x facing into it x exposure) passes a threshold, and
  then comes in irregular bursts. Facing away from the wind, sheltered or indoors it stays off.
  Own volume, intensity and on/off switch.
- **Footsteps:** the walking recordings are cut into single footfalls (one footfall per slice,
  checked: a second transient rejects or shortens the slice; tail cut at the noise floor;
  80 Hz-9 kHz; normalised). Per surface one recording is used, so the shoes and the room do not
  change from step to step. The character controller's gait (a step every stride length, which
  grows with speed) triggers them: a random footfall without immediate repeats, slight pitch
  and level variation, played attached to the listener at the ground under the camera, a little
  left or right for the alternating feet. Nothing plays while standing still or in the air.
  Sprinting reuses the same samples (faster from the gait, a little louder and higher, slight
  timing jitter); a jump plays a quiet push-off; a landing reuses a footfall, low-passed,
  pitched down and scaled by the impact speed (two feet for bigger drops).
- **Propagation (Phase 5).** A probe at the listener every 0.25 s on a worker thread (the
  collision world's BVH, never per frame): 40 rays over the upper hemisphere and the horizon
  with one mirror reflection measure the *connection to the outdoors* - an open square ~1, a
  street under an archway or awning stays connected, a sealed room 0. A roof overhead alone no
  longer means "indoors" (before, standing under an archway silenced birds, traffic and wind).
  Points where those rays escape, and points above them, are the openings sound from outside
  comes through. Each calling bird gets a path: direct; through up to four surfaces
  (per-material transmission and low-pass from material names: glass, foliage, fabric, wood,
  metal, masonry); or diffracted via an opening, a point above the bird or a raised midpoint
  (loss and treble roll-off grow with the detour, and the call then seems to come from the
  opening). Every voice runs through its own low-pass (gliding cutoff, no clicks); levels and
  apparent positions are smoothed. Buffeting depends on the upwind exposure only (wind itself),
  independent of how audible birds or traffic are. Glass and foliage count for sound rays; the
  player walks through them. Cost: about 450-550 rays and 1-8 ms of worker-thread CPU per
  second.
- **Indoors** (no connection to the outdoors, or inside an `indoor` box of
  `assets/audio_config/<scene>_zones.txt`) all outdoor sound fades out over about 2-3 s: birds,
  ambience, wind; buffeting is off. The restaurant scenes are quiet apart from footsteps (the
  engine has no reverb, so none is added). Zones are provided for both restaurant scenes.
- **Surfaces** come from the material under the feet (names containing wood, tile, gravel,
  grass, dirt, concrete, stone, pavement, ...), with a configurable fallback, overrides in
  `assets/audio_config/<scene>_surfaces.txt` (editable from the UI), and the nearest surface
  that has recordings when one has none (tile -> concrete, grass -> dirt). The restaurant floor
  (modelled as hexagonal tile) plays wood through the provided `*_surfaces.txt` overrides.
- **Wind settings** (direction, speed, gustiness, gust frequency) are a static
  `audio::WindParameters` for now, meant to be driven by a weather system later.

### Audio folder

`assets/audio` next to the executable or in the source tree (or `--audio-dir`). Files are found
by folder, any depth; nothing else about their names is assumed:

```text
assets/audio/
  ambience/birds/        bird recordings: calls (and the ambience bed if nothing better exists)
  ambience/wind/         *mic* in the name: microphone wind (buffeting; environmental wind if
                         there is no other wind recording); anything else: environmental wind
  ambience/traffic|city|nature/   outdoor ambience beds
  ambience/night/        reserved (not used yet)
  ambience/leaves|door(s)|machinery|objects/, environment/...   discovered, not used yet
  footsteps/<surface>/   (also character/footsteps/<surface>/) concrete, wood, gravel, grass,
                         dirt, tile - continuous walking recordings are fine
  player/movement|clothing/, character/clothing/   discovered, not used yet
```

Every file is listed in the log and in the UI with what it is used for, or why it failed (for
example "the file is empty", "not a readable WAV, MP3, FLAC or OGG Vorbis file"). A missing
folder, missing categories or broken files never stop the engine; the log ends with the sounds
that still need recordings. With the current assets these are: grass and tile footsteps
(dirt and concrete play instead), a dedicated environmental wind recording, a traffic / city /
nature ambience (a bird recording stands in) and leaves.

## Layout

```text
src/
  core/      logging, assertions, window, math, parallel-for, settings file,
             application loop, developer UI panels (application_ui.cpp)
  camera/    free-fly camera
  explore/   collision world (BVH, ray and capsule queries), first-person character controller
  audio/     miniaudio engine wrapper (buses, voices, meters, offline mix), asset discovery and
             decoding / DSP, scene audio (birds, ambience, wind, buffeting, footsteps),
             weather audio (rain beds, shelter, drains, thunder)
  weather/   weather parameters and presets, transitions, sun, lightning, CPU atmosphere model,
             hydrology (surface water grid, worker thread), CPU-only weather test
  scene/     CPU scene description, glTF and FBX loaders, texture processing (mips, BC7/BC5, DDS, cache),
             material overrides (height maps, test material)
  renderer/  Vulkan context, swapchain, GPU resources, pipelines, GPU scene, shadow maps,
             environment maps, acceleration structures, path tracer, denoiser, light sampling
             tables, post processing, frame rendering, render settings
  debug/     CPU/GPU profilers, debug markers, debug draw + Vulkan backend, debug font,
             performance overlay, Dear ImGui integration, image metrics (PFM, relMSE, SSIM)
shaders/     GLSL, compiled to SPIR-V at build time
             pbr_brdf.glsl     the BRDF shared by the rasterizer, the IBL precomputation
                               and the path tracer
             surface.glsl      material evaluation, parallax mapping, sun shadows
             rt_scene.glsl     geometry access for ray hits
             pt_lights.glsl    light sampling tables (emissive triangles, environment)
             pathtrace.*       path tracing pipeline stages; pt_accumulate.comp
             denoise_*.comp    spatiotemporal reconstruction passes
             weather_common.glsl, clouds.glsl, sky_common.glsl, weather_surface.glsl
                               atmosphere, cloud density / lighting, sky integration, wet surfaces
             weather_*.comp, sky_*.comp, cloud_shadow.comp
                               transmittance LUT, noise, weather map, cloud shadows, sky, composite
tools/       make_alpha_test_scene.py (generates assets/test_scenes/alpha_test),
             weather_preview/ (CPU reference renderer of the weather sky)
assets/      test scenes, audio/ (recordings), audio_config/ (per-scene emitters and surfaces),
             weather_presets/ (preset files), weather_config/ (per-scene drainage points)
third_party/imgui_backends/   Dear ImGui Vulkan backend (vendored, unmodified, built with volk)
```

The log is written to `bin\sponza_renderer.log` as well as the console.

## Crash diagnostics

Added after two system crashes on 2026-11-14 (see
[CRASH_INVESTIGATION_REPORT.md](CRASH_INVESTIGATION_REPORT.md)). None of it has run on the GPU yet.

- **Logs survive a crash.** `sponza_renderer.log` (next to the executable) is no longer
  overwritten: the five previous runs are kept as `sponza_renderer.prev1.log` .. `prev5.log`.
  Every line is handed to Windows as it is written, and errors are forced onto the disk.
- **Status trail.** Every 2 s one `[TRAIL]` line is committed to the disk: scene, renderer,
  resolution, vsync, samples, weather, frame and GPU times, VRAM, error counts. After a hang or
  power loss the log shows what the engine was doing within the last 2 s.
- **Crash detection.** `sponza_renderer.log.running` exists while the engine runs. If it is still
  there at the next start, the previous run never shut down: its log is kept for good as
  `sponza_renderer.crash-<date>-<time>.log` and the new log says so.
- **GPU hang report.** With `VK_NV_device_diagnostic_checkpoints` (NVIDIA), every GPU pass leaves
  a named checkpoint. On a device loss, or when the GPU does not finish a frame within 20 s, the
  log names the last pass the GPU reached.
- **GPU overload guard.** A frame that takes over 1 s to submit and present is logged (Windows
  resets the graphics driver when a GPU job runs for about 2 s). After three such frames in a row
  the path tracer is replaced by the rasterizer, and if that does not help the weather is switched
  off. Both are logged as errors and shown in the scene status; measurement runs only warn.
- **Invalid rays are never traced.** Every ray's origin and direction are checked before tracing;
  a path with a NaN or infinite ray ends. Water-grid values are sanitised on the CPU and again in
  the shader.
- **Main-thread hang watchdog** (2026-11-15, after a run stopped responding without any warning in
  its log). The main loop names each stage it enters (window events, update, fence wait, image
  acquire, command recording, submit, present); when no frame completes for 10 s the log names the
  stage and a process dump `sponza_renderer.hang-<date>-<time>.dmp` (thread stacks, ~0.1-5 MB) is
  written next to the log, once per run. Scene loads pause it; the program is not terminated.
  Since 2026-11-16 it also covers start-up (device creation, pipeline compiles) with a 120 s limit.
- **Crash line.** If the process crashes (for example inside a driver DLL), one `CRASH:` line with
  the exception, the module + offset it happened in and the current stage is written to the log
  before Windows Error Reporting writes its dump (`%LOCALAPPDATA%\CrashDumps`).
  `--crash-reporter-test` checks it (CPU only, exit code 75).

### GPU breadcrumbs (2026-11-16)

NVIDIA's diagnostic checkpoints returned nothing at every GPU hang so far, so no log could name the
pass that stopped. With `VK_AMD_buffer_marker` (offered by NVIDIA), every profiler zone makes the GPU
write the frame's sequence number into host memory when it reaches the zone and when the zone's work
has completed (`src/renderer/gpu_breadcrumbs.*`). At the first 2 s frame-fence timeout (the GPU is
still inside the stuck pass) and in the device-loss report the log prints, for example,
`frame 77253: GPU STOPPED IN 'Path Tracing' > 'Ray Dispatch' | still running: ... | completed: 1 of 5 |
not started: DLSS Ray Reconstruction, ...`. `--gpu-breadcrumb-test` checks the report (CPU only).

### Bistro glass and bottles (2026-11-16)

Bistro's bottles, menu sign and frosted panes are thin glass (inferred from their names: FBX has no
transmission) with roughness 0.74 from their `_Specular` maps; the bottle glass is nearly black (base
colour 0.12 sRGB). They rendered as wall-coloured speckles: on rough glass a sampled direction that
leaves on the wrong side of the surface ended the path *before* the camera hit was recorded as the
pixel's primary surface, so for ~1/4 of the bottle's pixels the DLSS-RR guides said "sky" (far depth,
grey albedo, no normal) and DLSS drew the background there (a capture of the 10-minute test showed
24 % of the bottle's pixels at exactly the wall's colour). The path now ends after the primary surface
is recorded (`glassAbsorbed` in `shaders/pathtrace.rgen`). Separately, the reflection of rough glass at
the camera hit is estimated at every pixel with one extra ray weighted by F, instead of being chosen
for ~4 % of the pixels at full weight (less noise; it did not cause the speckles).
`--glass off` loads FBX scenes without the name-based transmission (glass and bottles opaque, as
authored), for A/B runs; `--scene-validate <file> glass-off` checks that on the CPU.

### Ray tracing compile guard (2026-11-16)

On NVIDIA driver 621.24 every start crashed inside the driver's ray tracing compiler
(`nvgpucomp64.dll`) while it compiled the path tracing pipeline with shader execution reordering
(SER), in release and development builds, with and without the validation layer. The same SPIR-V
passes spirv-val and compiled on driver 610.88. A crash inside the driver cannot be survived
in-process, and a failure in optional ray tracing must not stop the engine, so
(`src/renderer/rt_compile_guard.*`):

- **Check process.** The first time a GPU + driver + shader build is seen, a hidden copy of the
  engine (`--rt-probe`, its own log `sponza_renderer.rt-probe.log`) compiles the path tracing
  pipeline first. If it crashes, hangs (180 s) or fails, the next configuration is checked:
  SER -> without SER -> path tracing off (rasterizer with ray-traced shadows). Adds a few seconds to
  that first start only.
- **Compile marker.** Every in-process ray tracing compile (including variants created on first use
  mid-session) writes `gpu_pipeline_compile.inprogress` first and removes it afterwards; a marker
  found at the next start records that configuration as crashed.
- **Remembered** in `gpu_compat.ini` next to the executable, keyed by GPU, driver version and a hash
  of the shader files: a driver update or shader change is checked again. Every start with a
  configuration turned off logs an error saying why, and the developer UI (F10, Ray tracing) shows it.
- A SER variant that returns a Vulkan error mid-session is replaced by the non-SER path tracer on the
  spot. A path tracer that fails to initialise leaves the engine running with the rasterizer.

| Flag | |
|---|---|
| `--rt-compat-reset` | forget the recorded results and check every configuration again |
| `--no-rt-probe` | compile unverified configurations in-process (protected by the marker only) |
| `--no-ser` | never use SER (existing flag) |
| `--rt-guard-test` | CPU only: 46 checks of the decisions, file formats and the child-process handling (with a stand-in child, no Vulkan) |

## Known limitations

- Two system crashes (display signal lost, then a hard hang) happened while the engine was running
  on 2026-11-14, each leaving a Windows GPU-timeout dump. The cause is not identified; see
  CRASH_INVESTIGATION_REPORT.md. The engine must not be considered stable until the staged
  runtime tests in that report have been run.

- Weather (Phase 7) has not been run on the GPU: it compiles, the CPU checks pass and the CPU
  preview renders, but GPU timings, validation and the in-engine look are unverified. See
  PHASE7_REPORT.md for the full list. In short:
  - The rasterizer gets the sky, clouds, sun, aerial perspective and precipitation, but no cloud
    shadows or wet surfaces, and its ambient light still comes from the HDR maps.
  - No drains are authored for the bundled scenes: roof runoff stays on the ground, so after a long
    heavy rain water spreads far under level arcades (`--hydrology-scene` shows how far).
  - Several weather recordings are missing (light rain, rain on concrete / metal / glass /
    rooftops / puddles, wind gusts, storm-drain inflow).
  - Rain streaks use a 4x visibility boost over the photometric estimate (adjustable).
  - The showcase preset clears the air within 9 km of the observer: a composition control, not
    physics.

- DLSS Ray Reconstruction (Phase 6): NVIDIA RTX only (elsewhere the custom denoiser runs);
  6.8-7.0 ms per frame at 1080p on an RTX 5060 Ti in DLAA mode (no upscaling modes are offered);
  not bit-deterministic; 6-9 % darker than the reference in Sponza's dim corridors; its guide
  buffers describe the surface behind smooth thin glass (the glass reflection is in the colour
  only) and the mirror hit distance treats alpha-masked foliage as opaque; the specular motion is
  derived by DLSS-RR from the hit distance (no reflection motion vectors are supplied). Presets
  and model weights can change with driver / over-the-air updates (NVIDIA's terms), so measured
  results are tied to SDK 310.9.16 and driver 610.88.
- Not "Cyberpunk Overdrive" quality by measurement: the remaining gap to the 2048-sample
  references is 36-42 dB PSNR, the dark-corridor bias above, and the input noise of 1 spp with no
  ReSTIR DI/GI (NVIDIA's guide recommends ReSTIR to cut the input noise; not implemented).

- Static scenes only: no acceleration structure refit or rebuild for moving geometry.
- Glass (Phase 5): Bistro glass comes from material names (FBX has no transmission data) and
  is all thin-walled (its meshes are single shells); only the wine is a refracting volume. Light
  through refracting volumes arrives by BSDF paths only (shadow rays stop at them): noisy
  caustics. Shadow rays treat rough thin glass like smooth glass (the sun is not blurred by
  frosted panes). The reflection in glass at the camera ray's hit is one bounce deep.
  Transmission textures are not supported (the factor is used). The rasterizer only blends
  transmissive surfaces (an approximation).
- No ReSTIR reuse (spatial / temporal reservoirs); only the single-frame RIS experiment.
- Path tracing is 1.8-3 ms slower in the Bistro scenes than in Phase 4 because glass is traced.
- Audio propagation approximates diffraction with candidate points, not edge geometry; no
  reverb; material acoustics come from material names.
- Reconstruction is biased while the history is short: the spatial filter's luminance
  edge-stopping drops some energy of bright outliers, and TAA's history clipping adds a little
  (Phase 5: 0.1 % darker than the reference while panning with TAA, 2-3 % before; without TAA
  still about 2-3 %). A still camera converges to the
  reference. Mirror-like reflections are blurred by the spatial filter (it filters
  illumination demodulated by a single albedo).
- Stochastically transparent (blended) surfaces flicker under reconstruction: their primary hit
  changes from frame to frame.
- Soft ray-traced shadows in the rasterizer are not denoised (the brief made this optional; it
  was not implemented).
- Point lights are sampled one per vertex (no ReSTIR); environment sampling costs an extra
  incoherent shadow ray per vertex and is off by default.
- The path tracer ignores the materials' ambient occlusion maps (it computes occlusion).
- Point lights are unshadowed in the rasterizer.
- Parallax mapping does not change geometry (see above).
- Audio: no reverb or per-voice filtering (occlusion and indoor muffling are level changes and
  pre-filtered layers); no HRTF (stereo panning); environmental wind is derived from a
  microphone recording until a real wind recording is added; the ambience bed is a bird
  recording; doors, clothing, leaves and night sounds are discovered but not used. The audio
  checks measure the mixed signal (offline, and the bus meters in live runs); whether it
  sounds natural can only be judged by listening.
