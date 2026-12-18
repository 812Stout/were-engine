# Were engine: roadmap and progress

Living document. Every stage records its design decisions, what was verified (and how), measured
results, and what is still unverified. Numbers come from real runs; "unverified" means not measured.

Objective: a highly scalable, physically based **natural-world simulation engine** that renders
enormous, densely populated environments without relying entirely on hardware ray tracing.
Priorities: visual realism, temporal stability, efficient resource use, maintainability,
scalability. Published techniques are researched and implemented independently to fit Were's
architecture. Three render modes stay independently functional: **Raster**, **Adaptive Hybrid**
(the default for large outdoor scenes once it is complete), **Path Tracing** (the reference: no
hybrid approximations; also the visual reference every hybrid stage is measured against).

Development hardware: RTX 5060 Ti 8 GB, Ryzen 5 5500, 32 GB DDR4, Windows 11.
Target: 1080p at >= 30 fps (33.3 ms), 60 fps preferred, scalable quality settings, VRAM < 7 GB.
Progressive forest scalability objectives (not performance claims): 1k, 10k, 100k, 1M, eventually
10M trees. Each step measures GPU and CPU frame time, VRAM and system RAM, streaming bandwidth,
visible geometry, culling efficiency, geometry traversal cost, lighting pass costs, frame-time
consistency and shader compilation overhead. Optimisation follows measured bottlenecks.

## Version control

- `master`: baseline engine as found (commit f8684e1), before this programme.
- `feature/hybrid-renderer`: all work. One commit per verified stage or sub-stage.
- Large media (forest pack 14.95 GB, audio, sky data, report screenshots, dumps) is kept on disk
  and out of git (`.gitignore`). Manifests and catalogues of the forest pack are versioned.

## Safety rules for GPU testing

- Benchmarks run with `--no-settings` (user settings neither read nor written), bounded path
  tracing (1 spp, 4 bounces, `--fps-cap 60`), staged light to heavy: `tools/run_baseline.ps1`.
  The script stops at the first run that does not shut down cleanly.
- Never raise workload complexity after a device loss; investigate first.
- Shader execution reordering stays off on driver 621.47: the compile guard records the SER
  pipeline compile crashing the driver (`gpu_compat.ini`). Not to be overridden.
- Observed 2026-12-09: the user's saved settings had the path tracer at 16 spp x 16 bounces
  (GPU ~286 ms/frame; one frame 1.74 s to present, near the ~2 s Windows TDR). The engine has no
  guard against such settings. **TODO (stability):** a per-frame ray budget clamp / warning.
- SER compile crash reproduced again for the Stage 1 shader build (hash 4e143d54..., 05:23 and
  05:31): the guard re-probes every new shader build in an isolated check process; the probe
  crashed (0xc0000005 in the driver's compiler), the main process was unaffected, SER stayed off.
- Unexplained: a run on 2026-12-09 04:38 ended during start-up (after night-sky load, before the
  RT compile probe) with no error logged. Kept as `sponza_renderer.crash-20261209-045444.log`.
  The next run was clean. Watch for recurrence.

## Engineering rules (from the programme brief, 2026-12-09)

- Research the relevant papers before implementing complex algorithms; document algorithms,
  limitations, performance and decisions here.
- Architectural simplicity and measurable performance over abstraction; reuse existing
  infrastructure; evaluate the precision every significant GPU data structure really needs and pack it.
- Preserve existing functionality and compatibility (Sponza, Bistro, the Vulkan architecture).
  Never delete or modify unrelated files or assets; keep all asset downloads intact.
- Automated correctness and visual-regression tests; benchmark every significant rendering change.
- Commit each verified stage separately; never claim a feature works without testing it; never
  push without permission; ask before destructive operations or major irreversible changes.
- One stage at a time: a stable foundation expanded through measured, verified steps.

## Status overview

| # | Stage | Status |
|---|---|---|
| 0 | Checkpoint, inspection, baselines | done (`docs/benchmarks/baseline_pre-stage1*.txt`) |
| 0a | DLSS-RR upscaling (render scale) | implemented, GPU-verified, benchmarked; image quality per scale not yet measured |
| 1 | Raster infrastructure: thin G-buffer, motion vectors, Hi-Z, history | implemented and verified (below) |
| 2 | Screen-space indirect lighting (SSILVB) and Hi-Z reflections | implemented and verified (below) |
| 3 | World-space voxel lighting: camera-centred hierarchical clipmap, cone tracing | planned |
| 4 | GPU-driven virtual geometry: meshlet hierarchy, visibility buffer, continuous LOD | planned |
| 5 | Large-scale vegetation and terrain (Poly Haven library, voxel proxies, streaming) | planned (assets: survey done, ground materials completed) |
| 6 | Adaptive hybrid ray tracing under a GPU frame-time budget | planned |
| 7 | Environmental integration (shared physical state across all systems) | planned (much exists, see inventory) |
| 8 | Colour science and image quality (AgX evaluation, reference comparisons) | planned |
| S | Stability: per-frame ray budget clamp (see safety rules) | TODO |

Reordering against the first plan: hardware RT moved from right after screen space to Stage 6
(rays only where screen space and voxels are insufficient); the shared radiance cache is folded
into Stage 3 (voxel radiance) and Stage 6; the forest tracks (F1-F4) became Stages 4-5; water,
fire and weather work belong to Stage 7.

### Stage 2 - Screen-space indirect lighting and reflections

Builds on Stage 1. Screen-Space Indirect Lighting with Visibility Bitmask (SSILVB; Therrien,
Levesque, Gilet 2023) instead of plain SSGI: directional visibility bitmasks for near-field
indirect light gathered from previous-frame lit surfaces, directional AO and contact occlusion;
Hi-Z accelerated, roughness-aware SSR; temporal accumulation with reprojection, disocclusion
rejection and history validation; spatial + temporal denoising; confidence-based fallback where
screen space has no information; no light leaks or runaway radiance feedback; separate debug
views and GPU timings; the path tracer as the visual reference. Budget: < 3 ms combined at 1080p
unless that costs unacceptable image quality. Benchmarks: Sponza and Bistro, with and without
weather, Raster vs Hybrid vs Path Tracing.

### Stage 3 - World-space voxel lighting

Camera-centred hierarchical voxel clipmap for large-scale indirect light and environmental
occlusion: voxelised terrain and static geometry, precomputed opacity volumes for vegetation
assets, radiance from sunlight, atmosphere and surrounding vegetation, hierarchical cone tracing,
incremental clipmap updates as the camera moves, several resolutions / coverage distances.
Near-field SSILVB and far-field voxel light combine through directional visibility: far-field
light only through directions the near field leaves open, no double counting. Dynamic sun,
atmosphere and weather; minimal temporal instability and leakage. Goal: contact detail plus
large-scale shading, including realistic darkening under dense canopies.

### Stage 4 - GPU-driven virtual geometry

Research hierarchical meshlets, visibility-buffer rendering and GPU-driven continuous LOD.
Coarse to fine: spatial cell culling, frustum culling, terrain occlusion culling, Hi-Z occlusion,
hierarchical meshlet traversal, projected screen-space error selection, GPU-generated indirect
draws, GPU instance management, compressed geometry layouts. Whole regions are rejected before
objects; traversal stops when more detail would not improve the image; the CPU never submits
millions of objects individually.

### Stage 5 - Large-scale vegetation and terrain

From the Poly Haven forest library and the completed 4K ground / bark materials: hierarchical
representations of trees, branches, leaves, roots, rocks, undergrowth; coarse voxel versions per
model (selected directly when a tree covers few pixels) and hierarchical voxel proxies for whole
forest patches at distance; avoid billboard impostors where practical. Leaf transmission,
subsurface scattering, wind, seasons, terrain- and soil-moisture-dependent distribution and
materials, efficient foliage shadows, texture / geometry streaming with VRAM residency, stable
representation transitions, procedural terrain with erosion, environment-dependent weathering.
Investigate virtual shadow maps + screen-space contact shadows against ray-traced shadows.
Worlds beyond 15 km² without the whole world resident.

### Stage 6 - Adaptive hybrid ray tracing

Hardware ray tracing optional, used where screen space and voxels are insufficient: nearby
reflective surfaces, water, off-screen geometry, emissive surfaces, low-confidence indirect light,
high-frequency detail, complex materials. Rays allocated by visual importance, lighting
confidence, projected coverage, roughness and available GPU time (never distance alone), under a
configurable frame-time budget that scales expensive work. The full path tracer stays as reference.

### Stage 7 - Environmental integration

All rendering responds to the shared simulation state: astronomical sun / moon, atmospheric
scattering, volumetric clouds, weather, rain / snow, hydrology and water accumulation, physically
based water, vegetation and wind, volumetric fire and smoke, thermodynamics, geology / terrain
processes, natural lighting, acoustics. Systems share physical state rather than acting as
separate effects (e.g. precipitation drives soil moisture, roughness, puddles, water levels,
vegetation and visibility).

### Stage 8 - Colour science and image quality

Evaluate AgX tonemapping (configurable contrast, input colour-ratio preservation), realistic
highlights without desaturating light transmitted through foliage, consistent exposure and
material appearance across lighting conditions and render modes, numerical and visual
comparison against the path-traced reference.

## Existing engine: what it has (inspected 2026-12-09)

- Vulkan 1.3, dynamic rendering, VMA, volk, bindless textures (4096), GLFW, ImGui dev UI (F10).
- **Rasterizer:** forward; one Scene Pass writes RGBA16F HDR + D32 depth. Opaque, sky,
  transparent, wireframe, overdraw pipelines all draw inside that pass. Cascaded shadow maps or
  ray-query sun shadows. PBR (Cook-Torrance GGX), POM variants, weather variants (`_wx`).
  CPU frustum culling per draw item; one `vkCmdDrawIndexed` per item (not GPU-driven).
  No G-buffer, no motion vectors, no raster TAA (FXAA only).
- **Path tracer:** RT pipeline, 64 ray-gen variants, NEE (sun, point lights, emissive RIS,
  environment), custom SVGF denoiser or DLSS-RR, compile guard for SER, breadcrumbs.
- **Weather/atmosphere:** transmittance/multiscatter/sky-view LUTs, volumetric clouds, cloud
  shadows, sky cube, weather composite (aerial perspective, precipitation), night sky (BSC5
  stars, Moon), hydrology grid (sky visibility, wetness, puddles), spectral data.
- **Audio** (miniaudio, propagation), **exploration** (collision world, character controller).
- **Diagnostics:** validation (sync, GPU-assisted), breadcrumbs, device-fault reports, checkpoint
  markers, hang watchdog with dumps, GPU timestamps per zone, pipeline statistics, VRAM budget,
  image-comparison quality benchmark (`--quality-path`), `--benchmark`, render safety test.

### Baselines (bounded runs, `tools/run_baseline.ps1`, 600 frames, 1920x1061, vsync off)

| Run | GPU ms (mean) | GPU p99 | Notes |
|---|---|---|---|
| Sponza raster, no weather | 3.878 | 4.14 | Scene Pass 1.996 (opaque 1.562), shadows 1.783 |
| Sponza raster, clear weather, sky low | 8.318 | 8.74 | Weather Composite 2.395 |
| Bistro Exterior raster | 2.106 | 2.44 | |
| Sponza PT 1 spp x 4, DLSS-RR DLAA (1.0) | 31.03 | 34.98 | ray dispatch 24.29, RR 6.70 |
| Sponza PT, DLSS-RR Quality (0.667) | 13.65 | 14.49 | ray dispatch 10.42, RR 3.20 |
| Sponza PT, DLSS-RR Performance (0.5) | 7.62 | 7.84 | ray dispatch 5.79, RR 1.79 |

Every raster run had one 30-40 ms CPU frame early on (frame-time max; GPU max stays ~4 ms).
Not yet investigated (likely a one-off allocation or pipeline compile).

### Measured in the user's 2026-12-09 run (Sponza, PT, DLSS-RR Quality, weather on, 1600x900)

GPU ~21-22 ms/frame: Path Tracing ~12 ms (ray dispatch ~10 ms), Weather Composite ~5 ms,
Weather Prepare ~4 ms, Sky View ~4 ms. Weather/sky is the second-largest cost: optimisation target.

## Forest asset pack (survey 2026-12-09)

`assets/polyhaven_forest/`: 96 assets, 865 files, 14.95 GB, CC0-1.0 (Poly Haven).
11 trees, 23 undergrowth, 10 deadwood/roots, 28 rocks/cliffs, 18 ground/bark materials, 6 HDRIs.
glTF (Blender I/O 4.4, Y-up, metres) + zstd `.blend`; 4K JPEG textures (diff, nor_gl, ARM).

Problems the pack's own documents do not mention, and the decisions they force:

1. **No alpha in glTF textures** (all JPEG); 31 materials are MASK/BLEND, and pine twigs are
   marked OPAQUE despite alpha existing. Alpha exists only in source `textures/*_alpha_4k.png`.
   -> The offline asset pipeline merges source alpha into the base colour (BC7 RGBA), sets
   alpha mode MASK for twig/leaf/card materials, and dilates colour under alpha=0 (pine diffuse
   is black there: black fringes otherwise).
2. **Ground materials are normal maps only** (18 `*_nor_gl_4k.jpg`; no albedo/roughness/AO/disp).
   The pack's own manifest lists only the normal map per material although START_HERE.txt
   promises full sets: its downloader filtered the maps. -> With the user's approval (2026-12-09)
   `tools/fetch_ground_materials.py` completed the sets from Poly Haven (CC0): diffuse, ARM
   (AO/roughness/metallic) and displacement at 4K JPEG, MD5-verified against the Poly Haven API
   and recorded in the pack's manifest.json (backup: manifest.before_ground_fetch.json).
3. **No LODs**: LOD0 only. pine_tree_01 = 17.2M triangles (three variants 7.0/4.2/6.0M, 98 %
   twigs), fir_tree_01 7.0M. Unusable as shipped at forest scale.
   -> Offline LOD chain generation (meshoptimizer simplification with attribute weights, twig
   card consolidation), plus impostor / aggregate representations for distance.
4. **Variants packed side by side** in one glTF (`_a/_b/_c` nodes): split by node.
5. **KHR_texture_transform** required by 8 assets (bark scale 1.2x0.1): the scene loader does
   not apply it yet. -> Bake transforms into UVs offline.
6. No tangents (generate MikkTSpace), no wind data (vertex colours constant: strip; derive
   wind weights from height / branch hierarchy offline), no translucency maps in glTF
   (2 in source). `fir_tree_01` mesh c has a textured material without TEXCOORD_0 (spec violation).
7. VRAM if everything unique were resident at 2K BC: ~1.4 GB textures + ~2.7 GB geometry (LOD0)
   = ~4.2 GB before LODs. Geometry must be LOD-chained and streamed; LOD0 only near the camera.

## Stage 1 design decisions (see HYBRID_STEP1_SSGI_SSR_PLAN.md)

- G-buffer written by the existing forward pass (MRT), not a second geometry pass:
  - `GBuffer Normal` RGBA16F: octahedral shading normal (rg), perceptual roughness (b), material AO (a).
  - `GBuffer Material` RGBA8 sRGB: base colour (rgb; sRGB storage for precision in the darks,
    read back linear), metallic (a, linear). Post-weather values (wet surfaces), so SSR sees puddles.
  - `Motion` RG16F: UV-space offset to the previous frame's position (unjittered).
- All pipelines inside the scene pass declare the same attachment formats; only the PBR opaque
  pipelines write the G-buffer (write mask 0 elsewhere). Transparent surfaces keep the opaque
  G-buffer behind them.
- The G-buffer is produced in every raster frame (one pipeline set, no duplicate pipelines).
  Cost is measured against the pre-Stage-1 baseline; if it is significant a toggle follows.
- `prevViewProj` added to the frame uniforms; history invalidation on resize, scene change,
  render-mode change and camera cuts.
- Hi-Z: min/max depth pyramid (RG32F, full mip chain) built by compute after the scene pass;
  two pyramids ping-pong so the previous frame's depth is available for disocclusion tests.
- Debug views decode the G-buffer so it can be compared numerically with the forward debug
  views that compute the same quantities directly (correctness test).

## Stage 1: implemented and verified (2026-12-09)

What exists:
- `src/renderer/raster_gbuffer.{h,cpp}`: G-buffer targets, Hi-Z pyramids (RG32F min/max, full mip
  chain, ping-pong), Hi-Z build (`shaders/hiz_build.comp`, odd sizes fold into the last texel),
  G-buffer debug pass (`shaders/gbuffer_debug.comp`), history state and invalidation.
- `shaders/gbuffer_common.glsl`: octahedral normals, motion from clip positions, `hizTexel()`
  (the conservative full-res pixel -> Hi-Z texel mapping every consumer must use: `pixel >> L`,
  clamped; mapping through UV is not conservative for odd sizes).
- `mesh_pbr.frag` writes the G-buffer (both the plain and weather variants); `prevViewProj` in the
  frame uniforms; history invalidated on resize, scene change, non-consecutive raster frames
  (a path-traced frame in between, mode switches) and camera cuts (> 10 % of the scene diagonal).
- The device now requires `independentBlend` (HDR blends, G-buffer does not): universal on desktop.
- Debug views 30-37: G-buffer normal / roughness / base colour / metallic / occlusion, Hi-Z
  nearest / farthest (level selectable: UI slider, `--hiz-level`), previous frame's Hi-Z.
  Motion vectors (view 25) now also work in the rasterizer.
- Render mode **Hybrid** (`--render-mode hybrid`, UI radio, T cycles Raster -> Hybrid -> PT):
  currently renders exactly as Raster. It exists so later stages have a home.
- Diagnostics: `--transparent 0` skips alpha-blended draws (the G-buffer holds opaque surfaces).

How it was verified (tools are in `tools/`, captures go to `build/checks`, out of git):
- `gbuffer_check.py --opaque-only`: forward debug views vs the decoded G-buffer, per pixel.
  Sponza: 100.00 % of pixels within 0.01 for normal, roughness, base colour, metallic, occlusion,
  and depth vs Hi-Z level 0 (mean |diff| <= 0.0015). Bistro: 99.48 %; the other 0.52 % are all sky
  pixels (depth 1: forward views show 0.02 grey there, the G-buffer views black, no surface). Without `--opaque-only`
  agreement is 50-75 %: the forward views show glass / transparent surfaces, the G-buffer the
  opaque surface behind them, as designed.
- `hiz_check.py`: every pixel bounded by its texel (min <= depth <= max) and every texel tight
  (some pixel reaches its min and max), levels 1, 2, 3, 5, 8, 10 on Sponza and 1, 4, 7 on Bistro:
  0 violations (tolerance: two half-float steps of the RGBA16F capture).
- Motion vectors vs an analytic camera pan of 0.004 rad/frame: 3.655 px measured at the screen
  centre, 3.655 px expected (spread 0.001 px); a static camera gives exactly 0.
- `regression_check.py` against a build of the pre-Stage-1 commit (git worktree): lit HDR frames
  bit-identical for Sponza (static and panning) and Bistro; Sponza with clear weather differs in
  262 pixels (0.013 %) by one half-float step (max relative 0.0017): recompiled shaders after the
  frame-uniform layout change. No visible change, as required.
- Validation layers with synchronization validation (dev build): raster without / with weather,
  G-buffer view, Hi-Z level 4, motion view while panning, Hybrid mode with weather, and PT with
  DLSS-RR 0.667: no validation messages, clean exit. (The first run found missing
  `independentBlend`; fixed.)

Measured cost (`docs/benchmarks/baseline_stage1.txt` vs `baseline_pre-stage1*.txt`):

| Run | GPU before | GPU after | Delta | Where |
|---|---|---|---|---|
| Sponza raster | 3.878 | 3.992 | +0.11 ms (+2.9 %) | Hi-Z 0.046, scene pass +0.04 |
| Sponza raster, clear weather | 8.318 | 8.589 | +0.27 ms (+3.3 %) | Hi-Z 0.044, opaque +0.17 (weather variant) |
| Bistro raster | 2.106 | 2.279 | +0.17 ms (+8.2 %) | Hi-Z 0.044, opaque +0.09 |
| Sponza PT DLAA / Quality / Performance | 31.03 / 13.65 / 7.62 | 30.90 / 13.66 / 7.72 | noise | G-buffer not drawn in PT frames |

VRAM: render targets 34 -> 115 MiB (+81 MiB at 1920x1061; process +34 MiB, VMA blocks already
had room). The Hi-Z pyramids are 43 MiB of that.

Decision: the G-buffer stays always on in raster frames (no toggle). 0.1-0.3 ms is ~1 % of the
hybrid forest budget (33 ms), and Raster mode itself will consume it (TAA needs motion vectors,
GPU culling in F3 needs Hi-Z).

Not verified / known limits:
- ~~History invalidation not exercised by an automated test~~: done, `--history-test` (commit
  da75be8): PT frame, camera cut, resize, scene reload, Raster <-> Hybrid; 5 expected resets, no
  others. PASS.
- ~~UI controls not clicked through~~: done 2026-12-09 on the release build (desktop automation):
  Renderer combo Raster -> Path tracing -> Hybrid, Hi-Z view with the level slider (0 -> 6 shows
  the coarse pyramid), PT marks the Hi-Z view "raster only" and shows the lit image. PASS. Note:
  at small window sizes the panel extends past the right edge and its combo popups open off
  screen; drag the panel left.
- Alpha-blended surfaces are not in the G-buffer (by design); alpha-tested ones are (they use the
  opaque pipelines).
- Optimisation candidates: Hi-Z could start at half resolution (level 0 duplicates the depth
  buffer: -22 MiB per pyramid); the weather opaque variant's extra 0.17 ms deserves a look.

## Stage 2: implemented and verified (2026-12-09)

What exists (Hybrid mode only; Raster and PT are unchanged apart from the Bistro AO fix below):
- `src/renderer/screen_space_lighting.{h,cpp}` + `shaders/ssl_*.glsl|comp`, `ssilvb_*.comp`,
  `ssr_*.comp`. Frame order in Hybrid: opaque + sky (ambient deferred) -> Hi-Z -> SSILVB trace
  (half res) -> SSILVB temporal -> SSILVB denoise -> SSR trace -> SSR temporal -> indirect
  resolve (full res, writes the radiance history) -> late transparent pass -> post.
- SSILVB: 32-sector visibility bitmask per slice with a front/back thickness slab; horizon from the
  geometric normal (reconstructed from depth) so normal maps do not self-occlude; bounce from the
  previous frame's lit HDR (pre-exposed, exposure ratio, per-sample luminance clamp: no runaway
  feedback); outputs near-field irradiance, sky visibility (directional AO) and a bent normal.
- SSR: GGX VNDF directions (mirror below roughness 0.05), Hi-Z min-pyramid traversal, confidence
  from thickness, back faces, screen edges and roughness cutoff (0.6); radiance clamp.
- Temporal: per-tap depth-validated bilinear history against the previous Hi-Z (disocclusion
  rejection), history length up to 24; SSR history neighbourhood-clamped. Spatial: 5x5 stride-2
  bilateral (depth + normal), radius shrinks with history length.
- Resolve: joint bilateral upsample; diffuse = kd * (sky irradiance * visibility + near field);
  specular = mix(env * specular occlusion, SSR, confidence) * (F0 A + B). Weather surfaces use
  min(screen-space visibility, hydrology sky visibility).
- Debug views 38-44 (near field, visibility, bent normal, SSR, SSR confidence, resolved diffuse,
  resolved specular); GPU zones per pass; UI tree "Screen-space lighting (hybrid)"; flags
  `--ssilvb --ssr --ssl-temporal --ssl-denoise <0|1>`, `--ssilvb-radius|thickness|slices|steps`.
- Defaults: 2 slices x 8 steps per side, radius 6 m, thickness 1.5 m (sweep below).
- Bistro fix (`fbx_loader.cpp`): the FBX `_Specular` textures' R channel is 0 in all 201 files, so
  reading it as occlusion removed all ambient light from Bistro in every mode. Occlusion is no
  longer taken from it. **This changes Bistro's Raster image (brighter shadowed areas).**

How it was verified (`tools/ssl_check.py`, release build, 1600x900):
- Parity: Hybrid with SSILVB and SSR off must match Raster (same ambient, computed deferred).
  Sponza mean lum 1.00021, 99th pct rel diff 0.0094; Sponza weather 1.00018 / 0.0109; Bistro
  1.00011 / 0.0211. Limits: mean within 0.2 %, 99th pct < 2.5 % (set after seeing octahedral normal
  quantisation at grazing angles on Bistro's shopfronts; 1.06 % of Bistro pixels are > 2 % off).
- Visual: Hybrid vs Raster mean luminance 0.946 (Sponza), 0.975 (Sponza weather), 0.910 (Bistro);
  all finite; visibility mean 0.962 / 0.399 / 0.865; SSR hits on 1.1 / 1.1 / 2.6 % of pixels.
- Reference (PT, 256 spp, no denoiser): Hybrid is closer to PT than Raster in every scene:
  Sponza 771 % vs 821 % error, Sponza weather 1318 % vs 1352 %, Bistro 225 % vs 255 % (dark third
  160 % vs 191 %). Both are still far brighter than PT: unoccluded sky ambient dominates and
  screen space cannot see the arcade / awning-scale occluders (Stage 3 / 6 work).
- Validation + synchronization validation (dev build), Sponza with and without weather, Bistro:
  clean (two hazards found and fixed: G-buffer WAW at scene-pass start, null attachments in the
  late transparent pass).
- UI click-through (release): SSILVB toggle (GPU 5.07 -> 4.22 ms, sliders grey out), slices
  slider, debug view combo -> SSILVB sky visibility, Renderer switching. PASS.

Gather sweep (release 1080p): r3/t0.5 Bistro error 230.6 %, SSL 1.11 ms; r6/t1.5 225.3 %, 1.11 ms
(Sponza 1.39 ms); r10/t3 with 3 slices x 12 steps 213.8 %, 1.69 ms (Sponza 1.84 ms). r6/t1.5
chosen: free over r3, no haloing seen; the larger setting costs +0.5 ms for 5 points.

Benchmarks (`tools/stage2_bench.py` -> `docs/benchmarks/stage2.txt`, release, 1920x1061, 600
frames, vsync off; PT = 1 spp, 4 bounces, DLSS-RR 0.667, capped 60 fps):

| Scene | Raster GPU ms | Hybrid GPU ms | PT GPU ms | SSL ms |
|---|---|---|---|---|
| Sponza | 3.95 | 5.36 | 13.50 | 1.41 |
| Sponza, clear weather | 8.64 | 8.90 | 21.97 | 1.38 |
| Bistro | 2.31 | 3.35 | 14.68 | 1.11 |
| Bistro, clear weather | 7.88 | 8.64 | 22.90 | 1.14 |

Target (< 3 ms combined SSL at 1080p): met, 1.1-1.4 ms. Sponza split: SSILVB trace 0.57,
temporal 0.06, denoise 0.18, SSR trace 0.25, SSR temporal 0.06, resolve 0.20.
Hybrid p99 in Sponza (8.1 ms) comes from one ~40 ms burst about 3 s into uncapped full load in
which every SSL compute pass slows 2-4x at once; it repeats at the same point each run, appears
once in a 2400-frame run (p99 there 5.71 ms) and not at all with a 120 fps cap. Most likely a GPU
clock / memory power-state transition; not proven. The benchmark log now lists hitch frames and
the passes that grew on them.

Known limitations:
- Screen space only: off-screen and far-field occluders are invisible, so large-scale sky occlusion
  (arcades, awnings) is missing; this is the bulk of the remaining error vs PT (Stage 3 / 6).
- Near-field bounce is small (0.2 % of the lit mean in Sponza, 3 % in Bistro).
- SSR only below roughness 0.6: few hits in Sponza; SSR history reprojects with surface motion
  (reflections of moving content lag).
- G-buffer normals quantise at grazing angles; weather path uses a depth-reconstructed normal.
- SSL debug views chosen in Raster show the lit image (they are Hybrid-only).
- The PT reference shows a pure-black pillar in the Sponza arcade at 299 spp (primary hits
  confirmed); possibly a PT indirect issue, to investigate separately.

