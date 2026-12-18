# Hybrid renderer, step 1: screen-space GI and reflections (design, for approval)

## Where this sits

The goal: make path tracing smarter about where it spends compute, not replace it. Rays go where
material roughness, lighting complexity, screen coverage and a dynamic GPU budget say they matter,
not by distance. Full path tracing stays as the reference mode for measuring what the hybrid gives up.

Order: 1 SSGI + SSR, 2 hardware RT fallback, 3 shared radiance cache, 4 hierarchical voxel GI,
5 adaptive path tracing, 6 volumetric fire in the shared lighting system.

Step 1 has to produce more than a picture. It needs **a per-pixel confidence signal** saying where
screen space failed. Steps 2 and 5 use it to decide where rays go.

## Starting point (measured from the code)

- The rasterizer is **forward**: one Scene Pass writes lit colour into the RGBA16F HDR target.
- Indirect light today is the sky's SH irradiance plus the sky cube for specular (box-filtered mips),
  times material AO and an approximate sky visibility (`mesh_pbr.frag`, `weatherSkyVisibility`).
  There's no bounce light and no reflections of the scene.
- No G-buffer, no raster motion vectors, no raster TAA (FXAA only). There is a depth buffer.

## Design

### 1. Thin G-buffer from the existing forward pass (MRT, no second geometry pass)

The Scene Pass gains outputs alongside colour, for opaque geometry only:

| Target | Format | Contents |
|---|---|---|
| HDR (existing) | RGBA16F | direct light + emission, **without** the ambient/IBL term when hybrid indirect is on |
| Normal + roughness | RGBA16F (or RG16 oct + R8) | shading normal, linear roughness |
| Material | RGBA8 | diffuse albedo (base x (1 - metallic)), specular-reflectance scale/bias packed, AO |
| Motion | RG16F | screen-space motion, from the current and previous view-projection |

The ambient term moves out of the forward shader into a later **indirect resolve** pass. Then
screen-space, ray-traced, cached and voxel indirect all plug into one place, which steps 2-4
need anyway. Transparent geometry keeps forward IBL as it has now.

### 2. Depth pyramid (Hi-Z)

A compute pass builds a min/max depth mip chain from the depth buffer, about 0.1-0.2 ms. Both SSGI
and SSR trace against it (hierarchical stepping, not fixed-step marching).

### 3. SSR, full or half resolution depending on roughness

- One GGX importance-sampled ray per pixel (blue-noise / Halton), traced in Hi-Z.
- The radiance source is **last frame's final HDR image reprojected**, so reflections include
  indirect light and get multi-bounce for free.
- Skipped above a roughness cutoff (start at 0.6). Rough surfaces get specular from the SSGI and
  sky cube path instead.
- Temporal accumulation with variance clipping and a roughness-aware spatial filter.

### 4. SSGI, half resolution

- 1-2 cosine-weighted rays per pixel in Hi-Z, with the same reprojected radiance source.
- Temporal accumulation (motion vectors + depth/normal rejection), then a few a-trous iterations.
  This reuses `denoise_atrous.comp` / `denoise_temporal.comp` where they fit.
- Also gives a short-range occlusion term, which replaces the five-point sky-visibility approximation.

### 5. Confidence signal (the main output for later steps)

Per pixel, R8 or R16F, for diffuse and specular separately:

- 0 = screen space found nothing reliable: the ray left the screen, went behind the depth
  buffer's thickness, hit a disoccluded region, or reached the roughness cutoff on a mirror-like
  surface.
- 1 = a trustworthy screen-space hit.

Where confidence is low, step 1 falls back to the sky (cube + SH, sky-visibility weighted). In step 2
the same mask, weighted by roughness and screen coverage, decides which pixels get hardware rays.
A debug view shows it. This makes visible why the 500 m lake fails in screen space (its reflection
of the sky and far shore goes off-screen) and so earns RT rays in step 2.

### 6. Indirect resolve

`final = direct + albedo * diffuseGI + specularScale * specularReflection`, with sky fallback blended
in by (1 - confidence). Written into the HDR target before weather composite and tonemap.

### 7. Raster TAA (small, needed)

Screen-space effects flicker without temporal anti-aliasing. Add a raster TAA with sub-pixel jitter,
reusing `denoise_taa.comp` logic, with an option to use DLSS (non-RR) later. FXAA stays as the
non-hybrid option.

## Settings, debug views, measurement

- A `Hybrid` render mode next to Raster and Path tracing, so all three stay selectable. Path tracing
  remains the reference.
- Debug views: SSGI raw / filtered, SSR raw / filtered, confidence (diffuse, specular), Hi-Z level,
  motion vectors.
- **Accuracy measurement:** extend the existing image-comparison harness (README, the Phase 6
  quality benchmark) to render Hybrid against the converged path-traced reference on the same camera
  paths. Report PSNR / SSIM / temporal error / GPU time per scene, so every later step shows exactly
  what it buys.
- GPU timer zones for every new pass.

## Budget (1080p target, RTX 5060 Ti class)

| Pass | Target |
|---|---|
| Extra G-buffer bandwidth in the Scene Pass | ~0.3-0.6 ms |
| Hi-Z | ~0.15 ms |
| SSR (trace + filter) | ~1.0-1.5 ms |
| SSGI half-res (trace + filter) | ~1.0-1.5 ms |
| Resolve + TAA | ~0.5 ms |
| **Total added** | **~3-4 ms**, well inside 16.7 ms with raster sky on Low |

## Risks

- **Thickness heuristics:** screen-space traces through thin geometry (Sponza's columns, banners).
  A per-pixel thickness estimate from the max-depth pyramid helps, and the confidence mask catches the rest.
- **Disocclusion lag** in SSGI when moving fast. Mitigated by faster history on rejection, and later by the
  radiance cache (step 3).
- **Weather interaction:** wet surfaces change roughness at runtime (`weather_surface.glsl`). The
  G-buffer must store the *post-weather* roughness so SSR picks up puddles.
- Alpha-masked foliage in Bistro: write the G-buffer only for pixels that pass the alpha test (as now).

## Files touched (expected)

- `src/renderer/renderer.cpp/.h`: G-buffer targets, new pass sequence, hybrid mode.
- New `src/renderer/screen_space_gi.cpp/.h`: Hi-Z, SSGI, SSR, confidence, resolve, TAA.
- `shaders/mesh_pbr.frag`, `mesh.vert`: MRT outputs, motion, ambient moved out under a flag.
- New shaders: `hiz_build.comp`, `ssr_trace.comp`, `ssgi_trace.comp`, `ss_temporal.comp`,
  `indirect_resolve.comp`, `raster_taa.comp`.
- `render_settings.h`, `application.cpp`, `application_ui.cpp`, `main.cpp`: mode, settings, debug views.
- The benchmark / comparison tool: Hybrid vs reference runs.

## Delivery in reviewable pieces

1. G-buffer MRT + motion vectors + Hi-Z + debug views (no visible change yet).
2. Indirect resolve with today's sky lighting moved into it (image should match the current raster).
3. SSR + confidence.
4. SSGI.
5. Raster TAA.
6. Hybrid vs path-traced reference measurements.
