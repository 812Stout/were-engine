# Bistro GPU timeout investigation (2026-11-15)

**The root cause of the GPU timeouts is not identified, and nothing here shows the problem is
fixed.** No GPU workload was run for this investigation. Everything below comes from logs,
Windows records, dumps, source review, and CPU-only tools run on the real scene data. Every
finding is marked **confirmed** (seen in evidence or measured) or **hypothesis**.

---

## 1. Incident timeline

| When | What | Engine evidence | Windows evidence |
|---|---|---|---|
| 2026-10-27 11:49 | GPU timeout **before Were Engine existed** (its first file is dated 2026-11-12) | none | LiveKernelEvent 141 (`WATCHDOG-20261027-1149.dmp`) |
| 2026-11-14 12:02 | Display lost, system hung (Phase 6 build; scene not recorded) | logs from that time were overwritten | 141 + **1b8** (`WATCHDOG(4400)-20261114-1202.dmp`), Kernel-Power 41 |
| 2026-11-14 22:29 | Display lost, system hung, Bistro with rain (user report) | log overwritten (before crash-safe logging) | 141 + 1b8 (`…-20261114-2229.dmp`), Kernel-Power 41 |
| 2026-11-15 09:25 | Engine stopped responding, Sponza with weather; display fine, no reboot | log ends mid-run with no warning | AppHangTransient (not a GPU timeout) |
| **2026-11-15 11:42-11:56** | **Sponza 7 min → Bistro Interior 30 s → Bistro Exterior 5 min → device lost → black screen → hard power-off** | **full log** (`docs/incidents/incident-20261115-1154-bistro-device-lost.log`) | 141 + 1b8 (`WATCHDOG(4400)-20261115-1154.dmp`), Kernel-Power 41 at 11:56:13 |

### The 11:54 incident in detail (dev build, validation layer on)

1. **Configuration.** Bistro Exterior, path tracer at 1920 x 1009, 1 sample per pixel, 4
   bounces, DLSS Ray Reconstruction, weather on (coverage 0.58, golden-hour preset, no rain),
   vsync off.
2. **Steady state for five minutes.** Frames took 25-34 ms. VRAM held at 2,310 of 7,328 MiB.
   0 validation errors, 0 logged errors.
3. **746.37 s (11:54:42): the last normal status line.** CPU 33.3 ms, GPU 34.1 ms, slowest
   submit-to-present 37 ms. The GPU time had drifted only from 32.3 to 34.1 ms: no ramp, no slow
   frame.
4. **749.55 s: `GPU has not finished 'frame' after 2 s`.** The CPU was blocked in the frame-fence
   wait (`waitForFrameFence`), so the GPU had stopped completing work about 2 s earlier, around
   747.5 s.
5. **The fence wait then returned without a device-loss error.** Windows signals pending fences
   when it resets a hung context. Rendering continued to the next submit.
6. **751.33 s: `vkQueueSubmit2` returned `VK_ERROR_DEVICE_LOST`.** The GPU-hang report followed,
   but the NVIDIA checkpoint query returned **no checkpoints** (section 4.1).
7. **11:54:52: the process crashed during shutdown.** Access violation (null read) inside
   NVIDIA's user-mode driver (`nvwgf2umx`), in `%LOCALAPPDATA%\CrashDumps\sponza_renderer.exe.2972.dmp`.
   This is a consequence of the device loss, not its cause.
8. **The display never recovered.** Windows had last saved its "alive" timestamp at 11:51:49.
   The user powered the PC off; it booted at 11:56:13 (Kernel-Power 41, bugcheck 0, no
   power-button timestamp).
9. **Windows queued the reports at 11:56 and 11:59:** LiveKernelEvent 141 (GPU engine timeout
   detected) and 1b8, with dumps in `C:\Windows\LiveKernelReports\WATCHDOG*\`. Those folders are
   administrator-only and were not opened.

### Answers to the investigation's questions

1. **Last completed CPU frame:** frame ≈ 34,630 (746.4 s plus about a second of frames).
2. **Last submitted GPU work:** one of the two frames in flight, submitted about 747.5 s.
3. **Last confirmed completed GPU work:** the frame before it. Nothing records which pass
   completed last.
4. **Last pass entered or completed:** **unknown.** The checkpoints were empty (section 4.1).
5. **Where the CPU was blocked:** in the frame-fence wait (`vkWaitForFences`). It was not stuck
   in a queue submission or a semaphore.
6. **Did the GPU stop making progress?** **Yes.** No fence signal for more than 2 s, then a
   Windows engine-timeout reset (141).
7. **Did the watchdog capture evidence?** The fence watchdog logged correctly. The main-thread
   watchdog was not needed: the CPU was not hung, and the device loss came 3.8 s after the stall.
8. **Do the failures share one execution point?** Unknown for lack of checkpoints. All three
   display-loss incidents share the **same Windows signature (141 + 1b8)**, and the two whose
   scene is known were in Bistro.

---

## 2. Confirmed evidence

- **The trigger is a Windows GPU engine timeout during an ordinary frame** (141 in every
  incident). That means a GPU job ran for more than about 2 s without completing or being
  preempted.
  - An application's workload can cause this: a very long dispatch, an invalid memory access
    that leaves the GPU stuck, or a wait that never completes.
  - So can a driver fault or system instability.
  - **141 alone does not prove a driver bug.**
- **The severe part is that the display does not recover after the reset.** A timeout normally
  ends with a blinking screen and a recovered desktop; here the reset was followed by 1b8, no
  signal and a hard power-off.
  - What 1b8 means could not be determined from available information (no debugger, dumps
    unreadable).
  - At every boot Windows logs `\Driver\WUDFRd failed to load, Device ROOT\DISPLAY\0000`: a
    virtual (indirect) display device, consistent with the Meta Quest virtual monitor. Whether it
    affects recovery is unknown (hypothesis).
- **This PC had a GPU engine timeout on 2026-10-27, before the engine existed.**
- **Not memory pressure:** 2.3 of 7.3 GB of VRAM in use, constant.
- **Not gradual overload:** the frame time was steady to the end.
- **Core validation was on all session** (Sponza, Bistro Interior, Bistro Exterior) with **0
  validation errors**. This rules out the API misuse core validation detects:
  - wrong image layouts
  - destroyed or in-use objects
  - invalid descriptor bindings at bind time
  - command buffer lifecycle errors
  - fence and semaphore misuse

  It does **not** rule out synchronization hazards (synchronization validation was not enabled)
  or out-of-bounds shader accesses (GPU-assisted validation was not enabled).
- **The scene data is valid.** The new CPU validator (`--scene-validate`) runs the engine's own
  loaders, texture decoding and material classification, and checks every index the GPU follows:
  - index ranges against the BLAS `maxVertex` and the vertex buffer
  - material, texture and image indices
  - mip sizes against their format
  - non-finite positions, normals, tangents and texture coordinates
  - singular instance transforms
  - the 24-bit custom-index limit

  **Bistro Exterior, Bistro Interior and Sponza: 0 errors, 0 warnings.**

---

## 3. Bistro vs Sponza (CPU-measured and logged)

| | Sponza | Bistro Interior | Bistro Exterior |
|---|---|---|---|
| Vertices / triangles | 2.05 M / 3.75 M | 0.79 M / 1.05 M | 2.87 M / 2.83 M |
| Primitives / meshes = BLAS / TLAS instances | 405 / 115 / 115 | 2,062 / 1,186 / 1,186 | 1,591 / 1,296 / 1,296 |
| Materials / textures | 28 / 72 (BC7 + BC5, 1.5 GiB) | 71 / 213 (BC1/3 + BC5, 488 MiB) | 132 / 406 (BC1/3 + BC5, 928 MiB) |
| Alpha-tested / blended / glass materials | 0 / 1 / 0 | 4 / 0 / 9 | 12 / 0 / 7 |
| **Non-opaque triangles (run the any-hit shader)** | **8,140** | **288,752** (249,164 glass) | **291,394** (foliage) |
| Non-opaque BLAS geometries | 48 | 692 | 225 |
| Emissive triangles / point lights | 8,098 / 23 | 44,024 / 4 | 26,498 / 0 |
| BLAS memory | 81 MiB | 21 MiB | 64 MiB |
| VRAM in use (engine) | 2.4-3.0 GB | 2.05 GB | 2.31 GB |
| Path tracer frame, 1920 x 1009, DLSS-RR, weather on | 9-17 ms | 22-25 ms | 25-34 ms |
| Degenerate (zero-area) triangles | 30 | 2 | 19 |
| Validator errors | 0 | 0 | 0 |
| World scale (scene units per m) / hydrology texture | 1.0 / 182 x 238 | 1.29 / 61 x 152 | 1.82 / 362 x 768 |

**What Bistro exercises differently:**
- **36 times more non-opaque geometry.** Every ray through foliage or glass invokes the any-hit
  shader once per candidate triangle, and the number of candidates per ray has no bound the shader
  controls.
- **More of the glass shader paths:** thin-glass pass-through, the glass pipeline variant and
  transmissive shadow filtering.
- **No point lights in Exterior:** sun and emissive sampling only.
- **10 times more BLAS instances.**
- **DDS BC1/BC3 textures** instead of BC7.

No malformed or unsupported data was found.

---

## 4. Confirmed defects

### 4.1 GPU checkpoints were read with the wrong query, so the device loss named no pass (confirmed result, likely cause)
`src/renderer/vk_common.cpp` (`reportGpuHang`). The device runs with synchronization2, but
checkpoint data was read with `vkGetQueueCheckpointDataNV`, and at 11:54 it returned nothing.
With synchronization2 the extension provides `vkGetQueueCheckpointData2NV`
(`VkCheckpointData2NV`). I believe the old query is not usable in that configuration; I did not
verify this against the specification text. **Fixed:** query the *2 variant first, fall back to
the old one, and log both outcomes.

### 4.2 The shutdown after a device loss crashed inside the NVIDIA driver (confirmed)
11:54:52. After `VK_ERROR_DEVICE_LOST` the engine unwound normally: it saved settings, destroyed
every Vulkan object and released DLSS/NGX on a lost device. The process then crashed in
`nvwgf2umx` (null read). It is not shown whether this worsens the display recovery (it happened
about 9 s after the stall began), but nothing useful can come from driving a lost device.
**Fixed:** after the hang report is written and committed, the process ends immediately (exit
code 70) and Windows releases its GPU state.

### 4.3 Unbounded per-ray work in non-opaque traversal (confirmed property; **not shown to be the cause**)
`shaders/pathtrace.rahit` and the rasterizer's `traceShadowRay` in `shaders/surface.glsl`. Every
other loop in the path-tracing shaders is bounded:
- the path loop at 257 iterations
- glass pass-through at 8 per path
- the bounce limit (4 in your settings)
- the light loops by the light count
- the ray-query loop for mirror hit distances (opaque rays only)

The any-hit invocation count per ray, however, is limited only by the geometry, and Bistro has
36 times Sponza's non-opaque triangles. **Hardened:** at most 256 non-opaque candidates per ray.
After that, the path tracer accepts the current hit (`terminateRayEXT`) and the shadow query
counts the ray as blocked. Only rays crossing more than 256 alpha-tested or glass triangles
change.

### 4.4 Diagnostic gaps (confirmed)
The incident log could not say where the camera was or which GPU passes dominated, and there was
no way to enable synchronization or GPU-assisted validation. All are fixed (section 5).

**No synchronization violation, resource-lifetime violation or out-of-bounds access was
confirmed.**

Reviewed and found sound:
- **Scene switch, texture / material / environment reloads, swapchain recreation:** each idles
  the device before replacing resources.
- **Hydrology grid resize:** it idles the device and is recorded first in the frame, before
  anything binds the weather sets.
- **Per-slot staging buffers:** each is written only after that slot's fence.
- **Weather images read by the previous frame:** the frame-start barrier covers them.
- **Acceleration structures:** static, no per-frame builds.

A full barrier-by-barrier audit needs synchronization validation on the GPU (Stage 2 of section
10).

---

## 5. Fixes and diagnostics implemented

| Change | File(s) |
|---|---|
| Checkpoints via `vkGetQueueCheckpointData2NV`, fallback to the old query | `src/renderer/vk_common.cpp` |
| `VK_EXT_device_fault` enabled when supported. On device loss the log records the driver's description, every fault address with its type (invalid read / write / execute, instruction pointer) and vendor codes, or says no address was reported (which points to a timeout rather than a memory fault) | `src/renderer/vulkan_context.cpp`, `vk_common.cpp` |
| Immediate process exit after device loss, once the report is on disk (exit code 70; the next start keeps the log as a crash log) | `vk_common.cpp` (`throwVkError`) |
| Non-opaque candidate cap of 256 per ray | `shaders/pt_common.glsl`, `pathtrace.rahit`, `surface.glsl` |
| Status line every 2 s adds the camera position, yaw and pitch, and the four most expensive GPU passes | `src/core/application.cpp` (`writeTrail`) |
| `--validation-sync` (synchronization validation) and `--validation-gpu` (GPU-assisted validation), via `VkValidationFeaturesEXT` | `vulkan_context.cpp/.h`, `application.cpp/.h`, `main.cpp` |
| `--scene-validate <scene>`: CPU-only scene data validator | `src/debug/scene_validation.*` (new) |
| `--device-loss-test`: exercises the real device-loss handler without a GPU | `main.cpp` |
| Incident log preserved | `docs/incidents/incident-20261115-1154-bistro-device-lost.log` |

These measures were already in place from earlier sessions: the main-thread hang watchdog
(process dump after 10 s), the `[TRAIL]` status lines committed to disk, crash-log retention and
the 1 s frame overload guard.

## 6. CPU tests and results

| Test | Result |
|---|---|
| Release and dev builds (C++ and all shader variants through glslang) | Clean |
| `--scene-validate` Bistro Exterior / Interior / Sponza | 0 errors, 0 warnings each (table in section 3) |
| `--device-loss-test`, release and dev | Report logged, log committed, exit code 70 |
| `--watchdog-test`, release and dev | Dump written 1.6 s after the stop, stage named |
| `--weather-test`, release and dev | 44 passed, 0 failed |
| Engine dump 2972 stack walk (dbghelp, matching dev PDB) | Null read in `nvwgf2umx` during shutdown after the device loss |

Not tested: any GPU behaviour of the changes. That covers the new checkpoint query, device-fault
reporting, the candidate cap, the validation modes and the status-line additions.

## 7. Hypotheses, ranked by evidence

1. **A GPU workload that stops completing in Bistro, cause undetermined; display recovery then
   fails at the system level.** The two most strongly supported points: the engine's GPU work
   triggered the timeout, and the PC failed to recover afterwards. What made one frame exceed
   2 s is unknown. The candidates follow; none is confirmed.
2. **A pathological traversal: any-hit storms in foliage or glass.** Bistro-specific (36 times the
   non-opaque geometry). It depends on the view, which fits a sudden event after minutes of
   steady frames. Now capped (4.3); the status line's camera position will tell where.
3. **An invalid GPU memory access not caught by core validation.** In ray tracing or in the new,
   GPU-untested weather code (bindings 9/22/23/24, two-row hydrology grid), which ran in this
   session for the first time. Sponza ran the same code for 7 minutes without trouble, and the
   scene data is valid. `VK_EXT_device_fault` and GPU-assisted validation would show this.
4. **A synchronization hazard.** Core validation was clean, and resource replacement is
   conservative (device idle). Not excluded until synchronization validation runs.
5. **A driver or OS fault in this configuration** (ray tracing with shader execution reordering,
   DLSS-RR, Windows Insider build 26300, a virtual display device). Supported only indirectly:
   - the 10-27 timeout before the engine existed
   - the failed recovery
   - the driver crash during shutdown
6. **System power or thermal instability under sustained full GPU load.** Bistro keeps the GPU
   100 % busy (uncapped, about 30 fps). Not assumed and not supported by WHEA (0 records).

## 8. Remaining risks

- The trigger is unknown. **Bistro with the path tracer must still be treated as able to hang
  this PC.**
- The candidate cap bounds one kind of work; it does not bound a hardware or driver hang.
- The weather fidelity changes have not been validated on the GPU.

## 9. GPU diagnostic limitations

- **Checkpoints mark where the GPU was** (the start of a profiler zone), not which instruction
  failed. The pass named last may be the victim rather than the culprit.
- **`VK_EXT_device_fault` support** on this driver is unconfirmed until a device loss occurs (the
  log states whether it was enabled).
- **GPU-assisted validation is very slow on ray-tracing pipelines** and could itself push a frame
  toward the timeout: use it only at a small window size, briefly.
- **The kernel dumps (`WATCHDOG*.dmp`) are the best available evidence and are unread.** They
  need administrator rights to copy and a debugger (WinDbg, not installed) to analyse.
- **NVIDIA Nsight Aftermath** would give GPU crash dumps with the faulting shader, but needs the
  SDK (download and licence acceptance by you).

## 10. Staged GPU validation plan (each stage needs your explicit approval)

Rules for every stage:
- Vsync on (`--vsync 1`), nothing else using the GPU (no Quest Link, no recording).
- Stop immediately at any "GPU has not finished" warning, flicker or stutter.
- Send the log after each stage.
- Bistro only from Stage 3, and only after Sponza passes.

| Stage | What | Purpose |
|---|---|---|
| 0 (no GPU) | Copy `C:\Windows\LiveKernelReports\WATCHDOG\WATCHDOG-20261115-1154.dmp` and `WATCHDOG4400\WATCHDOG4400-20261115-1154.dmp` (administrator PowerShell) to a folder I can read; optionally install WinDbg (Microsoft Store) so I can run `!analyze -v` on them | The kernel's view of the timeout and the reset failure |
| 1 | `build\dev\bin\sponza_renderer.exe --vsync 1 --weather off --render-mode pt` (core validation is on in dev), 3 min | Confirms the new diagnostics start: "checkpoints enabled; device fault reports enabled/not available" |
| 2 | `... --validation-sync --vsync 1 --render-mode pt --weather golden_hour_cumulonimbus`, Sponza, 3 min | Synchronization hazards in the frame (including the weather passes) |
| 3 | Bistro Exterior, rasterizer: `--scene assets\scenes\Bistro_v5_2\BistroExterior.fbx --no-ray-tracing --vsync 1 --weather off`, 3 min | Bistro without ray tracing |
| 4 | Bistro Exterior, path tracer, **custom denoiser** (`--render-mode pt --denoiser custom --weather off --vsync 1`), 5 min | Isolates DLSS-RR |
| 5 | Bistro Exterior, path tracer, DLSS-RR (`--render-mode pt --denoiser dlss-rr --weather off --vsync 1 --validation-sync`), 5 min | Compared with stage 6: isolates the weather code |
| 6 | Bistro Exterior, the incident configuration (DLSS-RR, weather golden hour) with vsync on, 5 min, walking the area where it failed | Reproduction under control; if it fails, the log now names the camera position, passes, checkpoints and fault type |
| 7 (optional) | `--validation-gpu`, 1280 x 720, Bistro Exterior path tracer, 1 min | Out-of-bounds shader accesses |

If a stage fails, the next stage is not run until the new evidence has been analysed.
