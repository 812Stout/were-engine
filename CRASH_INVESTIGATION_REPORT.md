# Crash investigation report - Were Engine

Date: 2026-11-15. Machine: RTX 5060 Ti 8 GB (driver 32.0.16.1088 = 610.88), Ryzen 5 5500, 32 GB RAM,
Gigabyte B550 EAGLE WIFI6, Windows 11 build 26300 (Insider preview), monitor Sceptre M24 plus a
"Meta Virtual Monitor" display device (Quest Link / Air Link).

**Nothing in this report was verified on the GPU.** The renderer was not launched, as instructed.
Everything below comes from Windows' own records, the crash dumps on disk, reading the code, CPU-only
builds and CPU-only tests.

## Verdict in short

- **The root cause of the system crashes is not identified.** The evidence is not sufficient.
- **Both incidents were GPU timeouts.** Windows wrote a "video engine timeout" dump (LiveKernelEvent
  141) at 12:02 and at 22:29 on 2026-11-14. That means a GPU job did not finish or yield in time and
  Windows tried to reset the graphics driver. On this machine the reset did not recover: the display
  stayed off and the system hung (looping audio is what a frozen system sounds like).
- **It is not specific to the weather code.** The first incident happened with the Phase 6 build,
  before any Phase 7 code existed.
- **"The engine is simply too demanding" is not supported by the evidence.** At the settings saved at
  the moment of the crash (1 sample per pixel, 4 bounces) the path tracer measured 15-24 ms per frame
  on this card in Phase 6. That is a full GPU load, like any ray-traced game, but nowhere near the
  2 s a job needs to trip the timeout. The weather's GPU cost is unmeasured, but every loop in it is
  bounded and my estimate of its worst case is tens of milliseconds, not seconds.
- **One severe engine bug was found and fixed**, but it is a different failure: a thread race in the
  water simulation that crashed the engine process at start-up four times last night. It closes the
  program; it cannot take the display or the system down.
- **This PC has a history of the same symptoms without the engine**: a GPU timeout on 2026-10-27 and
  24 unexpected shutdowns between 2026-10-24 and 2026-11-12, all before the engine's first file was
  created (2026-11-12 21:04). I am not concluding hardware or driver fault from that - but the
  engine cannot be the only cause of events that predate it.

**The engine must not be considered stable. Runtime testing (section 9) is required.**

## 1. Exact crash symptoms

Reported by the user:

- Incident 1 (2026-11-14, about 12:00): monitor lost signal, then an unexpected shutdown.
- Incident 2 (2026-11-14, about 22:29): Bistro scene, rain. Display turned off, audio went into a
  loud rapid stutter loop, system unresponsive.

What Windows recorded (times are local, CST):

| Time | Record | Meaning |
| --- | --- | --- |
| 12:02 | `LiveKernelReports\WATCHDOG\WATCHDOG-20261114-1202.dmp` (LiveKernelEvent 141) and `WATCHDOG4400-20261114-1202.dmp` (LiveKernelEvent 1b8) | GPU engine timeout: incident 1 |
| 12:03:43 | Kernel-Power 41, bugcheck 0, `PowerButtonTimestamp` set | Restart after a power-button press; no blue screen happened |
| 22:18:51 | Application Error, `sponza_renderer.exe` (dev), access violation | Engine process crash (the hydrology race, section 3.1) |
| 22:29 | `WATCHDOG-20261114-2229.dmp` (141) and `WATCHDOG4400-20261114-2229.dmp` (1b8) | GPU engine timeout: incident 2 |
| 22:29:52 | `build\dev\bin\sponza_settings.ini` and `imgui_layout.ini` written | The engine ran its normal shutdown path within a minute of the timeout (settings are only saved on exit) |
| 22:31:40 | Kernel-Power 41, bugcheck 0 | Restart without a clean shutdown; no blue screen |
| 23:08:45, 23:09:21, 23:10:10 | Application Error, `sponza_renderer.exe` (release, release, dev), access violation | Three more engine process crashes, same bug |

## 2. Evidence collected

All read-only.

- **System event log.** Kernel-Power 41 for every incident with bugcheck code 0 (no blue screen, so
  no kernel minidump: `C:\Windows\Minidump` and `MEMORY.DMP` do not exist). No WHEA hardware-error
  events in 30 days. No `nvlddmkm` driver events on 2026-11-14 (the only ones in 60 days are two
  event-153 entries on 2026-10-27 11:49, together with that day's timeout dump).
- **Live kernel reports.** Listed through the Windows Error Reporting events. The dumps themselves
  are in `C:\Windows\LiveKernelReports`, which needs administrator rights; I did not elevate, so the
  dumps were **not opened**. They would show which GPU engine timed out (3D, compute, video
  encode) and the driver's state.
- **History before the engine.** One GPU timeout dump on 2026-10-27; a `ResourceTimeout` report on
  2026-10-31; "previous shutdown was unexpected" (event 6008) 24 times between 2026-10-24 and
  2026-11-12. I cannot tell from the log how many of those were deliberate hard power-offs.
- **Engine process dumps.** `%LOCALAPPDATA%\CrashDumps\sponza_renderer.exe.{27076,23816,22768,6612}.dmp`.
  I wrote a small stack walker (dbghelp) and resolved them against the matching PDB: all four are
  `weather::HydrologyWorker::waterDepthAt` at `hydrology.cpp:682`, reading address 0x7bb4 / 0x2a164 /
  0x223f4 - a null array pointer plus a cell offset.
- **Engine log of the crash session: lost.** The log was opened with "truncate" at every start and
  only flushed on warnings, so the next start erased it. This is defect 3.2.
- **Engine settings at the crash** (`build\dev\bin\sponza_settings.ini`, written 22:29:52): path
  tracer, 1 sample per pixel, 4 bounces, DLSS Ray Reconstruction, vsync off, weather on, cloud view
  steps 72, light steps 8, precipitation and wet surfaces on, shadow maps 4096.
- **What ran at 12:02.** My own last GPU run of that session ended at 11:38. Between 11:57 and
  12:02 only the user was at the machine (the session shows a question about VR at 11:57). Whether the
  engine was running at 12:02 is known only from the user's statement.
- **Code review.** The frame loop, synchronisation, swapchain handling, the whole weather renderer
  and its seven compute shaders, the weather hooks in the path tracer, the hydrology simulation and
  its threading (sections 3-5).
- **Before/after Phase 7 comparison.** There is no version control in this folder, so a diff was not
  possible. The comparison rests on the fact that incident 1 predates the Phase 7 code.

## 3. Confirmed defects

### 3.1 Data race in the hydrology snapshot (engine process crash) - FIXED

`HydrologyWorker::publish()` took the texel array out of the published snapshot "to reuse the
allocation", released the lock, and packed new data for a fraction of a millisecond. During that
window the snapshot still claimed its size but had no texels. The main thread's audio code
(`application_weather.cpp`, nine `waterDepthAt` calls per frame) then read through a null pointer.

- Proof: four crash dumps resolve to this line. With the old code restored, the new regression test
  crashes (exit 139); with the fix it passes in both builds.
- Effect: the engine closes at start-up or shortly after, whenever weather is enabled. It does not
  explain a display loss: the fault is in ordinary CPU memory, and the GPU upload path
  (`copyTexels`) already rejected an empty snapshot.
- Fix: the worker packs into its own spare array and exchanges it with the snapshot under the lock.
  All readers additionally check that the array matches the grid size.

### 3.2 The log did not survive a crash - FIXED

The log file was truncated on every start and buffered, so the evidence of both incidents was
destroyed by the next launch, and the tail of every abnormal run was cut mid-line. See section 6.

### 3.3 Unbounded waits and unguarded GPU inputs - HARDENED (not shown to have caused anything)

- `vkAcquireNextImageKHR` waited with an infinite timeout.
- No ray was checked before tracing. A NaN or infinite ray is undefined behaviour for hardware ray
  traversal and is a known way to hang a GPU. I found **no path that produces one** - the hydrology
  simulation clamps its outputs and the test confirms finite values - but nothing would have stopped
  one either.
- The path loop was `for (;;)` with exits that depend on its own logic.

## 4. Possible causes of the system crashes, ranked by evidence

1. **System-level instability under sustained GPU load (driver, Windows preview build, or
   hardware), with the engine as the trigger.** For: the same record type and many unexpected
   shutdowns exist from before the engine; a driver reset that fails to recover and takes the whole
   system down is not something an application can normally cause through the Vulkan API; the
   engine ran for many hours at the same settings in Phases 2-6 (self-tests, audits, benchmarks)
   without an incident; Windows is an Insider build. Against: both recent incidents happened while
   the engine was in use. Not provable from here.
2. **A second GPU consumer competing with the path tracer.** A "Meta Virtual Monitor" device is
   installed and the user asked about PC VR three minutes before incident 1. If Quest Link or
   another capture/encode client was active, its video-encode engine can time out when the 3D
   engine is saturated - and "141" does not say which engine timed out. Speculative until the dump
   is read or the user confirms what else was running.
3. **A GPU-side fault in the engine that static review did not find** (a hung shader, an invalid
   resource access). For: timing. Against: validation was on in the dev build for all earlier
   automated runs with zero errors logged for Phases 2-6; the weather code's loops, image layouts
   and resource lifetimes were re-read line by line for this report without finding a defect; the
   first incident did not involve the weather code. Phase 7 itself has never run under automated
   validation, so this cannot be excluded.
4. **Running out of the 8 GB of video memory.** For: Phase 3 measured that Windows silently moves
   allocations to system memory near the budget and frames become 40 times slower, which could push
   one GPU job past 2 s. Against: Bistro Exterior measured 2.3 GB in Phase 6 and the weather adds
   about 20 MB plus four screen-sized images. Only plausible if other programs held several GB.
5. **Uncapped frame rate without vsync.** Unlikely for incident 2: the path tracer runs at tens of
   frames per second, and a 240 fps cap has been active since Phase 7.
6. **Excessive single-job cost from settings.** Possible in principle (the UI allows 16 samples x 16
   bounces), but the saved settings show 1 x 4.

## 5. What the code review covered and found

- **Frame loop and synchronisation** (`renderer.cpp`): two frames in flight, one fence per frame,
  semaphores per swapchain image, fence reset only after a successful acquire, swapchain recreation
  behind `vkDeviceWaitIdle`. No defect found. Device loss is not recovered: it throws, the program
  logs and exits. I kept it that way on purpose - re-creating a device right after a driver reset
  cannot be tested here and could make a hang worse. It now writes a hang report first.
- **Weather renderer** (`weather_renderer.cpp`): all images stay in one layout; the two descriptor
  sets are written only at creation, resize and grid changes, each behind `vkDeviceWaitIdle`; the
  hydrology texture is replaced only when idle; staging buffers are per frame slot. No defect found.
- **Weather shaders**: every loop has a constant or clamped bound (cloud march at most 4 x 256
  steps, light march at most 8, air 8-20, shadow map 20, rain 4 layers). All texel fetches are
  clamped to the grid. Quality values are clamped on the CPU before they reach the shader.
- **Frame limiter / vsync**: the limiter only sleeps on the CPU; it cannot stall the GPU.
- **Threading**: defect 3.1. The other worker interfaces go through mutex-guarded copies.
- **Memory budgets**: the engine warns at 80 % of the budget at start-up and shows usage in the UI.
  Allocation failures throw and end the run. VRAM is now also written to the trail every 2 s.

## 6. Fixes and safeguards implemented

| Change | Files | Verified how |
| --- | --- | --- |
| Hydrology race fixed; readers bounds-checked | `src/weather/hydrology.{h,cpp}` | New threaded test; fails on old code, passes on new |
| Water-grid values sanitised before upload, non-finite cells logged once | `hydrology.cpp` | Builds; existing "texels are finite" test |
| Logs kept (`.prev1`-`.prev5`), every line flushed, errors committed to disk | `src/core/log.{h,cpp}` | Offline harness |
| Crash marker: a run that never shut down gets its log kept as `.crash-<date>-<time>.log` and announced at the next start | `log.cpp`, `main.cpp` | Offline harness |
| Status trail: one line every 2 s, committed to disk (scene, mode, settings, weather, frame/GPU time, VRAM, errors) | `log.cpp`, `application.{h,cpp}` | Builds; trail writer tested in the harness. Never run in the engine |
| GPU hang report: named checkpoints per GPU pass (`VK_NV_device_diagnostic_checkpoints`), reported on device loss or a 20 s stall | `vk_common.{h,cpp}`, `vulkan_context.cpp`, `gpu_profiler.cpp`, `renderer.cpp` | Builds only |
| Swapchain acquire bounded to 20 s | `renderer.cpp` | Builds only |
| GPU overload guard: frames over 1 s are logged; three in a row switch to the rasterizer, then weather off - logged as errors, never silent; measurement runs only warn | `application.cpp` | Builds only |
| Ray validation before every trace and ray query; hard bound on the path loop | `shaders/pathtrace.rgen` | Compiles in all 96 variants |
| Wet-surface outputs sanitised (normal, roughness, flow) | `shaders/weather_surface.glsl` | Compiles |
| `--weather off` starts without weather regardless of saved settings (needed for staged testing) | `application_weather.cpp`, `main.cpp` | Builds only |
| README: system requirements, crash diagnostics, known limitation | `README.md` | - |

No visual setting, default or feature was changed. The overload guard only acts when frames exceed
one second.

## 7. Tests completed

- Development and release builds: exit 0, no errors, no compiler or shader warnings. 142 SPIR-V
  files, 96 of them ray generation variants.
- `--weather-test` (CPU only): 37 of 37 passed in both builds, including the new check "snapshot
  queries are safe while the worker publishes" (5.6 million queries against 130+ snapshot versions).
- The same test against the old code: segmentation fault. (This left one more
  `sponza_renderer.exe` crash entry in Windows at about 00:26 on 2026-11-15 - that one is mine.)
- Logger harness: clean runs rotate the logs; a run killed without shutdown is detected at the
  next start and its log, including the last unflushed line and the trail, is preserved.
- Shader validation: compiled with glslang as part of the build. `spirv-val` is not installed, so
  no separate SPIR-V validation was run.

## 8. Tests NOT completed

- Anything on the GPU: the engine has not been started since the changes. Unverified: that it
  starts, that the checkpoint extension is accepted by the driver, that the ray checks cost nothing
  measurable, that the trail and overload guard behave in a real session.
- The self-test, path-tracer audit, glass test, exploration test and benchmarks (all need the GPU).
- Vulkan validation of the Phase 7 weather passes.
- Reading the kernel timeout dumps (administrator rights needed).
- Any reproduction of the system crash.

## 9. Remaining risks

- The cause of the GPU timeouts is unknown, so they can happen again. Nothing here prevents a
  driver or hardware fault; the changes make an engine-side cause less likely and make the next
  occurrence diagnosable.
- Device loss still ends the program.
- The new diagnostics are untested at runtime. The riskiest is enabling
  `VK_NV_device_diagnostic_checkpoints` at device creation; if start-up fails after this change,
  that is the first suspect.
- The ray checks add a few comparisons per ray in every path-tracer variant; the cost is unmeasured.
- Phase 7's known gaps (PHASE7_REPORT.md) are unchanged.

## 10. Staged runtime validation plan

Save your work and close other GPU programs first (games, Quest Link, browsers with video). Stop at
the first stage that misbehaves and send me `build\dev\bin\sponza_renderer*.log`. After any crash,
start nothing else: the next engine start preserves the crashed run's log by itself.

Stage 0 - outside the engine (optional, most informative):
- Open an administrator PowerShell and copy `C:\Windows\LiveKernelReports\WATCHDOG\WATCHDOG-20261114-*.dmp`
  and `WATCHDOG4400\*20261114*.dmp` somewhere I can read. They say which GPU engine timed out.
- Tell me whether Quest Link, Air Link, Virtual Desktop or a recording tool was running in either
  incident, and whether the earlier "unexpected shutdowns" were you switching the PC off.
- Run a ray-traced game or benchmark you already own for 15 minutes. If the display drops there
  too, the engine is not the cause.

Stage 1 - CPU only (safe): `build\dev\bin\sponza_renderer.exe --weather-test` -> expect 37 passed.

Stage 2 - rasterizer, no weather, vsync on, 2 minutes:
`build\dev\bin\sponza_renderer.exe --no-ray-tracing --vsync 1 --weather off`
(`--weather off` is new: your saved settings have weather enabled, and this overrides them for the
run.) Check that the log has a
`GPU hang diagnostics:` line and `[TRAIL]` lines every 2 s.

Stage 3 - existing automated suite, no weather: `--self-test --weather off` (expect 60 checks, exit 0). This also
checks that the ray guards did not change the path tracer.

Stage 4 - path tracer, Sponza, no weather, vsync on, 5 minutes: `--render-mode pt --vsync 1 --weather off`.

Stage 5 - weather on Sponza, vsync on: `--render-mode pt --vsync 1 --weather partly_cloudy`, 5 minutes; then
`--weather heavy_rain`, 5 minutes.

Stage 6 - the crash scenario: Bistro Exterior with `--weather heavy_rain`, vsync on, 10 minutes.
Watch VRAM in F10. Only if this is clean, repeat with vsync off.

If the display drops again: wait 30 s before forcing a restart (it gives the engine time to write
the hang report), then start the engine once and send the `.crash-*.log` it reports.
