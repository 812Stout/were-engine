"""Stage 2 benchmark matrix: Sponza and Bistro, with and without weather, Raster / Hybrid / Path Tracing.

Usage: python -I tools/stage2_bench.py [--exe <release exe>] [--out docs/benchmarks/stage2.txt]
Release build, --benchmark (warm-up, then averaged timings), 1920x1080 window (1920x1061 swapchain
under the title bar, as the earlier baselines). Path tracing is bounded exactly as in
run_baseline.ps1 (1 spp, 4 bounces, DLSS-RR, 60 fps cap). Stops at the first run that does not shut
down cleanly (safety rule: investigate before escalating).
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPONZA = os.path.join(ROOT, "assets", "scenes", "main1_sponza", "NewSponza_Main_glTF_003.gltf")
BISTRO = os.path.join(ROOT, "assets", "scenes", "Bistro_v5_2", "BistroExterior.fbx")
COMMON = ["--no-settings", "--benchmark", "--frames", "600", "--width", "1920", "--height", "1080", "--vsync", "0",
          "--no-validation"]
WEATHER = {"no weather": ["--weather", "off"], "weather clear": ["--weather", "clear", "--sky-quality", "low", "--weather-freeze"]}
MODES = {"raster": ["--render-mode", "raster"], "hybrid": ["--render-mode", "hybrid"],
         "pt": ["--render-mode", "pt", "--pt-spp", "1", "--pt-bounces", "4", "--fps-cap", "60", "--denoiser", "dlss-rr",
                "--rr-scale", "0.667"]}
SSL_ZONES = ["SSILVB Trace", "SSILVB Temporal", "SSILVB Denoise", "SSR Trace", "SSR Temporal", "Indirect Resolve",
             "Transparent Pass", "Screen-Space Lighting"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", default=os.path.join(ROOT, "build", "release", "bin", "sponza_renderer.exe"))
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "benchmarks", "stage2.txt"))
    a = p.parse_args()
    lines, table = [], []
    for scene_name, scene in [("sponza", SPONZA), ("bistro", BISTRO)]:
        for wname, wargs in WEATHER.items():
            for mode, margs in MODES.items():
                label = f"{scene_name} {mode}, {wname}"
                args = COMMON + ["--scene", scene] + wargs + margs
                print("===", label, flush=True)
                r = subprocess.run([a.exe] + args, cwd=os.path.dirname(a.exe), capture_output=True, text=True)
                log = r.stdout + r.stderr
                keep = [l for l in log.splitlines() if re.search(r"BENCHMARK|device lost|Shut down|\[ERROR\]", l)
                        and "shader execution reordering" not in l]
                lines += [f"\n=== {label}", "args: " + " ".join(args)] + keep + [f"exit code: {r.returncode}"]
                if r.returncode != 0 or "Shut down cleanly" not in log:
                    lines.append("STOPPED: run did not shut down cleanly; investigate before escalating.")
                    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
                    sys.exit(f"STOPPED after {label} (exit {r.returncode})")
                res = re.search(r"BENCHMARK result: .*?frame ([0-9.]+) ms .*?GPU ([0-9.]+) ms", log)
                dist = re.search(r"BENCHMARK GPU time distribution: p50 ([0-9.]+).*?p99 ([0-9.]+)", log)
                cfg = re.search(r"BENCHMARK config: (\d+x\d+)", log)
                passes = re.search(r"BENCHMARK GPU passes \(ms\): (.*)", log)
                zones = {k.strip(): float(v) for k, v in re.findall(r"([A-Za-z\- ]+?)=([0-9.]+)", passes.group(1))} if passes else {}
                ssl = zones.get("Screen-Space Lighting")
                table.append((label, cfg.group(1) if cfg else "?", float(res.group(1)), float(res.group(2)),
                              float(dist.group(2)) if dist else 0.0, ssl,
                              {z: zones[z] for z in SSL_ZONES if z in zones}))
    out = ["# Were stage 2 benchmarks (release, RTX 5060 Ti)", "",
           f"{'run':34s} {'size':10s} {'frame ms':>9s} {'GPU ms':>8s} {'GPU p99':>8s} {'SSL ms':>7s}"]
    for label, size, frame, gpu, p99, ssl, _ in table:
        out.append(f"{label:34s} {size:10s} {frame:9.3f} {gpu:8.3f} {p99:8.3f} {ssl if ssl is not None else float('nan'):7.3f}")
    out.append("\nStage 2 passes (ms):")
    for label, *_, zones in table:
        if zones:
            out.append(f"  {label:32s} " + "  ".join(f"{k}={v:.3f}" for k, v in zones.items()))
    text = "\n".join(out) + "\n\n# Raw benchmark lines\n" + "\n".join(lines) + "\n"
    open(a.out, "w", encoding="utf-8").write(text)
    print("\n".join(out))


if __name__ == "__main__":
    main()
