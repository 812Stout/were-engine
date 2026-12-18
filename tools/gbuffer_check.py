"""Stage 1 correctness check: the raster G-buffer against the forward debug views.

Renders each forward debug view and the G-buffer view that decodes the same quantity from the same
camera, captures the HDR target (--hdr-capture, before tone mapping) and compares them per pixel.
Differences are expected only where transparent surfaces cover opaque ones (the forward views show
the transparent surface, the G-buffer keeps the opaque one behind it) and at the G-buffer's storage
precision (16-bit float normals / roughness / AO, 8-bit sRGB base colour, 8-bit metallic).

Usage: python -I tools/gbuffer_check.py [--scene <file>] [--exe <path>] [--out <dir>]
"""
import argparse
import os
import subprocess
import sys

import numpy as np

# DebugView indices (src/renderer/render_settings.h).
PAIRS = [
    ("normal", 2, 30, 0.01),
    ("roughness", 4, 31, 0.01),
    ("base colour", 1, 32, 0.01),
    ("metallic", 5, 33, 0.01),
    ("occlusion", 8, 34, 0.01),
    ("depth vs Hi-Z level 0", 26, 35, 0.01),
]


def read_pfm(path):
    with open(path, "rb") as f:
        header = f.readline().strip()
        channels = 3 if header == b"PF" else 1
        width, height = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(), dtype="<f4" if scale < 0 else ">f4")
    return data.reshape(height, width, channels)[::-1]


def render(exe, workdir, view, out, scene, extra=()):
    extra = list(extra)
    args = [exe, "--no-settings", "--frames", "30", "--width", "1920", "--height", "1080", "--vsync", "0",
            "--weather", "off", "--debug-view", str(view), "--hdr-capture", out, "--no-validation"] + extra
    if scene:
        args += ["--scene", scene]
    result = subprocess.run(args, cwd=workdir, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(out):
        print(result.stdout[-3000:], result.stderr[-2000:])
        raise SystemExit(f"render of debug view {view} failed (exit {result.returncode})")


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default=os.path.join(root, "build", "release", "bin", "sponza_renderer.exe"))
    parser.add_argument("--scene", default="")
    parser.add_argument("--opaque-only", action="store_true",
                        help="skip alpha-blended draws in both renders (exact comparison of what the G-buffer holds)")
    parser.add_argument("--out", default=os.path.join(root, "build", "checks"))  # large PFM captures: kept out of git
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    workdir = os.path.dirname(a.exe)
    tag = (os.path.splitext(os.path.basename(a.scene))[0] if a.scene else "sponza") + ("_opaque" if a.opaque_only else "")
    failures = 0
    print(f"G-buffer check ({tag})")
    for name, forward, gbuffer, tolerance in PAIRS:
        paths = []
        for view in (forward, gbuffer):
            path = os.path.join(a.out, f"{tag}_view{view}.pfm")
            render(a.exe, workdir, view, path, a.scene, ["--transparent", "0"] if a.opaque_only else [])
            paths.append(path)
        f, g = read_pfm(paths[0]), read_pfm(paths[1])
        diff = np.abs(f - g).max(axis=2)
        within = float((diff <= tolerance).mean()) * 100.0
        print(f"  {name:24s} mean |diff| {diff.mean():.5f}  p99 {np.percentile(diff, 99):.4f}  "
              f"max {diff.max():.4f}  within {tolerance}: {within:.2f} % of pixels")
        if within < 97.0:
            failures += 1
    print("RESULT:", "PASS" if failures == 0 else f"{failures} comparison(s) below 97 % agreement")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
