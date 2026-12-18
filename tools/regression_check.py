"""Compare lit HDR frames of two builds (e.g. before / after a stage that must not change the image).

Usage: python -I tools/regression_check.py --old <exe> [--new <exe>]
Each case renders the same frame with both executables (--no-settings, fixed camera, frozen
weather) and reports the per-pixel difference of the HDR image before tone mapping.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbuffer_check import read_pfm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPONZA = os.path.join(ROOT, "assets", "scenes", "main1_sponza", "NewSponza_Main_glTF_003.gltf")
BISTRO = os.path.join(ROOT, "assets", "scenes", "Bistro_v5_2", "BistroExterior.fbx")
CASES = [
    ("sponza lit, no weather", ["--scene", SPONZA, "--weather", "off"]),
    ("sponza lit, clear weather", ["--scene", SPONZA, "--weather", "clear", "--sky-quality", "low", "--weather-freeze"]),
    ("sponza lit, camera pan", ["--scene", SPONZA, "--weather", "off", "--camera-pan", "0.004"]),
    ("bistro lit, no weather", ["--scene", BISTRO, "--weather", "off"]),
]


def capture(exe, args, out):
    cmd = [exe, "--no-settings", "--frames", "30", "--width", "1920", "--height", "1080", "--vsync", "0",
           "--no-validation", "--hdr-capture", out] + args
    r = subprocess.run(cmd, cwd=os.path.dirname(exe), capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise SystemExit(f"{exe} failed (exit {r.returncode}): {r.stderr[-1500:]}")
    return read_pfm(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--old", required=True)
    p.add_argument("--new", default=os.path.join(ROOT, "build", "release", "bin", "sponza_renderer.exe"))
    p.add_argument("--out", default=os.path.join(ROOT, "build", "checks"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    worst = 0.0
    for i, (name, args) in enumerate(CASES):
        old = capture(a.old, args, os.path.join(a.out, f"regress_{i}_old.pfm"))
        new = capture(a.new, args, os.path.join(a.out, f"regress_{i}_new.pfm"))
        rel = np.abs(old - new).max(axis=2) / np.maximum(np.abs(old).max(axis=2), 1e-3)
        identical = float((old == new).all(axis=2).mean()) * 100.0
        worst = max(worst, float(rel.max()))
        print(f"  {name:28s} identical pixels {identical:7.3f} %  max rel diff {rel.max():.5f}  "
              f"pixels > 1 % off: {float((rel > 0.01).mean()) * 100:.4f} %")
    print("RESULT:", "IDENTICAL" if worst == 0.0 else f"max relative difference {worst:.5f}")


if __name__ == "__main__":
    main()
