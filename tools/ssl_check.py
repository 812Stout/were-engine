"""Hybrid stage 2 checks: parity, effect presence and screenshots of the screen-space lighting.

Usage: python -I tools/ssl_check.py [--exe <sponza_renderer.exe>] [--out <dir>] [--only parity|visual|all]

parity  - Hybrid with SSILVB and SSR off must reproduce the Raster image: the deferred ambient
          resolve recomputes the forward ambient term from the G-buffer. Differences come only
          from G-buffer quantisation (8-bit sRGB base colour, 16-bit octahedral normal) and, with
          weather, from the geometric normal reconstructed from depth for the hydrology sky test.
visual  - Raster / Hybrid / path-traced reference screenshots of the same views, plus the stage 2
          debug views, and simple numeric sanity checks (the effects change the image, nothing is
          NaN, SSILVB visibility is in [0, 1]).
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbuffer_check import read_pfm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPONZA = os.path.join(ROOT, "assets", "scenes", "main1_sponza", "NewSponza_Main_glTF_003.gltf")
BISTRO = os.path.join(ROOT, "assets", "scenes", "Bistro_v5_2", "BistroExterior.fbx")
SCENES = [
    ("sponza", ["--scene", SPONZA, "--weather", "off"]),
    ("sponza_wx", ["--scene", SPONZA, "--weather", "clear", "--sky-quality", "low", "--weather-freeze"]),
    ("bistro", ["--scene", BISTRO, "--weather", "off"]),
]
DEBUG_VIEWS = {"ssilvb_indirect": 38, "ssilvb_visibility": 39, "ssilvb_bent": 40, "ssr": 41, "ssr_confidence": 42,
               "indirect_diffuse": 43, "indirect_specular": 44}


WIDTH, HEIGHT = 1600, 900


def run(exe, args, frames=60, extra=()):
    """Runs the engine. Retries when the window did not get the requested size (a full-screen game
    changing the desktop resolution, window snapping), so all captures of a comparison match."""
    cmd = [exe, "--no-settings", "--frames", str(frames), "--width", str(WIDTH), "--height", str(HEIGHT), "--vsync", "0",
           "--no-validation"] + list(args) + list(extra)
    for _ in range(4):
        r = subprocess.run(cmd, cwd=os.path.dirname(exe), capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"failed (exit {r.returncode}): {' '.join(cmd)}\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
        log = r.stdout + r.stderr
        sizes = set(re.findall(r"Swapchain (\d+)x(\d+)", log))
        if sizes == {(str(WIDTH), str(HEIGHT))}:
            return log
        print(f"    (window got {sorted(sizes)} instead of {WIDTH}x{HEIGHT}; retrying)")
    raise SystemExit(f"the window never kept {WIDTH}x{HEIGHT}: {' '.join(cmd)}")


def capture(exe, args, out, frames=60, extra=()):
    run(exe, args, frames, ["--hdr-capture", out] + list(extra))
    return read_pfm(out)


def luminance(img):
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def parity(exe, out):
    worst = 0.0
    for name, args in SCENES:
        raster = capture(exe, args + ["--render-mode", "raster"], os.path.join(out, f"ssl_parity_{name}_raster.pfm"))
        hybrid = capture(exe, args + ["--render-mode", "hybrid", "--ssilvb", "0", "--ssr", "0"],
                         os.path.join(out, f"ssl_parity_{name}_hybrid.pfm"))
        rel = np.abs(raster - hybrid).max(axis=2) / np.maximum(np.abs(raster).max(axis=2), 1e-2)
        mean_ratio = float(luminance(hybrid).mean() / max(luminance(raster).mean(), 1e-9))
        p999 = float(np.quantile(rel, 0.999))
        p99 = float(np.quantile(rel, 0.99))
        # Pass: the mean matches to 0.2 % and 99 % of the pixels to 2.5 %. The rest: G-buffer
        # quantisation (16-bit octahedral normal; amplified on surfaces seen at grazing angles, where
        # N.V is tiny) and, with weather, the depth-reconstructed geometric normal of the sky test.
        worst = max(worst, abs(mean_ratio - 1.0) / 0.002, p99 / 0.025)
        print(f"  parity {name:10s} mean lum ratio {mean_ratio:.5f}  median rel {np.median(rel):.5f}  "
              f"99% {p99:.4f}  99.9% {p999:.4f}  pixels > 2 % off {float((rel > 0.02).mean()) * 100:.3f} %  finite {np.isfinite(hybrid).all()}")
    ok = worst < 1.0
    print("PARITY:", "PASS" if ok else "FAIL", "(limits: mean luminance within 0.2 %, 99th percentile relative difference < 2.5 %)")
    return ok


def visual(exe, out):
    ok = True
    for name, args in SCENES:
        for mode, extra in [("raster", ["--render-mode", "raster"]), ("hybrid", ["--render-mode", "hybrid"])]:
            run(exe, args + extra, 90, ["--screenshot", os.path.join(out, f"ssl_{name}_{mode}.png"),
                                        "--hdr-capture", os.path.join(out, f"ssl_{name}_{mode}.pfm")])
        raster = read_pfm(os.path.join(out, f"ssl_{name}_raster.pfm"))
        hybrid = read_pfm(os.path.join(out, f"ssl_{name}_hybrid.pfm"))
        finite = bool(np.isfinite(hybrid).all())
        change = float(np.abs(luminance(hybrid) - luminance(raster)).mean() / max(luminance(raster).mean(), 1e-9))
        print(f"  {name:10s} hybrid vs raster: mean lum ratio {luminance(hybrid).mean() / luminance(raster).mean():.4f}  "
              f"mean |change| {change * 100:.2f} %  finite {finite}")
        ok &= finite and change > 0.005
        for view, index in DEBUG_VIEWS.items():
            img = capture(exe, args + ["--render-mode", "hybrid", "--debug-view", str(index)],
                          os.path.join(out, f"ssl_{name}_{view}.pfm"), 90,
                          ["--screenshot", os.path.join(out, f"ssl_{name}_{view}.png")])
            finite = bool(np.isfinite(img).all())
            ok &= finite
            if view == "ssilvb_visibility":
                v = img[..., 0] ** (1 / 2.2)
                print(f"    visibility: mean {v.mean():.3f} min {v.min():.3f} max {v.max():.3f}")
                ok &= v.min() >= -1e-3 and v.max() <= 1.001
            elif view == "ssr_confidence":
                c = img[..., 0] ** (1 / 2.2)
                print(f"    SSR confidence: pixels with a hit {float((c > 0.05).mean()) * 100:.1f} %")
            elif view == "ssilvb_indirect":
                print(f"    near-field bounce: mean lum {luminance(img).mean():.4f} "
                      f"(lit image {luminance(hybrid).mean():.4f})  finite {finite}")
    print("VISUAL:", "PASS" if ok else "FAIL")
    return ok


def reference(exe, out):
    """Raster and Hybrid against a converged path-traced reference of the same view (no denoiser):
    luminance error relative to the reference mean, over the image and over its darkest third
    (where indirect light dominates)."""
    pt = ["--render-mode", "pt", "--pt-spp", "1", "--pt-bounces", "4", "--pt-max-samples", "256",
          "--denoiser", "custom", "--denoise", "0", "--fps-cap", "0"]
    better = True
    for name, args in SCENES:
        ref = capture(exe, args + pt, os.path.join(out, f"ssl_{name}_pt.pfm"), 300,
                      ["--screenshot", os.path.join(out, f"ssl_{name}_pt.png")])
        lref = luminance(ref)
        dark = lref <= np.quantile(lref, 1 / 3)
        scale = max(float(lref.mean()), 1e-9)
        row = []
        errs = {}
        for mode in ("raster", "hybrid"):
            img = read_pfm(os.path.join(out, f"ssl_{name}_{mode}.pfm"))
            l = luminance(img)
            errs[mode] = (float(np.abs(l - lref).mean() / scale), float(np.abs(l - lref)[dark].mean() / scale),
                          float(l.mean() / scale))
            row.append(f"{mode}: error {errs[mode][0] * 100:5.1f} %  dark-third error {errs[mode][1] * 100:5.1f} %  "
                       f"mean {errs[mode][2]:.2f}x PT")
        print(f"  {name:10s} " + "   ".join(row))
        better &= errs["hybrid"][0] <= errs["raster"][0] * 1.02
    print("REFERENCE:", "hybrid at least as close to PT as raster" if better else "hybrid further from PT than raster in a scene")
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exe", default=os.path.join(ROOT, "build", "release", "bin", "sponza_renderer.exe"))
    p.add_argument("--out", default=os.path.join(ROOT, "build", "checks"))
    p.add_argument("--only", default="all", choices=["parity", "visual", "reference", "all"])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ok = True
    if a.only in ("parity", "all"):
        ok &= parity(a.exe, a.out)
    if a.only in ("visual", "all"):
        ok &= visual(a.exe, a.out)
    if a.only in ("reference", "all"):
        ok &= reference(a.exe, a.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
