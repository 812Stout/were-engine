"""Stage 1 Hi-Z check: every level of the min/max depth pyramid must bound the full-resolution
depth conservatively (min <= depth <= max for every pixel under a texel) and tightly (some pixel
under each texel reaches the texel's min and max).

The Hi-Z debug views show distanceColor(distance reconstructed at the pixel from the texel's
depth), a ramp that gets darker with distance; nearer depth = brighter. So per pixel:
  HiZMin(level L) >= HiZMin(level 0) >= HiZMax(level L)    (level 0 min = max = the depth buffer)
The green channel is used: the sky marker colour has green 0 (= farthest), the ramp is grey.

Usage: python -I tools/hiz_check.py [--scene <file>] [--levels 1,3,5,8]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbuffer_check import read_pfm, render  # noqa: E402

HIZ_MIN, HIZ_MAX = 35, 36


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", default=os.path.join(root, "build", "release", "bin", "sponza_renderer.exe"))
    parser.add_argument("--scene", default="")
    parser.add_argument("--levels", default="1,3,5,8")
    parser.add_argument("--out", default=os.path.join(root, "build", "checks"))  # large PFM captures: kept out of git
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    workdir = os.path.dirname(a.exe)
    tag = os.path.splitext(os.path.basename(a.scene))[0] if a.scene else "sponza"

    def capture(view, level):
        path = os.path.join(a.out, f"{tag}_hiz_v{view}_l{level}.pfm")
        render(a.exe, workdir, view, path, a.scene, ["--hiz-level", str(level), "--transparent", "0"])
        return read_pfm(path)[..., 1].astype(np.float64)

    base = capture(HIZ_MIN, 0)
    h, w = base.shape
    # The captures are RGBA16F: two nearly equal depths can land one half-float step apart in the
    # wrong order (fp32 rounding in the distance reconstruction). Allow two steps.
    eps = 1e-3
    failures = 0
    print(f"Hi-Z check ({tag}, {w}x{h})")
    for level in [int(x) for x in a.levels.split(",")]:
        lo, hi = capture(HIZ_MIN, level), capture(HIZ_MAX, level)
        bad_min = float((lo < base - eps).mean()) * 100.0
        bad_max = float((hi > base + eps).mean()) * 100.0
        # Tightness: under every texel some pixel reaches its min and its max (gap ~0). The texel's
        # footprint is hizTexel()'s (gbuffer_common.glsl): pixel >> L, the last texel also takes
        # the odd leftovers. Level sizes halve with floor, as the pyramid's.
        lw, lh = w, h
        for _ in range(level):
            lw, lh = max(1, lw // 2), max(1, lh // 2)
        tx = np.minimum(np.arange(w) >> level, lw - 1)
        ty = np.minimum(np.arange(h) >> level, lh - 1)
        texel = (ty[:, None] * lw + tx[None, :]).ravel()
        gap_min = np.full(lw * lh, np.inf)
        gap_max = np.full(lw * lh, np.inf)
        np.minimum.at(gap_min, texel, (lo - base).ravel())
        np.minimum.at(gap_max, texel, (base - hi).ravel())
        loose = float(((gap_min > eps) | (gap_max > eps)).mean()) * 100.0
        ok = bad_min == 0.0 and bad_max == 0.0 and loose == 0.0
        failures += 0 if ok else 1
        print(f"  level {level}: pixels below min {bad_min:.4f} %, above max {bad_max:.4f} %, "
              f"loose blocks {loose:.4f} %  {'OK' if ok else 'FAIL'}")
    print("RESULT:", "PASS" if failures == 0 else f"{failures} level(s) failed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
