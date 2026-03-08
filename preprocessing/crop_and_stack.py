"""
Crop all interpolated mask slices to a common bounding box and stack
them into a single file that FOTELP-VOX uses as the tumor ROI.

Steps:
  1. Scan all slices to find one global bounding box that covers every
     non-zero pixel across all 27 masks.
  2. Crop each slice to that box.
  3. Vertically stack the cropped matrices into spojeno.txt.

Usage:
    python -m preprocessing.crop_and_stack
"""

import json
from pathlib import Path
import numpy as np

# ── settings ───────────────────────────────────────────────────────────
JSON_PATH = r"/user.json"
RECT_KEY = "bodyRect"          # key inside FOTELP_SETTINGS.settings

INPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\txt_interpolirano"
CROP_DIR = r"D:\Karcinom oka\Karcinom oka - program\iseceno_interpolirano"
STACKED_PATH = r"D:\Karcinom oka\Karcinom oka - program\spojeno.txt"

FIRST_SLICE = 1
LAST_SLICE = 27
IMG_SIZE = 512            # both height and width


# ── helpers ────────────────────────────────────────────────────────────

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def read_body_rect(json_path, key):
    """Read the crop rectangle from the FOTELP user.json config."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rect = data["FOTELP_SETTINGS"]["settings"][key]
    left = _clamp(int(rect["left"]), 0, IMG_SIZE - 1)
    right = _clamp(int(rect["right"]), 0, IMG_SIZE - 1)
    top = _clamp(int(rect["top"]), 0, IMG_SIZE - 1)
    bottom = _clamp(int(rect["bottom"]), 0, IMG_SIZE - 1)
    # return as numpy-friendly row/col slices (inclusive end → +1)
    return top, bottom + 1, left, right + 1


def find_global_bbox(directory, first, last, padding=0):
    """
    Scan slices first..last and return a tight (top, bottom, left, right)
    bounding box that covers every non-zero pixel in all of them.
    """
    g_top, g_left = IMG_SIZE, IMG_SIZE
    g_bottom, g_right = 0, 0
    found_any = False

    for z in range(first, last + 1):
        p = Path(directory) / f"{z}.txt"
        if not p.exists():
            continue
        m = np.loadtxt(p, dtype=np.int32)
        ys, xs = np.where(m > 0)
        if ys.size == 0:
            continue
        found_any = True
        g_top = min(g_top, int(ys.min()))
        g_left = min(g_left, int(xs.min()))
        g_bottom = max(g_bottom, int(ys.max()))
        g_right = max(g_right, int(xs.max()))

    if not found_any:
        return None

    g_top = max(0, g_top - padding)
    g_left = max(0, g_left - padding)
    g_bottom = min(IMG_SIZE - 1, g_bottom + padding)
    g_right = min(IMG_SIZE - 1, g_right + padding)
    return g_top, g_bottom, g_left, g_right


# ── crop ───────────────────────────────────────────────────────────────

def crop_slices(input_dir, output_dir, y0, y1, x0, x1, first, last):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for z in range(first, last + 1):
        src = Path(input_dir) / f"{z}.txt"
        if not src.exists():
            print(f"  [{z:02d}] skipping (not found)")
            continue
        mask = np.loadtxt(src, dtype=np.uint8)
        crop = mask[y0:y1, x0:x1]
        dst = out / f"{z}.txt"
        np.savetxt(dst, crop, fmt="%d")
        print(f"  [{z:02d}] {src.name} -> {dst.name}  "
              f"shape={crop.shape}  ones={int(crop.sum())}")


# ── stack ──────────────────────────────────────────────────────────────

def stack_slices(input_dir, output_path, first, last):
    mats = []
    for z in range(first, last + 1):
        p = Path(input_dir) / f"{z}.txt"
        if not p.exists():
            continue
        mats.append(np.loadtxt(p, dtype=np.int32))

    if not mats:
        print("  Nothing to stack.")
        return

    stacked = np.vstack(mats)
    np.savetxt(output_path, stacked, fmt="%d")
    print(f"  Stacked {len(mats)} slices -> {output_path}  shape={stacked.shape}")


# ── main ───────────────────────────────────────────────────────────────

def main():
    y0, y1, x0, x1 = read_body_rect(JSON_PATH, RECT_KEY)
    print(f"Body rect: rows [{y0}:{y1}], cols [{x0}:{x1}]  "
          f"-> {y1 - y0} x {x1 - x0}")

    print("\nCropping slices...")
    crop_slices(INPUT_DIR, CROP_DIR, y0, y1, x0, x1, FIRST_SLICE, LAST_SLICE)

    print("\nStacking into single file...")
    stack_slices(CROP_DIR, STACKED_PATH, FIRST_SLICE, LAST_SLICE)

    print("\nDone.")


if __name__ == "__main__":
    main()