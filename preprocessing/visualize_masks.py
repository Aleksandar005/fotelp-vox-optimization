"""
Quick visualization: render binary .txt masks as color PNGs.

Tumor pixels (1) are drawn in green on a white background.
Useful for visually checking that masks and cropping look correct.

Usage:
    python -m preprocessing.visualize_masks
"""

from pathlib import Path
import numpy as np
from PIL import Image

INPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\iseceno_interpolirano"
OUTPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\png_iseceno_output"

TUMOR_COLOR = (0, 255, 0)   # green


def mask_to_png(txt_path, out_dir):
    mask = np.loadtxt(txt_path, dtype=np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"{txt_path}: expected a 2-D array")

    # make sure it's strictly 0/1
    if not np.all(np.isin(np.unique(mask), [0, 1])):
        mask = (mask > 0).astype(np.uint8)

    h, w = mask.shape
    rgb = np.ones((h, w, 3), dtype=np.uint8) * 255
    rgb[mask == 1] = TUMOR_COLOR

    out_path = out_dir / f"{txt_path.stem}.png"
    Image.fromarray(rgb).save(out_path)
    print(f"  {txt_path.name} -> {out_path.name}  (tumor px: {mask.sum()})")


def main():
    in_dir = Path(INPUT_DIR).resolve()
    out_dir = Path(OUTPUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    txts = sorted(in_dir.glob("*.txt"))
    if not txts:
        raise FileNotFoundError(f"No .txt files in {in_dir}")

    for p in txts:
        mask_to_png(p, out_dir)


if __name__ == "__main__":
    main()