"""
Convert tumor mask PNG images to binary text matrices.

Each PNG is thresholded so that non-white pixels become 1 (tumor)
and white pixels become 0 (background).  Small noise islands are
removed with morphological opening and connected-component filtering.

Usage:
    python -m preprocessing.img_to_mask
"""

from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_opening, label

# ── settings ───────────────────────────────────────────────────────────
INPUT_DIR = r"D:\Karcinom oka\slike"
OUTPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\Matrice slika"

# output filenames correspond to the physical slice indices
SLICE_INDICES = [1, 3, 8, 12, 17, 22, 27]

WHITE_TOLERANCE = 12      # pixels with all channels >= 255-tol are "white"
DO_OPENING = True         # apply 3x3 morphological opening
MIN_ISLAND_PX = 50        # drop connected components smaller than this


def png_to_binary_mask(path):
    """Load a PNG and return a 2-D uint8 array of 0s and 1s."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)

    is_white = np.all(rgb >= (255 - WHITE_TOLERANCE), axis=2)
    mask = (~is_white).astype(np.uint8)

    if DO_OPENING:
        struct = np.ones((3, 3), dtype=bool)
        mask = binary_opening(mask.astype(bool), structure=struct).astype(np.uint8)

    if MIN_ISLAND_PX > 0:
        labelled, n_components = label(mask)
        if n_components > 0:
            sizes = np.bincount(labelled.ravel())
            # label 0 is the background — skip it
            small = np.where((sizes < MIN_ISLAND_PX)
                             & (np.arange(len(sizes)) != 0))[0]
            if len(small):
                mask[np.isin(labelled, small)] = 0

    return mask


def main():
    in_dir = Path(INPUT_DIR).resolve()
    out_dir = Path(OUTPUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pngs = sorted(in_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No .png files in {in_dir}")
    if len(pngs) != len(SLICE_INDICES):
        raise ValueError(
            f"Found {len(pngs)} PNGs but SLICE_INDICES has {len(SLICE_INDICES)} entries"
        )

    for png_path, idx in zip(pngs, SLICE_INDICES):
        mask = png_to_binary_mask(png_path)
        out_path = out_dir / f"{idx}.txt"
        np.savetxt(out_path, mask, fmt="%d")
        print(f"  {png_path.name} -> {out_path.name}  (tumor pixels: {mask.sum()})")


if __name__ == "__main__":
    main()