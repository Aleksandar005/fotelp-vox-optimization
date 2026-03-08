"""
Interpolate missing tumor mask slices from a sparse set of known ones.

We only have masks for 7 out of 27 physical slices (the ones captured
by the CT scan).  This script fills in the gaps using Gaussian-weighted
signed-distance-field interpolation with optional centroid alignment
and area matching.

Usage:
    python -m preprocessing.interpolate_slices
"""

from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, shift as ndshift

# ── settings ───────────────────────────────────────────────────────────
INPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\Matrice slika"
OUTPUT_DIR = r"D:\Karcinom oka\Karcinom oka - program\txt_interpolirano"

TOTAL_SLICES = 27
EXPECTED_SHAPE = (512, 512)

SIGMA = 1.5           # Gaussian kernel width (in slice units)
ALIGN_CENTROIDS = True
MATCH_AREA = True


# ── geometry helpers ───────────────────────────────────────────────────

def signed_distance_field(mask):
    """Positive inside the mask, negative outside."""
    m = mask.astype(bool)
    return distance_transform_edt(m) - distance_transform_edt(~m)


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        h, w = mask.shape
        return h / 2.0, w / 2.0
    return float(ys.mean()), float(xs.mean())


def shift_field(field, dy, dx):
    return ndshift(field, shift=(dy, dx), order=1, mode="nearest")


def threshold_to_area(dist, target_area):
    """
    Binary-search for a threshold on *dist* that gives approximately
    *target_area* positive pixels.
    """
    target_area = max(0, min(target_area, dist.size))
    if target_area == 0:
        return np.zeros(dist.shape, np.uint8)
    if target_area >= dist.size:
        return np.ones(dist.shape, np.uint8)

    lo, hi = float(dist.min()), float(dist.max())
    for _ in range(40):
        mid = (lo + hi) / 2
        if int((dist > mid).sum()) > target_area:
            lo = mid
        else:
            hi = mid
    return (dist > hi).astype(np.uint8)


# ── main ───────────────────────────────────────────────────────────────

def load_known_masks(directory):
    """Load all numbered .txt masks from *directory* into a dict {z: mask}."""
    masks = {}
    for p in Path(directory).glob("*.txt"):
        try:
            z = int(p.stem)
        except ValueError:
            continue
        m = np.loadtxt(p, dtype=np.uint8)
        if EXPECTED_SHAPE and tuple(m.shape) != EXPECTED_SHAPE:
            raise ValueError(f"{p.name}: expected {EXPECTED_SHAPE}, got {m.shape}")
        masks[z] = (m > 0).astype(np.uint8)
    return masks


def main():
    in_dir = Path(INPUT_DIR).resolve()
    out_dir = Path(OUTPUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    known = load_known_masks(in_dir)
    if not known:
        raise FileNotFoundError(f"No .txt masks found in {in_dir}")

    z_known = np.array(sorted(known))
    print(f"Known slices: {list(z_known)}")

    # precompute per-slice data
    sdf = {z: signed_distance_field(known[z]) for z in z_known}
    cen = {z: mask_centroid(known[z]) for z in z_known}
    area = {z: int(known[z].sum()) for z in z_known}

    var = SIGMA ** 2 if SIGMA > 0 else 1e-6

    for z in range(1, TOTAL_SLICES + 1):
        out_path = out_dir / f"{z}.txt"

        # known slices are just copied as-is
        if z in known:
            np.savetxt(out_path, known[z], fmt="%d")
            print(f"  slice {z:2d}: copied (known)")
            continue

        # Gaussian weights based on distance to known slices
        dz = z - z_known
        w = np.exp(-(dz ** 2) / (2.0 * var))
        if w.sum() == 0:
            w[np.argmin(np.abs(dz))] = 1.0
        w /= w.sum()

        # weighted centroid for alignment
        if ALIGN_CENTROIDS:
            cy = float(np.dot(w, [cen[k][0] for k in z_known]))
            cx = float(np.dot(w, [cen[k][1] for k in z_known]))
        else:
            cy, cx = EXPECTED_SHAPE[0] / 2.0, EXPECTED_SHAPE[1] / 2.0

        # blend signed distance fields
        blended = np.zeros(EXPECTED_SHAPE, np.float64)
        for k, wk in zip(z_known, w):
            d = sdf[k]
            if ALIGN_CENTROIDS:
                d = shift_field(d, cy - cen[k][0], cx - cen[k][1])
            blended += wk * d

        # recover a binary mask
        if MATCH_AREA:
            target = int(round(np.dot(w, [area[k] for k in z_known])))
            mask = threshold_to_area(blended, target)
        else:
            mask = (blended > 0).astype(np.uint8)

        np.savetxt(out_path, mask, fmt="%d")
        print(f"  slice {z:2d}: interpolated  (area={int(mask.sum())})")

    print(f"\nDone. Output in {out_dir}")


if __name__ == "__main__":
    main()