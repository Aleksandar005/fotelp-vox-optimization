"""
Computes the dose-distribution quality metric from a FOTELP-VOX output.

The metric is the mean squared error between the scaled dose and the
target dose (60 Gy) across all ROI voxels, averaged over all slices.
A lower value means the irradiation plan is closer to ideal.
"""

import os
import re
import numpy as np

from config import TARGET_DOSE, MASK_PATH


def compute_dose_mse(tumdoz_path):
    """
    Read tumdoz.dat (the 3-D dose distribution produced by FOTELP-VOX),
    scale so that mean(ROI) = TARGET_DOSE, and return the per-slice
    mean squared error in Gy^2.

    Raises FileNotFoundError / ValueError on bad input.
    """
    if not os.path.exists(tumdoz_path) or os.path.getsize(tumdoz_path) == 0:
        raise FileNotFoundError(f"tumdoz.dat missing or empty: {tumdoz_path}")

    # ── parse the dose grid ────────────────────────────────────────────
    with open(tumdoz_path, "r") as f:
        header = f.readline().strip()
        try:
            n_slices, width, height = map(int, header.split())
        except Exception:
            raise ValueError(f"Bad tumdoz.dat header: '{header}'")

        float_pattern = re.compile(r'[+\-]?\d+(?:\.\d+)?(?:[Ee][+\-]?\d+)?')
        values = []
        for line in f:
            values.extend(float(x) for x in float_pattern.findall(line))

    expected = n_slices * width * height
    if len(values) != expected:
        raise ValueError(
            f"tumdoz.dat element count mismatch: expected {expected}, got {len(values)}"
        )

    dose = (np.array(values, dtype=float)
              .reshape(n_slices, width, height)
              .transpose(0, 2, 1))          # -> (slices, H, W)

    # ── load the binary mask (tumor ROI) ───────────────────────────────
    with open(MASK_PATH, "r", encoding="utf-8", errors="ignore") as f:
        nums = [float(x) for x in
                re.findall(r'[+\-]?(?:\d+\.\d*|\.\d+|\d+)(?:[Ee][+\-]?\d+)?',
                           f.read())]
    mask = np.array(nums, dtype=float).reshape(n_slices, height, width)
    roi = (mask == 1)

    # ── scale so that mean dose in the ROI equals 60 Gy ───────────────
    roi_mean = float(np.mean(dose[roi]))
    if roi_mean == 0.0:
        raise ValueError("Mean dose in the ROI is zero — cannot scale.")

    dose_scaled = dose * (TARGET_DOSE / roi_mean)

    # ── compute MSE per slice, then average ────────────────────────────
    slice_mse = []
    for i in range(n_slices):
        d = dose_scaled[i][roi[i]]
        slice_mse.append(float(np.mean((d - TARGET_DOSE) ** 2)))

    metric = float(np.mean(slice_mse))
    return metric