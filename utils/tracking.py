"""
Small helpers shared across optimizers:
  - per-iteration statistics (min / avg / max)
  - CSV and JSON persistence for convergence tracking
"""

import os
import json
import math
import numpy as np


def iter_stats(metrics):
    """
    Given a list of metric values (some may be inf), return
    (min, avg, max) over the finite ones, or (nan, nan, nan)
    if there are none.
    """
    finite = [m for m in metrics if np.isfinite(m)]
    if not finite:
        return float("nan"), float("nan"), float("nan")
    return float(np.min(finite)), float(np.mean(finite)), float(np.max(finite))


def append_csv_row(path, header, row_values):
    """Append a CSV row; write header first if the file doesn't exist yet."""
    first_write = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if first_write:
            f.write(header + "\n")
        f.write(",".join(str(v) for v in row_values) + "\n")


def load_json_records(path):
    """Load a JSON list from disk, returning [] on any error."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            # replace any stale inf values with None
            for rec in data:
                if isinstance(rec, dict):
                    m = rec.get("metric")
                    if isinstance(m, float) and math.isinf(m):
                        rec["metric"] = None
            return data
    except Exception:
        pass
    return []


def save_json_records(path, records):
    """Overwrite a JSON list to disk."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)