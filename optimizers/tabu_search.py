"""
Tabu Search optimizer for FOTELP-VOX parameter tuning.

A simple neighbourhood-based search: at each iteration a set of
random perturbations is generated around the current solution,
evaluated in parallel, and the best non-tabu neighbour is selected.
An aspiration criterion overrides the tabu status when a neighbour
beats the global best.
"""

import os
import random
import time
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import (
    TS_OUTPUT_DIR, NUM_DIMS, LOWER_BOUNDS, UPPER_BOUNDS, SEED_ANGLES
)
from simulation.pipeline import evaluate_candidate
from utils.tracking import (
    iter_stats, append_csv_row, load_json_records, save_json_records
)

# ── paths ──────────────────────────────────────────────────────────────
LOG_FILE = os.path.join(TS_OUTPUT_DIR, "results_log_ts.txt")
JSONL_FILE = os.path.join(TS_OUTPUT_DIR, "metrics_all_ts.jsonl")
CSV_FILE = os.path.join(TS_OUTPUT_DIR, "ts_minima.csv")
JSON_FILE = os.path.join(TS_OUTPUT_DIR, "ts_minima.json")


# ── neighbourhood generation ─────────────────────────────────────────

def _random_solution():
    return [random.randint(lo, hi) for lo, hi in zip(LOWER_BOUNDS, UPPER_BOUNDS)]


def _perturb(base, scale):
    """
    Create a neighbour by adding a uniform random step to each
    component.  *scale* is in [0, 1]; the actual step range is
    ±(scale * 360) degrees, wrapped mod 360.
    """
    max_step = scale * 360.0
    return [int(round(v + random.uniform(-max_step, max_step))) % 360
            for v in base]


# ── parallel evaluation of a batch of candidates ─────────────────────

def _evaluate_batch(angles_list, iter_idx, n_jobs, retries=3):
    """Return a list of (angles, metric) tuples."""
    results = []

    def _one(sim_idx, angles):
        m = evaluate_candidate(
            TS_OUTPUT_DIR, "ts", iter_idx, sim_idx,
            angles, LOG_FILE, JSONL_FILE, retries=retries,
        )
        return angles, m

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        futs = {pool.submit(_one, i + 1, ang): i
                for i, ang in enumerate(angles_list)}
        tmp = [None] * len(angles_list)
        for fut in as_completed(futs):
            idx = futs[fut]
            tmp[idx] = fut.result()
        results = tmp

    return results


# ── main loop ─────────────────────────────────────────────────────────

def run_ts(max_iter=35, neighbour_size=24, tabu_size=5,
           perturbation_scale=0.05, n_jobs=6,
           seed_angles=None, metric_target=None, time_limit_min=None):
    """
    Run the Tabu Search and return
    (best_metric, best_angles, per_iter_records).
    """
    random.seed(42)
    np.random.seed(42)

    os.makedirs(TS_OUTPUT_DIR, exist_ok=True)
    gen_records = load_json_records(JSON_FILE)

    _write_header(max_iter, neighbour_size, tabu_size, perturbation_scale,
                  metric_target, time_limit_min)

    best_metric = float("inf")
    best_angles = None
    t0 = time.time()

    # ── iteration 1: evaluate all seeds ────────────────────────────
    if seed_angles:
        init_list = [list(map(int, a)) for a in seed_angles]
    else:
        init_list = [_random_solution()]

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n-- TS INIT (iter 1) | {len(init_list)} seeds --\n")

    candidates = _evaluate_batch(init_list, iter_idx=1, n_jobs=n_jobs)
    _record_stats(1, candidates, gen_records)

    # pick the best seed as starting point
    valid = [(a, m) for a, m in candidates if np.isfinite(m)]
    if valid:
        current_angles, current_metric = min(valid, key=lambda t: t[1])
        current_angles = list(current_angles)
        best_metric = current_metric
        best_angles = list(current_angles)
    else:
        current_angles = list(init_list[0])
        current_metric = float("inf")

    tabu_list = [tuple(current_angles)]

    # ── iterations 2 .. max_iter ──────────────────────────────────
    for it in range(2, max_iter + 1):
        if time_limit_min and (time.time() - t0) >= time_limit_min * 60:
            print(f"[TS] Time limit ({time_limit_min} min) reached.")
            break
        if metric_target is not None and best_metric <= metric_target:
            print(f"[TS] Target reached: {best_metric:.6g}")
            break

        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n-- ITER {it:02d} | current={current_metric:.6g} "
                    f"angles={current_angles} --\n")

        # generate and evaluate neighbours
        neighbours_angles = [_perturb(current_angles, perturbation_scale)
                             for _ in range(neighbour_size)]
        neighbours = _evaluate_batch(neighbours_angles, iter_idx=it,
                                     n_jobs=n_jobs)
        _record_stats(it, neighbours, gen_records)

        # find best non-tabu neighbour (with aspiration override)
        valid_neighbours = [(a, m) for a, m in neighbours if np.isfinite(m)]
        if not valid_neighbours:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"-- ITER {it:02d} | all neighbours failed, staying put\n")
            continue

        best_cand_ang, best_cand_m = min(valid_neighbours, key=lambda t: t[1])

        best_non_tabu = None
        for ang, m in sorted(valid_neighbours, key=lambda t: t[1]):
            if tuple(ang) not in tabu_list:
                best_non_tabu = (ang, m)
                break

        # decide the move
        if best_non_tabu is None:
            # everything is tabu — use aspiration if it beats global best
            if best_cand_m < best_metric:
                chosen_ang, chosen_m = best_cand_ang, best_cand_m
                note = "aspiration"
            else:
                chosen_ang, chosen_m = current_angles, current_metric
                note = "all_tabu_no_aspiration"
        else:
            chosen_ang, chosen_m = best_non_tabu
            note = "normal"

        current_angles = list(chosen_ang)
        current_metric = float(chosen_m)

        if np.isfinite(current_metric) and current_metric < best_metric:
            best_metric = current_metric
            best_angles = list(current_angles)

        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"-- ITER {it:02d} | chosen={current_metric:.6g} "
                    f"angles={current_angles} ({note})\n")

        tabu_list.append(tuple(current_angles))
        if len(tabu_list) > tabu_size:
            tabu_list.pop(0)

    elapsed = timedelta(seconds=int(time.time() - t0))
    print(f"[TS] Done in {elapsed}.  Best = {best_metric:.6g}  angles = {best_angles}")
    return best_metric, best_angles, gen_records


# ── helpers ───────────────────────────────────────────────────────────

def _record_stats(it, candidates, gen_records):
    """Write per-iteration min/avg/max to CSV and JSON."""
    metrics = [m for _, m in candidates]
    mn, avg, mx = iter_stats(metrics)

    append_csv_row(CSV_FILE, "iteration,min,avg,max",
                   [it, f"{mn:.6g}", f"{avg:.6g}", f"{mx:.6g}"])

    valid = [(a, m) for a, m in candidates if np.isfinite(m)]
    if valid:
        ba, bm = min(valid, key=lambda t: t[1])
        gen_records.append({"iter": it, "metric": bm, "angles": [int(x) for x in ba]})
    else:
        gen_records.append({"iter": it, "metric": None, "angles": None})
    save_json_records(JSON_FILE, gen_records)


def _write_header(max_iter, nsize, tsize, pscale, target, tlimit):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 72 + "\n")
        f.write(f"TS RUN  {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"max_iter={max_iter}  neighbours={nsize}  tabu_size={tsize}  "
                f"perturb={pscale}  target={target}  time_limit={tlimit}\n")
        f.write("=" * 72 + "\n")


if __name__ == "__main__":
    best, angles, records = run_ts(
        max_iter=35, neighbour_size=24, tabu_size=5,
        perturbation_scale=0.05, n_jobs=6, seed_angles=SEED_ANGLES,
    )
    print(f"Best: {best}  Angles: {angles}")