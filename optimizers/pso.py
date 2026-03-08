"""
Particle Swarm Optimization for FOTELP-VOX parameter tuning.

Uses the PySwarms library (GlobalBestPSO topology).  Supports
checkpointing so a long run can be picked up after a crash.
"""

import os
import random
import time
import pickle
import numpy as np
import pyswarms as ps
from datetime import datetime

from config import (
    PSO_OUTPUT_DIR, NUM_DIMS, SEED_ANGLES
)
from utils.parallel import evaluate_batch
from utils.tracking import (
    iter_stats, append_csv_row, load_json_records, save_json_records
)

# ── paths ──────────────────────────────────────────────────────────────
LOG_FILE = os.path.join(PSO_OUTPUT_DIR, "results_log.txt")
JSONL_FILE = os.path.join(PSO_OUTPUT_DIR, "metrics_all_pso.jsonl")
CSV_FILE = os.path.join(PSO_OUTPUT_DIR, "gen_minima_pso.csv")
JSON_FILE = os.path.join(PSO_OUTPUT_DIR, "gen_minima_pso.json")
CHECKPOINT = os.path.join(PSO_OUTPUT_DIR, "checkpoint_pso.pkl")

# global counter so the objective function can figure out which
# batch (=iteration) it's evaluating
_batch = 0


# ── checkpoint helpers ────────────────────────────────────────────────

def _save_checkpoint(optimizer, batch_num):
    data = {
        "batch": batch_num,
        "pos": optimizer.swarm.position,
        "vel": optimizer.swarm.velocity,
        "pbest_pos": optimizer.swarm.pbest_pos,
        "pbest_cost": optimizer.swarm.pbest_cost,
        "gbest_pos": optimizer.swarm.best_pos,
        "gbest_cost": optimizer.swarm.best_cost,
        "rng_np": np.random.get_state(),
        "rng_py": random.getstate(),
    }
    with open(CHECKPOINT, "wb") as f:
        pickle.dump(data, f)


def _load_checkpoint():
    if not os.path.exists(CHECKPOINT):
        return None
    with open(CHECKPOINT, "rb") as f:
        return pickle.load(f)


def _restore_swarm(optimizer, ckpt):
    optimizer.swarm.position = ckpt["pos"]
    optimizer.swarm.velocity = ckpt["vel"]
    optimizer.swarm.pbest_pos = ckpt["pbest_pos"]
    optimizer.swarm.pbest_cost = ckpt["pbest_cost"]
    optimizer.swarm.best_pos = ckpt["gbest_pos"]
    optimizer.swarm.best_cost = ckpt["gbest_cost"]
    np.random.set_state(ckpt["rng_np"])
    random.setstate(ckpt["rng_py"])


# ── main ──────────────────────────────────────────────────────────────

def run_pso(n_particles=24, iters=35, n_jobs=6, time_limit_min=None):
    global _batch
    random.seed(42)
    np.random.seed(42)

    os.makedirs(PSO_OUTPUT_DIR, exist_ok=True)
    gen_records = load_json_records(JSON_FILE)
    _batch = 1

    # PSO hyperparameters
    options = {"c1": 1.6, "c2": 1.9, "w": 0.6}
    bounds = (np.zeros(NUM_DIMS), np.full(NUM_DIMS, 360.0))
    vel_clamp = (-20, 20)

    _write_header(n_particles, iters, options, vel_clamp, time_limit_min, n_jobs)

    # ── build the swarm ────────────────────────────────────────────
    optimizer = ps.single.GlobalBestPSO(
        n_particles=n_particles,
        dimensions=NUM_DIMS,
        options=options,
        bounds=bounds,
        velocity_clamp=vel_clamp,
    )

    # seed positions (same angles as GA for fair comparison)
    init_pos = np.zeros((n_particles, NUM_DIMS))
    k = min(n_particles, len(SEED_ANGLES))
    init_pos[:k] = np.array(SEED_ANGLES[:k], dtype=float)
    if n_particles > k:
        init_pos[k:] = np.random.randint(0, 360, size=(n_particles - k, NUM_DIMS))
    optimizer.swarm.position = np.mod(init_pos, 360.0)
    optimizer.swarm.velocity = np.zeros_like(optimizer.swarm.position)

    # try to resume
    ckpt = _load_checkpoint()
    if ckpt is not None:
        _restore_swarm(optimizer, ckpt)
        _batch = ckpt["batch"] + 1
        print(f"[PSO] Resumed from batch {_batch - 1}")
    else:
        print("[PSO] Starting fresh.")

    # book-keeping for the last objective call
    last_vals = None
    last_positions = None

    def objective(X):
        """Called by PySwarms once per iteration."""
        nonlocal last_vals, last_positions, _batch
        X_rounded = np.rint(X)

        candidates = [list(np.mod(row, 360)) for row in X_rounded]
        vals = evaluate_batch(
            candidates, PSO_OUTPUT_DIR, "batch", _batch,
            LOG_FILE, JSONL_FILE, n_jobs=min(n_jobs, len(candidates)),
        )

        arr = np.array(vals, dtype=float)
        mn, avg, mx = iter_stats(arr)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"-- BATCH {_batch:02d} | min={mn:.6g}  avg={avg:.6g}  max={mx:.6g}\n")

        last_vals = arr
        last_positions = np.mod(X_rounded, 360)
        return vals

    # ── iteration loop ─────────────────────────────────────────────
    t0 = time.time()
    for it in range(1, iters + 1):
        if time_limit_min and (time.time() - t0) / 60 >= time_limit_min:
            print(f"[PSO] Time limit ({time_limit_min} min) reached.")
            break

        optimizer.optimize(objective, iters=1, verbose=True)
        _batch += 1

        # record per-iteration statistics
        if last_vals is not None:
            fin = np.isfinite(last_vals)
            if np.any(fin):
                mn = float(np.min(last_vals[fin]))
                avg = float(np.mean(last_vals[fin]))
                mx = float(np.max(last_vals[fin]))
                append_csv_row(CSV_FILE, "iteration,min,avg,max",
                               [it, f"{mn:.6g}", f"{avg:.6g}", f"{mx:.6g}"])
                best_idx = int(np.where(fin)[0][np.argmin(last_vals[fin])])
                best_angles = [int(x) for x in np.rint(last_positions[best_idx])]
                gen_records.append({"iter": it, "metric": mn, "angles": best_angles})
            else:
                append_csv_row(CSV_FILE, "iteration,min,avg,max", [it, "", "", ""])
                gen_records.append({"iter": it, "metric": None, "angles": None})

            save_json_records(JSON_FILE, gen_records)

        # small perturbation to help escape local minima
        optimizer.swarm.position += np.random.uniform(-0.5, 0.5,
                                                      optimizer.swarm.position.shape)
        optimizer.swarm.position = np.clip(optimizer.swarm.position, 0, 360)
        _save_checkpoint(optimizer, _batch - 1)

    best_cost = optimizer.swarm.best_cost
    best_pos = np.mod(optimizer.swarm.best_pos, 360.0)
    elapsed_min = (time.time() - t0) / 60

    print(f"[PSO] Done in {elapsed_min:.1f} min.  "
          f"Best cost = {best_cost:.6g}  pos = {best_pos}")
    return best_cost, best_pos


def _write_header(npart, iters, opts, vclamp, tlimit, njobs):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 72 + "\n")
        f.write(f"PSO RUN  {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"particles={npart}  iters={iters}  c1={opts['c1']}  "
                f"c2={opts['c2']}  w={opts['w']}  vel_clamp={vclamp}  "
                f"time_limit={tlimit}  n_jobs={njobs}\n")
        f.write("=" * 72 + "\n")


if __name__ == "__main__":
    cost, pos = run_pso(n_particles=24, iters=35, n_jobs=6)
    print(f"Best: {cost}  at {pos}")