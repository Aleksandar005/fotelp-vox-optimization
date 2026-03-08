"""
High-level "evaluate one candidate" pipeline used by every optimizer:
  1. write the env JSON
  2. launch the Docker simulation
  3. compute the dose metric
  4. log everything (text log + JSONL)

If any step fails the candidate gets metric = inf (the optimizer
treats it as the worst possible solution) and the JSONL gets
metric = null so we can inspect failures later.
"""

import os
import json
import math
import numpy as np
from datetime import datetime
from threading import Lock

from simulation.runner import write_env_json, run_docker, sim_path, wait_for_file
from simulation.metric import compute_dose_mse

_log_lock = Lock()


def evaluate_candidate(output_dir, group_prefix, group_idx, sim_idx,
                       angles, log_file, jsonl_file, retries=1):
    """
    Run one full simulation for the given angles and return the metric.
    On any failure returns float('inf').

    Parameters
    ----------
    output_dir   : root dir for this optimizer's artefacts
    group_prefix : folder prefix ('gen', 'batch', 'ts')
    group_idx    : generation / batch / iteration number
    sim_idx      : candidate index within the group
    angles       : list of 5 ints (Euler + beam)
    log_file     : path to the human-readable log
    jsonl_file   : path to the machine-readable metrics log
    retries      : how many times to retry the docker step (default 1)
    """
    os.makedirs(output_dir, exist_ok=True)
    angles_clean = [int(round(a)) % 360 for a in angles]

    try:
        env_path = write_env_json(output_dir, group_idx, sim_idx, angles_clean,
                                  prefix=group_prefix)

        # ── step 1: run docker (with optional retries) ─────────────
        sdir = sim_path(output_dir, group_prefix, group_idx, sim_idx)
        tumdoz = os.path.join(sdir, r"fotelp-data\output\dat\tumdoz.dat")
        success = False
        last_err = None

        for attempt in range(1, retries + 1):
            exit_code = run_docker(sdir, env_path)
            if exit_code != 0:
                last_err = RuntimeError(f"Docker exited with code {exit_code}")
            else:
                if retries > 1:
                    ok = wait_for_file(tumdoz, timeout_s=120, poll_s=3)
                    if ok:
                        success = True
                        break
                    else:
                        last_err = FileNotFoundError(f"tumdoz.dat not found after waiting: {tumdoz}")
                else:
                    success = True
                    break

            if attempt < retries:
                _write_log(log_file,
                           f"[WARN] {group_prefix}={group_idx:02d} sim={sim_idx:02d} "
                           f"attempt {attempt} failed, retrying...")

        if not success:
            return _handle_failure(
                output_dir, group_idx, sim_idx, angles_clean,
                log_file, jsonl_file,
                note="docker_failed",
                error=last_err
            )

        # ── step 2: compute the metric ─────────────────────────────
        try:
            metric = compute_dose_mse(tumdoz)
        except FileNotFoundError as e:
            return _handle_failure(output_dir, group_idx, sim_idx, angles_clean,
                                  log_file, jsonl_file, note="dose_missing", error=e)
        except Exception as e:
            return _handle_failure(output_dir, group_idx, sim_idx, angles_clean,
                                  log_file, jsonl_file,
                                  note=f"metric_error:{type(e).__name__}", error=e)

    except Exception as e:
        return _handle_failure(output_dir, group_idx, sim_idx, angles_clean,
                              log_file, jsonl_file,
                              note=f"unexpected:{type(e).__name__}", error=e)

    # ── step 3: log the successful result ──────────────────────────
    _write_log(log_file,
               f"[{_now()}] sim {sim_idx:02d}: angles={angles_clean}  metric={metric:.6g}")
    _write_jsonl(jsonl_file, group_idx, sim_idx, angles_clean, metric, note=None)
    return metric


# ── helpers ────────────────────────────────────────────────────────────

def _handle_failure(output_dir, gidx, sidx, angles, log_file, jsonl_file,
                    note, error):
    _write_log(log_file,
               f"[ERROR] g={gidx:02d} s={sidx:02d} {note}: {error}")
    _write_jsonl(jsonl_file, gidx, sidx, angles, metric=None, note=note)
    return float("inf")


def _write_log(path, msg):
    with _log_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def _write_jsonl(path, gidx, sidx, angles, metric, note):
    record = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "group": int(gidx),
        "sim": int(sidx),
        "angles": angles,
        "metric": float(metric) if metric is not None and math.isfinite(metric) else None,
        "note": note,
    }
    with _log_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _now():
    return datetime.now().strftime("%H:%M:%S")