"""
Thin wrapper around ThreadPoolExecutor for evaluating a batch of
candidate angle-sets in parallel.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from simulation.pipeline import evaluate_candidate


def evaluate_batch(candidates, output_dir, group_prefix, group_idx,
                   log_file, jsonl_file, n_jobs=6, retries=1):
    """
    Evaluate a list of angle-vectors in parallel.

    Parameters
    ----------
    candidates : list of angle-lists, e.g. [[327,57,12,140,125], ...]
    Returns a list of metric values (same order as candidates).
    """
    results = [None] * len(candidates)

    def _run_one(idx_angles):
        i, angles = idx_angles
        return i, evaluate_candidate(
            output_dir, group_prefix, group_idx,
            sim_idx=i + 1,
            angles=angles,
            log_file=log_file,
            jsonl_file=jsonl_file,
            retries=retries,
        )

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        futures = [pool.submit(_run_one, (i, ang))
                   for i, ang in enumerate(candidates)]
        for fut in as_completed(futures):
            i, metric = fut.result()
            results[i] = metric

    return results