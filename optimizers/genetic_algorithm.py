"""
Genetic Algorithm optimizer for FOTELP-VOX parameter tuning.

Uses the DEAP library with tournament selection, two-point crossover,
and a custom Gaussian mutation.  Supports checkpointing so that long
runs can be resumed after interruption.
"""

import os
import random
import time
import pickle
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

from deap import base, creator, tools, algorithms

from config import (
    GA_OUTPUT_DIR, NUM_DIMS, LOWER_BOUNDS, UPPER_BOUNDS, SEED_ANGLES
)
from simulation.pipeline import evaluate_candidate
from utils.tracking import (
    iter_stats, append_csv_row, load_json_records, save_json_records
)

# ── DEAP type setup (done once at import time) ────────────────────────
if not hasattr(creator, "FitnessMin"):
    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

# ── paths ──────────────────────────────────────────────────────────────
LOG_FILE = os.path.join(GA_OUTPUT_DIR, "results_log.txt")
JSONL_FILE = os.path.join(GA_OUTPUT_DIR, "metrics_all.jsonl")
CSV_FILE = os.path.join(GA_OUTPUT_DIR, "gen_minima.csv")
JSON_FILE = os.path.join(GA_OUTPUT_DIR, "gen_minima.json")
CHECKPOINT = os.path.join(GA_OUTPUT_DIR, "checkpoint_ga.pkl")


# ── mutation ───────────────────────────────────────────────────────────

def _mutate(individual, indpb=0.4):
    """
    Per-gene mutation: with probability indpb each gene gets either a
    uniform jump (15 % chance) or a Gaussian nudge (85 %).  Both are
    wrapped modulo 360 so angles stay in range.
    """
    for i in range(len(individual)):
        if random.random() < indpb:
            if random.random() < 0.15:
                step = random.uniform(-30, 30)
            else:
                step = random.gauss(0, 25)
            individual[i] = int((individual[i] + step) % 360)
    return (individual,)


# ── toolbox ────────────────────────────────────────────────────────────

toolbox = base.Toolbox()

for i in range(NUM_DIMS):
    lo, hi = LOWER_BOUNDS[i], UPPER_BOUNDS[i]
    toolbox.register(f"attr_{i}", random.randint, lo, hi)

toolbox.register(
    "individual", tools.initCycle, creator.Individual,
    tuple(getattr(toolbox, f"attr_{i}") for i in range(NUM_DIMS)),
    n=1,
)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("mate", tools.cxTwoPoint)
toolbox.register("mutate", _mutate, indpb=0.4)
toolbox.register("select", tools.selTournament, tournsize=2)


# ── evaluation wrapper (called by DEAP) ───────────────────────────────

_current_gen = 0   # set by run_ga before each generation

def _eval_one(individual):
    sim_idx = getattr(individual, "_sim_idx", 1)
    angles = [int(x) % 360 for x in individual]
    val = evaluate_candidate(
        GA_OUTPUT_DIR, "gen", _current_gen, sim_idx,
        angles, LOG_FILE, JSONL_FILE,
    )
    return (val,)

toolbox.register("evaluate", _eval_one)


# ── main loop ─────────────────────────────────────────────────────────

def run_ga(pop_size=24, ngen=35, cxpb=0.6, mutpb=0.4,
           n_jobs=6, metric_target=None, time_limit_min=None,
           seed_angles=None, force_restart=False):
    """
    Run the GA and return (best_metric, best_angles, per_gen_records).
    """
    global _current_gen
    random.seed(42)
    np.random.seed(42)

    os.makedirs(GA_OUTPUT_DIR, exist_ok=True)
    gen_records = load_json_records(JSON_FILE)

    # ── resume or fresh start ──────────────────────────────────────
    resumed = False
    if not force_restart and os.path.exists(CHECKPOINT):
        with open(CHECKPOINT, "rb") as f:
            cp = pickle.load(f)
        population = cp["population"]
        hof = cp["halloffame"]
        start_gen = cp["generation"] + 1
        random.setstate(cp["random_state"])
        np.random.set_state(cp["numpy_random_state"])
        resumed = True
        print(f"[GA] Resuming from generation {start_gen}")
    else:
        if force_restart and os.path.exists(CHECKPOINT):
            os.remove(CHECKPOINT)
        population = []
        if seed_angles:
            for a in seed_angles:
                population.append(creator.Individual([int(x) % 360 for x in a]))
        while len(population) < pop_size:
            population.append(toolbox.individual())
        hof = tools.HallOfFame(1)
        start_gen = 1

    if resumed and start_gen > ngen:
        ngen = start_gen

    _write_header(pop_size, ngen, cxpb, mutpb, time_limit_min)
    t0 = time.time()

    # ── initial evaluation (gen 1) if starting fresh ───────────────
    if not resumed and start_gen == 1:
        _current_gen = 1
        _assign_sim_indices(population)
        _parallel_evaluate(population, n_jobs)
        hof.update(population)
        _log_gen(1, population, gen_records)
        _save_checkpoint(1, population, hof)
        start_gen = 2

    # ── main GA loop ──────────────────────────────────────────────
    for gen in range(start_gen, ngen + 1):
        _current_gen = gen
        offspring = algorithms.varAnd(population, toolbox, cxpb=cxpb, mutpb=mutpb)
        _assign_sim_indices(offspring)
        _parallel_evaluate(offspring, n_jobs)
        hof.update(offspring)
        _log_gen(gen, offspring, gen_records)

        # elitism: keep the single best individual
        elite = tools.selBest(offspring, k=1)
        rest = toolbox.select(offspring, k=len(population) - 1)
        population[:] = elite + rest

        _save_checkpoint(gen, population, hof)

        best_so_far = _best_metric(gen_records)
        if metric_target is not None and best_so_far <= metric_target:
            print(f"[GA] Target reached: {best_so_far:.6g}")
            break
        if time_limit_min and (time.time() - t0) >= time_limit_min * 60:
            print(f"[GA] Time limit ({time_limit_min} min) reached.")
            break

    best_metric = _best_metric(gen_records)
    best_angles = list(hof[0]) if len(hof) else None
    elapsed = timedelta(seconds=int(time.time() - t0))
    print(f"[GA] Done in {elapsed}.  Best metric = {best_metric:.6g}")
    return best_metric, best_angles, gen_records


# ── internal helpers ──────────────────────────────────────────────────

def _assign_sim_indices(individuals):
    for i, ind in enumerate(individuals, start=1):
        ind._sim_idx = i


def _parallel_evaluate(individuals, n_jobs):
    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        futures = {pool.submit(_eval_one, ind): ind for ind in individuals}
        for fut in as_completed(futures):
            ind = futures[fut]
            ind.fitness.values = fut.result()


def _log_gen(gen, individuals, gen_records):
    metrics = [ind.fitness.values[0] for ind in individuals]
    mn, avg, mx = iter_stats(metrics)

    append_csv_row(CSV_FILE, "generation,min,avg,max",
                   [gen, f"{mn:.6g}", f"{avg:.6g}", f"{mx:.6g}"])

    if all(np.isinf(m) for m in metrics):
        gen_records.append({"gen": gen, "metric": None, "angles": None})
    else:
        best_ind = min(individuals, key=lambda x: x.fitness.values[0])
        gen_records.append({
            "gen": gen,
            "metric": float(best_ind.fitness.values[0]),
            "angles": [int(x) for x in best_ind],
        })
    save_json_records(JSON_FILE, gen_records)


def _save_checkpoint(gen, population, hof):
    cp = {
        "generation": gen,
        "population": population,
        "halloffame": hof,
        "random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
    }
    with open(CHECKPOINT, "wb") as f:
        pickle.dump(cp, f)


def _best_metric(records):
    valid = [r["metric"] for r in records if r.get("metric") is not None]
    return min(valid) if valid else float("inf")


def _write_header(pop_size, ngen, cxpb, mutpb, tlimit):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write("\n" + "=" * 72 + "\n")
        f.write(f"GA RUN  {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"pop={pop_size}  ngen={ngen}  cxpb={cxpb}  mutpb={mutpb}  "
                f"time_limit={tlimit}\n")
        f.write("=" * 72 + "\n")


# ── entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    best, best_ind, records = run_ga(
        pop_size=24, ngen=35, cxpb=0.6, mutpb=0.4,
        n_jobs=6, seed_angles=SEED_ANGLES, force_restart=True,
    )
    print(f"Best metric: {best}  Angles: {best_ind}")