# FOTELP-VOX Radiotherapy Parameter Optimization

This repository is a cleaned-up version of the code originally written during a research internship at SANU in summer 2025.

Automatic tuning of input parameters for Monte Carlo radiotherapy simulations
of eye cancer treatment using **FOTELP-VOX**.

Three metaheuristic methods are compared on the same search space and seed
population to ensure a fair evaluation:

| Method | Library | Key idea |
|---|---|---|
| Genetic Algorithm (GA) | DEAP | Tournament selection, two-point crossover, Gaussian mutation |
| Particle Swarm Optimization (PSO) | PySwarms | Global-best topology with velocity clamping |
| Tabu Search (TS) | (custom) | Neighbourhood perturbation with tabu list + aspiration |

## Project structure

```
fotelp_optimization/
├── config.py                        # paths, search-space bounds, seed angles
├── preprocessing/
│   ├── img_to_mask.py               # PNG tumor images -> binary 0/1 matrices
│   ├── interpolate_slices.py        # fill missing slices via SDF interpolation
│   ├── crop_and_stack.py            # crop to body rect + stack into one file
│   └── visualize_masks.py           # render masks as color PNGs for inspection
├── simulation/
│   ├── runner.py                    # Docker integration & env-file generation
│   ├── metric.py                    # dose-distribution quality metric (MSE)
│   └── pipeline.py                  # full evaluate-one-candidate pipeline
├── optimizers/
│   ├── genetic_algorithm.py         # GA (DEAP)
│   ├── pso.py                       # PSO (PySwarms)
│   └── tabu_search.py               # Tabu Search
└── utils/
    ├── tracking.py                  # CSV / JSON logging helpers
    └── parallel.py                  # parallel batch evaluation
```

## Pipeline overview

The full workflow has two stages:

**1. Data preprocessing** — prepare the tumor mask that FOTELP-VOX needs:

```bash
# convert CT scan PNGs to binary masks
python -m preprocessing.img_to_mask

# interpolate the 7 known slices into all 27
python -m preprocessing.interpolate_slices

# crop to body region and stack into the final spojeno.txt
python -m preprocessing.crop_and_stack

# (optional) visualize the cropped masks
python -m preprocessing.visualize_masks
```

**2. Parameter optimization** — find the best Euler + beam angles:

```bash
python -m optimizers.genetic_algorithm
python -m optimizers.pso
python -m optimizers.tabu_search
```

Each optimizer produces a text log, a JSONL file with per-candidate results,
and CSV + JSON files with per-iteration convergence data.
GA and PSO also save checkpoints for resuming interrupted runs.

## Requirements

- Python 3.10+
- `numpy`, `scipy`, `pillow`, `deap`, `pyswarms`
- Docker (with the `fotvox2024:4.0.0` image)
