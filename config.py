"""
Global configuration for the FOTELP-VOX optimization pipeline.
All paths, search space bounds and seed angles are defined here.
"""

import os

# ── Paths ──────────────────────────────────────────────────────────────
SIM_ROOT = r"E:\Karcinom oka\simulacije"
ENV_TEMPLATE = r"E:\Karcinom oka\Karcinom oka - program\user.json"
MASK_PATH = r"E:\Karcinom oka\Karcinom oka - program\spojeno.txt"

# Each optimizer writes its own results under a separate subfolder
GA_OUTPUT_DIR = r"E:\Karcinom oka\Karcinom oka - program\user_jsons"
PSO_OUTPUT_DIR = r"E:\Karcinom oka\Karcinom oka - program\user_jsons_pso"
TS_OUTPUT_DIR = r"E:\Karcinom oka\Karcinom oka - program\user_jsons_tabu"

# ── Docker ─────────────────────────────────────────────────────────────
DOCKER_IMAGE = "softeng.pmf.kg.ac.rs/fotvox2024:4.0.0"

# ── Search space ───────────────────────────────────────────────────────
# 5 angular parameters: 3 Euler angles + 2 beam direction angles
NUM_DIMS = 5
LOWER_BOUNDS = [0] * NUM_DIMS
UPPER_BOUNDS = [359] * NUM_DIMS

# ── Target dose for the metric (Gy) ───────────────────────────────────
TARGET_DOSE = 60.0

# ── Seed angles used across all three methods for fair comparison ──────
SEED_ANGLES = [
    [327,  57,  12, 140, 125],
    [114,  71,  52, 346, 279],
    [ 44, 302, 216,  16,  15],
    [ 47, 111, 119, 258, 308],
    [ 13, 287, 101, 332, 359],
    [279, 214, 112, 229, 301],
    [142,   3,  81, 357, 216],
    [174, 142,  79, 110, 172],
    [ 52,  47, 194,  49, 183],
    [176, 309, 135,  22, 235],
    [274,  63, 193,  40, 282],
    [150, 321, 316, 185, 295],
    [ 98,  35,  23, 338, 116],
    [148,  40, 119,  51, 194],
    [142, 232, 325, 186,  83],
    [189, 181, 107, 343, 136],
    [359, 349, 331,  36, 311],
    [325,  87, 273, 125,  83],
    [236, 194, 138, 327, 352],
    [285, 112, 350, 166,  28],
    [117,  16, 161, 205, 137],
    [ 33, 108, 290, 161, 108],
    [335, 255, 202, 329, 234],
    [ 73, 135,  71, 126, 287],
]