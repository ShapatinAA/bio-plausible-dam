"""
Capacity for different time constants (Figure 11).
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import os
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import config, functions, plot_functions

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

config.ensure_dirs()
config.set_seed(config.SEED)

# TAU_RATIO = tau_v / tau_h. Чем медленнее меняется видимый слой,
# тем дольше скрытый слой видит почти исходную подсказку.
ITERATION = 5
THETA = 0.5
TAU_RATIO = np.array([1, 2, 4, 6])
N_H = 10
RUNTIME = 200
ARRAY_NAME = "Perfect_Recall_diff_tau_ratio.npy"
FIGURE_NAME = "figure_11_capacity_time_constants"

device = str(config.get_device())
print(f"Running on: {device}")

Perfect_Recall = np.zeros((ITERATION, len(TAU_RATIO)))

for k in range(len(TAU_RATIO)):
    for i in range(ITERATION):
        print(f"tau_Ratio idx {k}, Iteration {i}")
        seed = config.SEED + k * 1000 + i
        experiment = functions.CapacityExperimentTauRatio(
            N_H, THETA, tau_rartio=TAU_RATIO[k], device=device, seed=seed
        )
        Perfect_Recall[i, k] = experiment.recall_all_coding_level(runtime=RUNTIME)

config.save_array(Perfect_Recall, ARRAY_NAME)
Perfect_Recall = config.load_array(ARRAY_NAME)

# Число скрытых нейронов фиксировано, поэтому верхняя граница на графике горизонтальна.
plot_functions.plot_capacity_vs_param(
    TAU_RATIO, Perfect_Recall, xlabel=r"$\tau_v / \tau_h$", optimal_nh=N_H
)
config.finish_figure(FIGURE_NAME)
