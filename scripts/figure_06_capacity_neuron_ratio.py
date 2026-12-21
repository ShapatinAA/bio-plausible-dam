"""
Capacity vs visible/hidden neuron ratio (Figure 6).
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

# Скрытый слой оставляем прежним. При N_H = 10 всегда проверяем 1024 кода,
# а отношение N_v / N_h задаёт, сколько видимых нейронов отвести под образ.
ITERATION = 5
THETA = 0.5
RATIO = np.array([1, 5, 10, 20, 40])
N_H = 10
RUNTIME = 200
ARRAY_NAME = "Perfect_Recall_diff_ratio.npy"
FIGURE_NAME = "figure_06_capacity_neuron_ratio"

device = str(config.get_device())
print(f"Running on: {device}")

Perfect_Recall = np.zeros((ITERATION, len(RATIO)))

for k in range(len(RATIO)):
    for i in range(ITERATION):
        print(f"Ratio idx {k}, Iteration {i}")
        seed = config.SEED + k * 1000 + i
        experiment = functions.CapacityExperimentRatio(
            N_H, THETA, ratio=RATIO[k], device=device, seed=seed
        )
        Perfect_Recall[i, k] = experiment.recall_all_coding_level(runtime=RUNTIME)

config.save_array(Perfect_Recall, ARRAY_NAME)

# Если вернулись все коды, на графике получим log2(1024) = 10 при любом отношении.
plot_functions.plot_capacity_vs_param(
    RATIO, Perfect_Recall, xlabel=r"$N_v / N_h$", optimal_nh=N_H
)
config.finish_figure(FIGURE_NAME)
