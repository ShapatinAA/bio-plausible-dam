"""
Capacity vs hidden size for different optimal and non-optimal thresholds (Figure 1a).
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import config, functions, plot_functions

plt.close("all")
config.ensure_dirs()
config.set_seed(config.SEED)

# Пока столбцы xi почти ортогональны и имеют длину около sqrt(N_v),
# отклик скрытого нейрона для своего кода близок к 0 или 1.
# Порог 0.5 оставляет одинаковый запас по обе стороны. Проверим заодно оба края.
N_H_MAX = 8  # in thepaper: 18
ITERATION = 5
THETA_OPTIMAL = 0.5
THETA_VALUES = np.array([THETA_OPTIMAL, 0.0, 1.0])
ARRAY_NAME = "Perfect_Recall_diff_thresholds.npy"
FIGURE_NAME = "figure_01a_capacity_thresholds"

device = str(config.get_device())
print(f"Running on: {device}")

# Первый индекс совпадает с числом нейронов. Строку с номером 0 пропускаем,
# а правая граница range в перебор не входит.
Perfect_Recall = np.zeros((N_H_MAX, ITERATION, len(THETA_VALUES)))

for k in range(len(THETA_VALUES)):
    for i in range(ITERATION):
        print(f"Theta idx {k}, Iteration {i}")
        seed = config.SEED + k * 1000 + i
        for N_h in range(1, N_H_MAX):
            experiment = functions.CapacityExperimentThreshold(
                N_h, THETA_VALUES[k], device=device, seed=seed + N_h
            )
            Perfect_Recall[N_h, i, k] = experiment.recall_all_coding_level(runtime=1000)

config.save_array(Perfect_Recall, ARRAY_NAME)

# На шкале log2 рост на единицу означает удвоение числа восстановленных кодов.
nn = np.arange(1, N_H_MAX)
colors = ["#004488", "#F9AE00", "#117733"]
labels = [
    r"Sim: $\theta = 0.5$",
    r"Sim: $\theta = 0$",
    r"Sim: $\theta = 1$",
]

plot_functions.plot_capacity_vs_nh(nn, Perfect_Recall, labels, colors)
config.finish_figure(FIGURE_NAME)
