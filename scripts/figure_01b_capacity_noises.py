"""
Capacity vs hidden size for different noise levels (Figure 1b).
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

# Порог фиксируем посередине. SIGMA задаёт стандартное отклонение
# гауссова шума, который прибавляется к видимой подсказке.
N_H_MAX = 8  # in the paper: 18
ITERATION = 5
THETA = 0.5
SIGMA = np.array([1.0, 3.0])
ARRAY_NAME = "Perfect_Recall_diff_noises.npy"
FIGURE_NAME = "figure_01b_capacity_noises"

device = str(config.get_device())
print(f"Running on: {device}")

Perfect_Recall = np.zeros((N_H_MAX, ITERATION, len(SIGMA)))

for k in range(len(SIGMA)):
    for i in range(ITERATION):
        print(f"Sigma idx {k}, Iteration {i}")
        seed = config.SEED + k * 1000 + i
        for N_h in range(1, N_H_MAX):
            experiment = functions.CapacityExperimentNoise(
                N_h, theta=THETA, device=device, seed=seed + N_h
            )
            # Шумим один раз, на старте. К концу прогона должны вернуться все исходные биты.
            Perfect_Recall[N_h, i, k] = experiment.recall_all_coding_level(
                runtime=100, sigma=SIGMA[k]
            )

config.save_array(Perfect_Recall, ARRAY_NAME)

# Каждая кривая отвечает одному уровню шума, у обеих один теоретический предел.
nn = np.arange(1, N_H_MAX)
colors = ["#004488", "#F8AF03"]
labels = [r"Sim: $\sigma_v = 1$", r"Sim: $\sigma_v = 3$"]

plot_functions.plot_capacity_vs_nh(nn, Perfect_Recall, labels, colors)
config.finish_figure(FIGURE_NAME)
