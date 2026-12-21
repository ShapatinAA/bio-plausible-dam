"""
Capacity for different sigmoid approximations to the threshold (Figure 10).
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import os
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import config, functions, plot_functions

plt.close("all")
config.ensure_dirs()
config.set_seed(config.SEED)

# Чем больше SHARPNESS, тем круче переход от 0 к 1 в окрестности порога.
N_H_MAX = 10  # paper: 18
ITERATION = 5
THETA = 0.5
SHARPNESS = np.array([10.0, 20.0])
ARRAY_NAME = "Perfect_Recall_diff_sigmoids.npy"
FIGURE_NAME = "figure_10_capacity_sigmoids"
FIGURE_NAME_PANEL_B = "figure_10b_sigmoid_curves"

device = str(config.get_device())
print(f"Running on: {device}")

# На пересечениях с диагональю f(x) = x. Это неподвижные точки
# одиночного нейрона в пределе, когда влиянием соседей можно пренебречь.
x = torch.linspace(-0.1, 1.1, 500)
plt.figure()
for s in SHARPNESS:
    y = torch.sigmoid(s * (x - THETA))
    plt.plot(x, y, label=fr"sharpness ={s}", linewidth=3)

plt.plot(x, x, "k", label=r"$f(x) = x$", linewidth=3)
plt.xlabel("x", fontsize=30)
plt.ylabel(r"$f(x)$", fontsize=30)
plt.legend(fontsize=18)
plt.yticks(fontsize=18)
plt.xticks(fontsize=18)
config.finish_figure(FIGURE_NAME_PANEL_B)

# В этом опыте сигмоида работает и при восстановлении. В биты
# переводим только конечный ответ, когда пора считать совпадения.
Perfect_Recall = np.zeros((N_H_MAX, ITERATION, len(SHARPNESS)))

for k in range(len(SHARPNESS)):
    for i in range(ITERATION):
        print(f"Sharpness idx {k} (s={SHARPNESS[k]}), Iteration {i}")
        seed = config.SEED + k * 1000 + i
        for N_h in range(1, N_H_MAX):
            experiment = functions.CapacityExperimentSigmoid(
                N_h, THETA, SHARPNESS[k], device=device, seed=seed + N_h
            )
            Perfect_Recall[N_h, i, k] = experiment.recall_all_coding_level(runtime=1000)

config.save_array(Perfect_Recall, ARRAY_NAME)

# Сначала усредняем число совпадений по повторам, потом берём логарифм.
nn = np.arange(1, N_H_MAX)
plt.figure()
plt.plot(nn, nn, "-", color="#BB5566", label=r"Theory", linewidth=5)

colors = ["#004488", "#DDAA33"]
labels = [r"Sim: sharpness $= 10$", r"Sim: sharpness $= 20$"]

for k in range(len(SHARPNESS)):
    mean_vals = np.mean(Perfect_Recall[1:, :, k], axis=1)
    std_vals = np.std(Perfect_Recall[1:, :, k], axis=1)
    mean_log, std_log = plot_functions.log2_capacity_stats(mean_vals, std_vals)
    plt.errorbar(
        nn, mean_log, yerr=std_log, fmt="o-", color=colors[k],
        label=labels[k], linewidth=3, capsize=5, markersize=8,
    )

plt.xlabel("$N_h$", fontsize=30)
plt.ylabel(r"$\log_2(\text{Capacity})$", fontsize=30)
plt.xticks(ticks=nn, labels=nn, fontsize=18)
plt.gca().yaxis.set_major_locator(MultipleLocator(1))
plt.yticks(fontsize=18)
plt.legend(fontsize=18)
plt.tight_layout()
config.finish_figure(FIGURE_NAME)
