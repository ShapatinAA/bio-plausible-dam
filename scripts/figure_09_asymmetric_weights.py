"""
Asymmetric heterogeneous weights (Figure 9).
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import time
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import config, functions, plot_functions


plt.close("all")
config.ensure_dirs()
config.set_seed(config.SEED)

# Config
DATASET = "cifar10"  # "mnist" or "cifar10"
NUMBER_OF_RECALL_TEST = 100 if DATASET == "cifar10" else 100 # in the paper: 10000
RUNTIME = 200
NUMBER_OF_MEMORIES = 50000 if DATASET == "cifar10" else 60000
NUM_EPOCHS = 2000  # in the paper: 150000
LR = 1e-4 if DATASET == "cifar10" else 1e-3
S = 40 if DATASET == "cifar10" else 100
ZOOM = 3 if DATASET == "cifar10" else 3.5
NUM_HIDDEN_UNITS = 500 if DATASET == "cifar10" else 50
NUM_VISIBLE_UNITS = 3 * 1024 if DATASET == "cifar10" else 28 * 28  # 3072 or 784
TRAIN_SEED = config.SEED

device = config.get_device()
print(f"Running on device: {device}")

# Step 1: Create memories
memories, labels = functions.create_memories(DATASET, NUMBER_OF_MEMORIES)
memories = memories.reshape(len(memories), -1)

# Step 2: Find optimal weights and threshold
xi_vh, xi_hv, theta, final_loss = functions.asymmetric_optimize_weights_sigmoid(
    DATASET, memories, NUM_HIDDEN_UNITS, NUM_EPOCHS, LR,
    verbose=True, seed=TRAIN_SEED,
)

config.save_array(xi_vh.detach().cpu().numpy(), f"assym_xi_vh_{DATASET}.npy")
config.save_array(xi_hv.detach().cpu().numpy(), f"assym_xi_hv_{DATASET}.npy")
config.save_array(theta.detach().cpu().numpy(), f"assym_theta_{DATASET}.npy")

xi_vh = torch.tensor(config.load_array(f"assym_xi_vh_{DATASET}.npy"), device=device)
theta = torch.tensor(config.load_array(f"assym_theta_{DATASET}.npy"), device=device)
xi_hv = torch.tensor(config.load_array(f"assym_xi_hv_{DATASET}.npy"), device=device)

# Step 3: Run Dense Associative Memory dynamics for recall
dense_am = functions.Assym_DENSE_AM(
    NUM_HIDDEN_UNITS, NUM_VISIBLE_UNITS, xi_vh, xi_hv, theta
)

Stable_Hidden_Patterns = []
Stable_Visible_Patterns = []

for i in range(NUMBER_OF_RECALL_TEST):
    time_start = time.time()

    if i % 100 == 0:
        print(f"Recall iteration: {i}/{NUMBER_OF_RECALL_TEST}")

    V_0 = memories[i, :].copy()
    factor_v_initialize = 1

    f_h, V = dense_am.recall(factor_v_initialize * V_0.copy(), RUNTIME)
    Stable_Hidden_Patterns.append(f_h)
    Stable_Visible_Patterns.append(V)

    fig, axes = plt.subplots(1, 2, figsize=(5, 5))
    plot_functions.plot_ring_with_image(
        DATASET, axes[0],
        activations=np.zeros_like(f_h)[0:50],
        image=V_0, title="Cue", radius=1.5, s=S, zoom=ZOOM,
    )
    plot_functions.plot_ring_with_image(
        DATASET, axes[1],
        activations=f_h[0:50],
        image=V.numpy(), title="Recall", radius=1.5, s=S, zoom=ZOOM,
    )
    plt.tight_layout()
    config.finish_figure(f"figure_09_recall_{DATASET}_{i}")

    time_end = time.time()

config.save_array(
    [tensor.detach().cpu().numpy() for tensor in Stable_Hidden_Patterns],
    f"assym_Stable_Hidden_Patterns_{DATASET}.npy",
)
config.save_array(
    [tensor.detach().cpu().numpy() for tensor in Stable_Visible_Patterns],
    f"assym_Stable_Visible_Patterns_{DATASET}.npy",
)

print(f"Time per iteration of cue-recall: {time_end - time_start:.4f} seconds")
