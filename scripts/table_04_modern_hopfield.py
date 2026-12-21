"""
Modern Hopfield / Dense Associative Memory baselines (Table 4).
Compares our model against the four variants in Table 4 of Krotov & Hopfield (2021):
  https://arxiv.org/pdf/2008.06996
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

# Варианты из таблицы 4 — A_i, A_ii, B и C. Пары функций для них заданы в lib/mhn.py.
MODEL_NAME = "B"
NUMBER_PLOT = 50
DATASET = "mnist"
NUMBER_OF_MEMORIES = 50
NUM_HIDDEN_UNITS = 50
S = 40
ZOOM = 3.5
RUNTIME = 200
FIGURE_NAME = f"table_04_model_{MODEL_NAME}"

cfg = functions.TABLE4_MODELS[MODEL_NAME]
print(f"Running Table-4 model {cfg['label']}")
power_str = "" if cfg["power"] is None else f" (power={cfg['power']})"
print(f"  f = {cfg['f']}{power_str},  g = {cfg['g']}")

memories, labels = functions.create_memories(DATASET, NUMBER_OF_MEMORIES)

# Для модели A можно заранее разделить пиксели по средней яркости всей выборки.
#memories = np.sign(memories - np.mean(memories))

# Кладём по картинке в каждый столбец. Вот почему здесь число образов
# должно совпадать с числом скрытых нейронов.
xi = memories.T.astype(np.float32)
num_visible_units = xi.shape[0]

mhn = functions.MHN(NUM_HIDDEN_UNITS, num_visible_units, xi, model=MODEL_NAME)

for i in range(NUMBER_PLOT):
    V0 = memories[i].copy()
    f_h, V = mhn.recall(V0.copy(), RUNTIME)

    fig, axes = plt.subplots(1, 2, figsize=(7, 4))
    plot_functions.plot_ring_with_image(
        DATASET, axes[0],
        activations=np.zeros_like(f_h),
        image=V0,
        title=f"Cue | Model {functions.TABLE4_MODELS[MODEL_NAME]['label']}",
        radius=1.5, s=S, zoom=ZOOM,
    )
    plot_functions.plot_ring_with_image(
        DATASET, axes[1],
        activations=f_h,
        image=V,
        title="Recall",
        radius=1.5, s=S, zoom=ZOOM,
    )
    plt.tight_layout()

config.finish_figure(FIGURE_NAME)
