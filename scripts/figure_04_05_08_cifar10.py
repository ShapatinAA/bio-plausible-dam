"""
CIFAR-10 experiments for Figures 4, 5, 8, and classification (Table 1).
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
import seaborn as sns
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import config, functions, plot_functions, Classifiers

plt.close("all")
config.ensure_dirs()
config.set_seed(config.SEED)

# На всех NUMBER_OF_MEMORIES картинках учим сеть, а затем проверяем,
# как она помнит первые NUMBER_OF_SEEN_RECALL из них.
DATASET = "cifar10"
NUM_HIDDEN_UNITS = 500
NUM_VISIBLE_UNITS = 3 * 1024  # 3072
NUMBER_OF_MEMORIES = 50000
NUMBER_OF_SEEN_RECALL = 1000  # in thepaper: 50000
NUMBER_OF_UNSEEN_RECALL = 100  # in thepaper: 10000
RUNTIME = 200
IMAGE_SIZE = 32
NUM_EPOCHS = 2000  # in the paper: 150000
LR = 1e-5
PLOT_SIZE = 40
PLOT_ZOOM = 3
TRAIN_SEED = config.SEED

if __name__ == "__main__":
    device = config.get_device()
    print(f"Running on device: {device}")

    # На входе 3072 значения яркости по трём каналам. Метки классов оставим для оценки кода.
    memories, labels = functions.create_memories(DATASET, NUMBER_OF_MEMORIES)
    memories = memories.reshape(len(memories), -1)  # (N, 3*d*d)

    xi, theta, final_loss = functions.optimize_weights_sigmoid(
        DATASET, memories, NUM_HIDDEN_UNITS, NUM_EPOCHS, LR, verbose=True, seed=TRAIN_SEED
    )

    # Матрица и порог учились вместе. Для воспроизведения нужны оба из одного запуска.
    config.save_array(xi.detach().cpu().numpy(), f"{NUM_HIDDEN_UNITS}h_xi_{DATASET}.npy")
    config.save_array(theta.detach().cpu().numpy(), f"{NUM_HIDDEN_UNITS}h_theta_{DATASET}.npy")

    # С диска читаем массивы NumPy и возвращаем их на устройство, где пойдёт расчёт.
    xi = torch.tensor(config.load_array(f"{NUM_HIDDEN_UNITS}h_xi_{DATASET}.npy"), dtype=torch.float32, device=device)
    theta = torch.tensor(config.load_array(f"{NUM_HIDDEN_UNITS}h_theta_{DATASET}.npy"), dtype=torch.float32, device=device)

    # Рис. 4. На вход подаём знакомую картинку. Сохраняем и набор сработавших
    # нейронов f_h, и картинку V, которая из этого набора получилась.
    dense_am = functions.DENSE_AM(NUM_HIDDEN_UNITS, NUM_VISIBLE_UNITS, xi, theta)

    Stable_Hidden_Patterns = []
    Stable_Visible_Patterns = []
    for i in range(NUMBER_OF_SEEN_RECALL):
        time_start = time.time()
        if i % 100 == 0:
            print(f"Recall iteration: {i}/{NUMBER_OF_SEEN_RECALL}")

        V_0 = memories[i, :].copy()  # cue
        # V_0 += 0.05 * np.random.normal(0, 1, np.shape(V_0))  # optional noise
        factor_v_initialize = 1
        f_h, V = dense_am.recall(factor_v_initialize * V_0.copy(), RUNTIME)
        # На кольце в примере ниже видны только первые 50 из 500 нейронов.
        # fig, axes = plt.subplots(1, 2, figsize=(5, 5))

        # # Исходная картинка
        # plot_functions.plot_ring_with_image(DATASET,
        #     axes[0],
        #     activations=np.zeros_like(f_h)[0:50],
        #     image=V_0,
        #     title="Cue",
        #     radius=1.5,
        #     s=PLOT_SIZE,
        #     zoom=PLOT_ZOOM,
        # )

        # # Восстановленная картинка
        # plot_functions.plot_ring_with_image(DATASET,
        #     axes[1],
        #     activations=f_h[0:50],
        #     image=V.numpy(),
        #     title="Recall",
        #     radius=1.5,
        #     s=PLOT_SIZE,
        #     zoom=PLOT_ZOOM,
        # )

        # plt.tight_layout()
        # config.finish_figure(f"figure_04_seen_recall_{i}")

        Stable_Hidden_Patterns.append(f_h)
        Stable_Visible_Patterns.append(V)

        time_end = time.time()
        
    config.save_array([tensor.detach().cpu().numpy() for tensor in Stable_Hidden_Patterns], f"{NUM_HIDDEN_UNITS}h_Stable_Hidden_Patterns_{DATASET}.npy")

    config.save_array([tensor.detach().cpu().numpy() for tensor in Stable_Visible_Patterns], f"{NUM_HIDDEN_UNITS}h_Stable_Visible_Patterns_{DATASET}.npy")
    print(f"Time per iteration of cue-recall: {time_end - time_start:.4f} seconds")

    # Смотрим, сколько разных скрытых кодов получилось на знакомых картинках.
    Stable_Hidden_Patterns = config.load_array(f"{NUM_HIDDEN_UNITS}h_Stable_Hidden_Patterns_{DATASET}.npy")
    Stable_Visible_Patterns = config.load_array(f"{NUM_HIDDEN_UNITS}h_Stable_Visible_Patterns_{DATASET}.npy")

    # Если три картинки дали один и тот же код, в num_duplicates он попадёт
    # ровно один раз. Считаем коды с повторами.
    unique_rows, counts = np.unique(Stable_Hidden_Patterns, axis=0, return_counts=True)
    num_duplicates = np.sum(counts > 1)
    print(f"Number of unique Recalled Stable Hidden Patterns: {len(unique_rows)}")
    print(f"Number of duplicate Stable_Hidden_Patterns: {num_duplicates}")

    Stable_Hidden_Patterns = np.array(Stable_Hidden_Patterns)
    Stable_Visible_Patterns = np.array(Stable_Visible_Patterns)

    # Для новых картинок используем те же веса и тот же порог. Повторного обучения памяти нет.
    xi = config.load_array(f"{NUM_HIDDEN_UNITS}h_xi_{DATASET}.npy")
    theta = config.load_array(f"{NUM_HIDDEN_UNITS}h_theta_{DATASET}.npy")
    dense_am = functions.DENSE_AM(NUM_HIDDEN_UNITS, NUM_VISIBLE_UNITS, xi, theta)

    # Рис. 5а. Каждый столбец xi разворачиваем в три цветовых канала по 32 × 32.
    plot_functions.plot_weight_images(xi, dataset=DATASET)
    config.finish_figure()

    # Рис. 5б. Каждый столбец xi содержит веса одного нейрона.
    # corrcoef сравнивает строки, поэтому передаём ему xi.T.
    dot_matrix = np.corrcoef(xi.T)
    plt.figure(figsize=(4, 3))
    sns.heatmap(
        dot_matrix,
        annot=False,
        cmap="grey",
        center=0,
        xticklabels=np.arange(1, NUM_HIDDEN_UNITS + 1),
        yticklabels=np.arange(1, NUM_HIDDEN_UNITS + 1),
        cbar_kws={"shrink": 0.8},
    )
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.xlabel("Hidden Units", fontsize=14)
    plt.ylabel("Hidden Units", fontsize=14)
    plt.xticks([])
    plt.yticks([])
    plt.tight_layout()
    config.finish_figure()

    # Теперь берём тестовые картинки. Память их впервые видит здесь.
    memories_unseen, labels_unseen = functions.create_memories(
        DATASET, NUMBER_OF_UNSEEN_RECALL, train=False)
    memories_unseen = memories_unseen.reshape(len(memories_unseen), -1)  # (N, 3*d*d)

    memories_seen, labels_seen = functions.create_memories(
        DATASET, NUMBER_OF_MEMORIES, train=True)
    memories_seen = memories_seen.reshape(len(memories_seen), -1)  # (N, 3*d*d)

    Stable_Hidden_Patterns = []
    Stable_Visible_Patterns = []

    for i in range(NUMBER_OF_UNSEEN_RECALL):
        time_start = time.time()

        if i % 100 == 0:
            print(f"Recall iteration: {i}/{NUMBER_OF_UNSEEN_RECALL}")

        V_0 = memories_unseen[i, :].copy()  # cue
        # V_0 += 0.05 * np.random.normal(0, 1, np.shape(V_0))  # optional noise

        factor_v_initialize = 1

        f_h, V = dense_am.recall(factor_v_initialize * V_0.copy(), RUNTIME)
        Stable_Hidden_Patterns.append(f_h)
        Stable_Visible_Patterns.append(V)

        time_end = time.time()

        # Блок ниже рисует подсказку и ответ сети для картинок из тестовой выборки.
        # fig, axes = plt.subplots(1, 2, figsize=(5, 5))
        # plot_functions.plot_ring_with_image(DATASET,
        #     axes[0],
        #     activations=np.zeros_like(f_h)[0:50],
        #     image=V_0,
        #     title="Cue - Unseen",
        #     radius=1.5,
        #     s=PLOT_SIZE,
        #     zoom=PLOT_ZOOM,
        # )
        # plot_functions.plot_ring_with_image(DATASET,
        #     axes[1],
        #     activations=f_h[0:50],
        #     image=V.numpy(),
        #     title="Recall",
        #     radius=1.5,
        #     s=PLOT_SIZE,
        #     zoom=PLOT_ZOOM,
        # )
        # plt.tight_layout()
        # config.finish_figure(f"figure_04_unseen_recall_{i}")

    config.save_array([tensor.detach().cpu().numpy() for tensor in Stable_Hidden_Patterns], f"{NUM_HIDDEN_UNITS}h_unseen_Stable_Hidden_Patterns_{DATASET}.npy")

    config.save_array([tensor.detach().cpu().numpy() for tensor in Stable_Visible_Patterns], f"{NUM_HIDDEN_UNITS}h_unseen_Stable_Visible_Patterns_{DATASET}.npy")

    config.save_array(labels_unseen, f"unseen_labels_{DATASET}.npy")
    config.save_array(labels_seen, f"seen_labels_{DATASET}.npy")

    print(f"Time per iteration of cue-recall: {time_end - time_start:.4f} seconds")

    # Рис. 8. Сначала обучаем классификатор на исходных картинках для сравнения.
    rep = "actual"
    memories_train, labels_train = functions.create_memories(DATASET, NUMBER_OF_SEEN_RECALL, train=True)
    memories_test, labels_test = functions.create_memories(DATASET, NUMBER_OF_UNSEEN_RECALL, train=False)
    training_loss, test_loss, preds, model, train_acc, test_acc = Classifiers.train_nonlinear_classifier(
        memories_train, labels_train, memories_test, labels_test, rep, epochs=100
    )  # The complete result is based on 2000 epochs

    # Теперь классификатор видит только то, что удалось восстановить в видимом слое.
    rep = "visible"
    memories_test = config.load_array(f"{NUM_HIDDEN_UNITS}h_unseen_Stable_Visible_Patterns_{DATASET}.npy")
    labels_test = config.load_array(f"unseen_labels_{DATASET}.npy")

    memories_train = config.load_array(f"{NUM_HIDDEN_UNITS}h_Stable_Visible_Patterns_{DATASET}.npy")[0:NUMBER_OF_SEEN_RECALL, :]
    labels_train = config.load_array(f"seen_labels_{DATASET}.npy")[0:NUMBER_OF_SEEN_RECALL]

    memories_train = memories_train.reshape(len(memories_train), -1)
    memories_test = memories_test.reshape(len(memories_test), -1)

    training_loss, test_loss, preds, model, train_acc, test_acc = Classifiers.train_nonlinear_classifier(
        memories_train, labels_train, memories_test, labels_test, rep, epochs=200
    )  # The complete result is based on 2000 epochs

    # Наконец, пробуем определить класс прямо по 500 битам скрытого слоя.
    rep = "hidden"
    memories_test = config.load_array(f"{NUM_HIDDEN_UNITS}h_unseen_Stable_Hidden_Patterns_{DATASET}.npy")
    labels_test = config.load_array(f"unseen_labels_{DATASET}.npy")

    memories_train = config.load_array(f"{NUM_HIDDEN_UNITS}h_Stable_Hidden_Patterns_{DATASET}.npy")[0:NUMBER_OF_SEEN_RECALL, :]
    labels_train = config.load_array(f"seen_labels_{DATASET}.npy")[0:NUMBER_OF_SEEN_RECALL]

    memories_train = memories_train.reshape(len(memories_train), -1)
    memories_test = memories_test.reshape(len(memories_test), -1)

    training_loss, test_loss, preds, model, train_acc, test_acc = Classifiers.train_nonlinear_classifier(
        memories_train, labels_train, memories_test, labels_test, rep, epochs=100
    )  # The complete result is based on 2000 epochs
