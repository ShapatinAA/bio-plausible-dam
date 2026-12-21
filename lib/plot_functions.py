"""
Plotting helpers for figures.
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

# В центре кольца — картинка, по окружности — скрытые нейроны.
def plot_ring_with_image(dataset, ax, activations, image, title,
                         threshold=0.5, radius=1.8, s=20, zoom=3.5):
    """Plot activations on a ring with a CIFAR (RGB) or MNIST (grayscale) image in the center."""

    # Растягиваем яркость только для показа. У однотонной картинки диапазон нулевой.
    if np.max(image) > np.min(image):  # Avoid division by zero
        image = (image - np.min(image)) / (np.max(image) - np.min(image))

    # Ноль и 2π на кольце совпадают. Если включить правый край, две точки слипнутся.
    n = len(activations)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)

    # Чёрная точка означает, что соответствующая активация выше порога отрисовки.
    colors = ["#000000" if val > threshold else "#F1EBEB" for val in activations]
    ax.scatter(x, y, c=colors, s=s, edgecolors='black', linewidths=.5)

    # Восстанавливаем расположение пикселей в том же порядке, что и в lib/data.py.
    if dataset.lower() == "mnist":
        # У цифры единственный канал. Для imshow достаточно двух измерений.
        if image.ndim == 1 and image.shape[0] == 784:
            image = image.reshape(28, 28)
        elif image.ndim == 3 and image.shape[0] == 1:
            image = image.squeeze(0)
        cmap = "gray"
    elif dataset.lower() == "cifar10":
        # У PyTorch канал идёт первым, а imshow ждёт тройку RGB у каждого пикселя.
        if image.ndim == 1 and image.shape[0] == 3072:
            image = image.reshape(3, 32, 32)
        if image.shape[0] == 3:
            image = np.transpose(image, (1, 2, 0))  # (32, 32, 3)
        cmap = None  # RGB image
    else:
        raise ValueError("dataset must be 'mnist' or 'cifar10'")

    # Картинку привязываем к центру кольца в координатах графика.
    imagebox = OffsetImage(image, zoom=zoom, cmap=cmap)
    ab = AnnotationBbox(imagebox, (0, 0), frameon=False)
    ax.add_artist(ab)

    ax.set_aspect('equal')
    ax.set_title(title, fontsize=14)
    ax.axis('off')


def plot_weight_images(xi, dataset):
    """Plot columns of xi as image grids (MNIST grayscale or CIFAR-10 RGB)."""
    a1, a2 = 5, 5  # grid size
    f1, f2 = 8, 8  # figure size
    batch_size = a1 * a2

    # Столбец xi показываем как отдельную картинку. У каждого столбца свой
    # масштаб яркости, поэтому сравнивать здесь удобно форму деталей.
    if hasattr(xi, "detach"):
        xi = xi.detach().cpu().numpy()

    total_images = xi.shape[1]

    if dataset.lower() == "mnist":
        for start in range(0, total_images, batch_size):
            end = min(start + batch_size, total_images)
            fig, axes = plt.subplots(a1, a2, figsize=(f1, f2))
            axes = axes.flatten()
            im = None

            for i, ax in enumerate(axes):
                idx = start + i
                if idx >= end:
                    ax.axis("off")
                    continue
                w = xi[:, idx]
                vmin, vmax = w.min(), w.max()
                img = w.reshape(28, 28)
                img = (img - vmin) / (vmax - vmin) if vmax > vmin else img
                im = ax.imshow(img, cmap="gray")
                ax.axis("off")

            if im is not None:
                cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
                fig.colorbar(im, cbar_ax)
            # fig.suptitle(f"MNIST weights {start+1}-{end}")
            plt.tight_layout(rect=[0, 0, 0.9, 1])

    elif dataset.lower() == "cifar10":
        for start in range(0, total_images, batch_size):
            end = min(start + batch_size, total_images)
            fig_rgb, axes_rgb = plt.subplots(a1, a2, figsize=(f1, f2))
            axes_rgb = axes_rgb.flatten()

            for i, ax in enumerate(axes_rgb):
                idx = start + i
                if idx >= end:
                    ax.axis("off")
                    continue
                w = xi[:, idx]
                vmin, vmax = w.min(), w.max()
                w_norm = (w - vmin) / (vmax - vmin) if vmax > vmin else w
                img_rgb = w_norm.reshape(3, 32, 32)
                img_rgb = np.transpose(img_rgb, (1, 2, 0))
                ax.imshow(img_rgb)
                ax.axis("off")

            # fig_rgb.suptitle(f"CIFAR-10 weights {start+1}-{end}")
            plt.tight_layout()

    else:
        raise ValueError("dataset must be 'mnist' or 'cifar10'")



# Графики ёмкости памяти

def log2_capacity_stats(mean_vals, std_vals):
    # Чтобы оценить разброс на шкале log2, умножаем его на производную логарифма.
    mean_vals_log = np.log2(mean_vals)
    std_vals_log = std_vals / (mean_vals * np.log(2))
    return mean_vals_log, std_vals_log


def plot_capacity_vs_nh(nn, perfect_recall, labels, colors, theory_label=None):
    """Error-bar plot of log2 capacity vs N_h (Figures 1a, 1b, 10)."""
    from matplotlib.ticker import MultipleLocator

    plt.figure()
    theory_label = theory_label or r"Theory: $\log_2(2^{N_h}) = N_h$"
    # Если сеть вернула все 2**N_h кодов, то log2 ёмкости равен N_h. Отсюда диагональ.
    plt.plot(nn, nn, "-", color="#BB5566", label=theory_label, linewidth=5)

    for k in range(perfect_recall.shape[-1]):
        # Нулевой индекс оставлен пустым. По оси 1 собраны повторы одного опыта.
        mean_vals = np.mean(perfect_recall[1:, :, k], axis=1)
        std_vals = np.std(perfect_recall[1:, :, k], axis=1)
        mean_log, std_log = log2_capacity_stats(mean_vals, std_vals)
        plt.errorbar(
            nn, mean_log, yerr=std_log, fmt="o", color=colors[k],
            label=labels[k], linewidth=3, capsize=5, markersize=15,
        )

    plt.xlabel("$N_h$", fontsize=30)
    plt.ylabel(r"$\log_2(\text{Capacity})$", fontsize=30)
    plt.xticks(ticks=nn, labels=nn, fontsize=18)
    plt.gca().yaxis.set_major_locator(MultipleLocator(1))
    plt.yticks(fontsize=18)
    plt.legend(fontsize=28)
    plt.tight_layout()


def plot_capacity_vs_param(x_vals, perfect_recall, xlabel, optimal_nh,
                           sim_label="Simulation", theory_label="Optimal Capacity"):
    """Line plot of log2 capacity vs a scalar parameter (Figures 6, 11)."""
    mean_vals = np.mean(perfect_recall, axis=0)
    std_vals = np.std(perfect_recall, axis=0)
    mean_log, std_log = log2_capacity_stats(mean_vals, std_vals)

    # Расстояния между точками одинаковы. Истинные значения параметра идут в подписи делений.
    nn = np.arange(0, len(x_vals))
    plt.figure()
    plt.plot(nn, np.ones_like(nn) * optimal_nh, "-", color="#BB5566",
             label=theory_label, linewidth=3)
    plt.errorbar(
        nn, mean_log, yerr=std_log, fmt="-o", linewidth=3, capsize=5,
        markersize=8, label=sim_label,
    )
    plt.xticks(nn, x_vals, fontsize=18)
    plt.ylabel(r"$\log_2(\text{Capacity})$", fontsize=30)
    plt.xlabel(xlabel, fontsize=30)
    plt.yticks(fontsize=18)
    plt.legend(fontsize=20)
    plt.tight_layout()
