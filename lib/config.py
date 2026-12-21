"""
Paths, seeds, and I/O flags for all figure scripts.
Paper: https://arxiv.org/pdf/2601.00984
"""

from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

# Массивы, файлы с графиками и показ на экране включаются отдельно.
# Скрипты с MNIST и CIFAR-10 читают записанные массивы в ходе того же запуска.
SAVE_ARRAYS = True
SAVE_FIGURES = True
SHOW_FIGURES = True

SEED = 42 # this may not be the seed used in the paper, but the qualitative results should be the same.

ARXIV_PDF_URL = "https://arxiv.org/pdf/2601.00984"
PAPER_TITLE = (
    "A Biologically Plausible Dense Associative Memory with Exponential Capacity"
)
PAPER_AUTHORS = "Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026"


def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    # Начальные веса в опытах на ёмкость задаёт NumPy, а шум к подсказкам добавляет PyTorch.
    # Для повторного запуска задаём начальное состояние обоих генераторов.
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def output_path(name: str) -> Path:
    return OUTPUT_DIR / name


def save_array(arr, name: str):
    """Save a NumPy array under outputs/ (respects SAVE_ARRAYS)."""
    if not SAVE_ARRAYS:
        return
    ensure_dirs()
    allow_pickle = "Patterns" in name or "patterns" in name
    np.save(output_path(name), arr, allow_pickle=allow_pickle)


def load_array(name: str):
    """Load a NumPy array from outputs/, falling back to repo root if needed."""
    path = output_path(name)
    allow_pickle = "Patterns" in name or "patterns" in name or "labels" in name
    if path.exists():
        return np.load(path, allow_pickle=allow_pickle)
    # Раньше массивы складывали прямо в корень проекта. Проверяем и там.
    legacy = REPO_ROOT / name
    if legacy.exists():
        return np.load(legacy, allow_pickle=allow_pickle)
    return np.load(path, allow_pickle=allow_pickle)


def finish_figure(name: str | None = None):
    """Save and/or show the current matplotlib figure (PNG only)."""

    if SAVE_FIGURES and name:
        ensure_dirs()
        plt.savefig(FIGURE_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close()


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
