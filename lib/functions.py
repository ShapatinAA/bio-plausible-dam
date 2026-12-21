"""
Public API for paper reproduction scripts.
Paper: A Biologically Plausible Dense Associative Memory with Exponential Capacity
       (Mohadeseh Shafiei Kafraj, Dmitry Krotov, and Peter Latham, ICLR 2026)
Link: https://arxiv.org/pdf/2601.00984
"""

# Скрипты обращаются к моделям через functions. Подсчёт ёмкости лежит
# в capacity, шаги восстановления образа — в dynamics, подбор весов — в training.
from lib.capacity import (
    CapacityExperiment,
    CapacityExperimentNoise,
    CapacityExperimentRatio,
    CapacityExperimentSigmoid,
    CapacityExperimentTauRatio,
    CapacityExperimentThreshold,
    DENSE_AM_CAPACITY,
    DENSE_AM_CAPACITY_TAU,
    DENSE_AM_NOISE,
    DENSE_AM_SIGMOID,
    log2_capacity_stats,
)
from lib.data import create_memories
from lib.dynamics import Assym_DENSE_AM, DENSE_AM, device
from lib.mhn import MHN, TABLE4_MODELS
from lib.training import (
    asymmetric_optimize_weights_sigmoid,
    optimize_weights_sigmoid,
)

__all__ = [
    "device",
    "DENSE_AM",
    "Assym_DENSE_AM",
    "optimize_weights_sigmoid",
    "asymmetric_optimize_weights_sigmoid",
    "create_memories",
    "log2_capacity_stats",
    "DENSE_AM_CAPACITY",
    "DENSE_AM_CAPACITY_TAU",
    "DENSE_AM_NOISE",
    "DENSE_AM_SIGMOID",
    "CapacityExperiment",
    "CapacityExperimentThreshold",
    "CapacityExperimentNoise",
    "CapacityExperimentRatio",
    "CapacityExperimentSigmoid",
    "CapacityExperimentTauRatio",
    "TABLE4_MODELS",
    "MHN",
]
