# A Biologically Plausible Dense Associative Memory with Exponential Capacity

*Mohadeseh Shafiei Kafraj, Dmitry Krotov, Peter E. Latham* — ICLR 2026
[[arXiv PDF]](https://arxiv.org/pdf/2601.00984)

## Summary

<p align="center">
  <img src="assets/summary.png" alt="Model overview: threshold nonlinearity yields exponential capacity in the number of hidden units" width="720"/>
</p>

We introduce a Dense Associative Memory (DenseAM) network that stores memories as stable
fixed points of its dynamics. Prior biologically plausible DenseAM models (Krotov & Hopfield,
2021) used effectively winner-take-all dynamics in the hidden layer, so each hidden neuron
encoded a single memory and capacity was at most equal to the number of hidden units. By
replacing this with a **threshold nonlinearity**, with an optimal threshold that can be derived
theoretically, our hidden neurons form **distributed representations**: they encode components
shared across many memories, and patterns are recalled as combinations of hidden units. This
yields capacity **exponential in the number of hidden units** (given enough visible units),
stores correlated memories compositionally, and produces a low-dimensional hidden code that
stays class-discriminative for efficient decoding — all using standard synaptic interactions.

## Setup

```bash
pip install -r requirements.txt
```

## Repository layout

```
scripts/   # runnable scripts, one per figure / table
lib/       # shared code: models, dynamics, capacity, training, data, plotting
assets/    # images for the README
outputs/   # saved arrays and figures (gitignored)
data/      # downloaded datasets (gitignored)
```

## Running an experiment

From the repository root:

```bash
python scripts/figure_01a_capacity_thresholds.py
```

Some scripts use **reduced** settings for fast local runs. Increase these to reproduce full
results; a GPU is recommended.

## Citation

```bibtex
@inproceedings{shafieikafraj2026biologically,
  title={A Biologically Plausible Dense Associative Memory with Exponential Capacity},
  author={Shafiei Kafraj, Mohadeseh and Krotov, Dmitry and Latham, Peter E.},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```
