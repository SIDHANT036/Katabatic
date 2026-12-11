# CopyFloor baseline

CopyFloor is a **reference baseline**, not a benchmarked model. It is not in the model registry and is not one of the 22 models in the benchmark grid (22 models × 5 datasets = 110 results), so it does not appear in the coverage table or the leaderboard.

## Overview

The "synthetic" rows are copies of rows from the training data. It marks the extreme case any real generator should stay away from:

- Fidelity and utility look close to perfect, because the data is real.
- Privacy is the worst possible, because the distance to the closest real record is 0.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `random_state` | `42` | Seed for choosing which training rows to copy. `sample(n, seed=...)` can override it per call. |

There are no training steps, epochs or other settings. `train()` reads `train_full.csv` (or `x_train.csv` and `y_train.csv`) from the data folder, keeps the rows, and writes `x_synth.csv` and `y_synth.csv`.

## Usage

```python
from katabatic.baselines.copyfloor import CopyFloorModel

model = CopyFloorModel(random_state=42)
model.train(data_dir, synthetic_dir=out_dir)
synthetic = model.sample(1000, seed=42)
```

Run scripts for the five datasets are in [benchmarks/baselines/copyfloor/](../../../benchmarks/baselines/copyfloor/). They use the same preprocessing, split and evaluation as the model benchmark scripts:

```
poetry run python benchmarks/baselines/copyfloor/run_copyfloor_car.py
```

## Evaluation

Run the script for each dataset and read its six-dimension report. Expect high fidelity and utility and the lowest privacy score of any entry. Use these numbers as the privacy floor when reading model results.

## References

This baseline is original to Katabatic and is not based on a research paper.
