# Random Forest handoff — two microtubule regimes

**Task:** Run the existing Random Forest state classifier **twice, independently**, using identical features and evaluation procedures. These are **synthetic, literature-informed** trajectories labeled `growing`, `paused`, `shortening`.

| Run | Rescue rate | Trajectories | Observations | Dataset folder |
|---|---:|---:|---:|---|
| **A — moderate** | **0.50/min** | 200 | 56,436 | `datasets/literature_guided_200/regime_A/` |
| **B — high** | **2.64/min** | 200 | 77,515 | `datasets/literature_guided_200/regime_B/` |

## Data and splits

Each folder contains `trajectories.csv` (complete dataset) and `manifest.json`. Generate the **exact original splits** once from the repository root:

```bash
python scripts/materialize_literature_splits.py
```

This creates **`train.csv`, `validation.csv`, `test.csv`** in each regime folder: **140 / 30 / 30 trajectories**. The script uses the manifest's trajectory IDs and verifies each output against the manifest SHA-256. **Do not randomly split rows** or combine the two regimes for these baseline runs. Actual trajectory seeds are 1000–1199; split seed is 602.

## Required runs and reporting

1. **Run A:** Train on A `train.csv`, tune on A `validation.csv`, evaluate once on A `test.csv`.
2. **Run B:** Repeat independently with B `train.csv`, `validation.csv`, and `test.csv`.
3. Predict `state` from **`length_um_observed` and past-to-present velocity/rolling features**, computed separately within each trajectory. Exclude `event`, `state` (except as target), `length_um_clean`, cap/GTP variables, simulator rates and `seed` from features. Fit feature transforms only on training data.
4. Report **accuracy, macro-F1, per-class precision/recall/F1, confusion matrix**, RF hyperparameters, feature names and code commit **separately** for A and B. Suggested output folders: `results/random_forest/regime_A/` and `results/random_forest/regime_B/`.

**Reproducibility:** Preserve the original complete CSVs/manifests. The manifest's `simulator_config_base.seed = 42` is a template default; the actual batch seed is `base_seed = 1000`. Cross-regime tests may follow later, but must retain the shared trajectory split assignments to prevent leakage.
