# Targeted classification and transition diagnostics

These are **secondary, exploratory** evaluations using the saved held-out predictions. They do not train, tune or load models. The existing `scripts/analyze_microtubule_models.py` implementation is reused for strict test-row alignment and saved-metric verification.

Run from the project root:

```bash
python -m pytest tests/test_transition_dynamics.py -q
python -m ruff check scripts/analyze_transition_dynamics.py pages/05_Transition_Insights.py tests/test_transition_dynamics.py
python scripts/analyze_transition_dynamics.py --replicates 2000 --seed 602
```

Outputs land under `results/microtubule_analysis/enhancements/` and appear on the **Transition Insights** Streamlit page (refresh port 8602).

## 1. Balanced accuracy and MCC

Balanced accuracy is mean recall among classes present in the reference observations; for the four global conditions all three classes are present. MCC is the multiclass Matthews correlation coefficient. The 95% percentile intervals resample all 30 held-out trajectories with replacement, with shared draws for all four models per condition. No retraining and no test-selected hyperparameters.

Files: `classification_additions.csv` and `figures/balanced_accuracy.{png,pdf}`, `figures/mcc.{png,pdf}`.

## 2. Per-trajectory and transition-neighborhood errors

Performance is calculated for each individual trajectory, not only the pooled observations. Balanced accuracy on a trajectory uses **only classes truly present on that trajectory**; this is intentionally different from the pooled three-class metric. `trajectory_metrics.csv` includes per-trajectory accuracy, balanced accuracy, MCC, the number of reference transitions, and number/error rate of observations near or far from transitions.

A reference transition occurs where the ground-truth state label differs from the preceding retained sample. An observation is **near** if its index is within ±3 retained observations of any reference transition (overlaps counted once). `transition_neighborhoods.csv` aggregates near/far observations and errors across trajectories, rather than unweighted averaging individual rates. A missing near region is NA, not zero. See `figures/transition_error_gap.{png,pdf}`.

## 3. Event detection

An event is a **change between two successive retained state labels**, not a verified experimental event. Exact event labels are growing→paused, growing→shortening, paused→growing, paused→shortening, shortening→growing, and shortening→paused. Reported `all_exact` matches require the **same source and destination state** and a one-to-one nearest match within ±2 retained sample indices. `any_change` ignores transition type; `catastrophe` groups growing/paused→shortening; `rescue` is shortening→growing. Matched delays are reported in seconds (signed and absolute). TP, FP, FN; precision, recall, and F1 are saved by event type in `transition_events.csv`. Counts for `all_exact`, `catastrophe`, and `rescue` are additionally available by trajectory in `event_by_trajectory.csv`. See `figures/event_f1.{png,pdf}`.

**Important limitations:**

- First retained observation is left-censored and cannot be identified as an event. The models' first 15 observation positions were removed before testing; changes across this boundary are unknowable from saved predictions.
- Event tolerance is **±2 samples, not ±2 minutes**. For the nominal simulator interval of 0.01 minute it corresponds to ~1.2 seconds; use timestamps for matched delay in seconds.
- False predicted state flicker can create many predicted events. High pointwise macro-F1 does **not** guarantee accurate event detection.
- Rescue may be rare or absent. If no true events occur in a category, recall and its F1 can be undefined: we write NA (CSV missing value), not a fabricated 100% or 0% score.
- The two regimes differ principally in simulated rescue dynamics, not independent biological experiments. No claim of experimental generalization or direct catastrophe/rescue event annotation validation is made.
- CIs on balanced accuracy and MCC only reflect trajectory sampling variability. The transition and error diagnostics are descriptive; no new significance or causal claims should be made from the plotted differences. The thresholds were fixed for exploratory analysis, not chosen using held-out event scores.

All output metrics use **identical observations across models** per target regime, verified against the already saved test predictions and metrics.
