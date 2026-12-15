# Final four-model analysis — instructions

**Goal:** Produce publication-ready macro-F1 comparisons and trajectory-level confidence intervals from **existing saved predictions**. No retraining and no changes to model checkpoints, datasets, or existing Streamlit pages.

From the repository root:

```bash
python -m pytest tests/test_final_analysis.py -q
python -m ruff check scripts/analyze_microtubule_models.py tests/test_final_analysis.py
python scripts/analyze_microtubule_models.py --replicates 2000 --seed 602
```

**Inputs:** The six standard SVM/CNN/LSTM within-regime runs, six neural/SVM cross-regime runs, and the RF results created by `scripts/run_rf_two_regimes.py` for A→A, B→B, A→B, and B→A.

The analysis refuses to proceed if:

- A model's predicted trajectory IDs, timestamps, or true states differ from the other models on the same target test set;
- Predicted observation counts differ from the fixed held-out manifest splits (15 excluded initial observations per test trajectory);
- Saved confusion matrices or macro-F1/accuracy disagree with the prediction files.

**Outputs:** `results/microtubule_analysis/` contains `uncertainty_metrics.csv`, `paired_differences.csv`, `scientific_summary.md`, `analysis_manifest.json`, and two figures in PNG and PDF (`figures/within_regime_macro_f1` and `figures/cross_regime_macro_f1`).

**Uncertainty method:** 2,000 percentile bootstrap resamples of 30 complete test trajectories per condition, **paired across models**. Adjacent time points are not treated as independent. Recomputed macro-F1 is based on the sum of confusion matrices for each trajectory sample. The confidence intervals describe synthetic held-out trajectory variation; they do not measure experimental generalization, training seed variation, or systematic simulator bias.

For your final report, keep RF/SVM's engineered current features distinct from CNN/LSTM's 16-point temporal windows. Treat model-difference intervals as exploratory (no multiple-comparisons adjustment). The Dryad data pilot is a separate optional external validation stage.
