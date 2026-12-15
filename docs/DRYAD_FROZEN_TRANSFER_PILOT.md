# Dryad pilot: frozen synthetic-trained classifiers

**Scope:** Five preselected illustrative Dryad force-clamp tip-position traces, not a representative biological test cohort. This is exploratory inference, NOT validated real-data classification accuracy.

## Run

```bash
python scripts/run_dryad_frozen_pilot.py
python -m pytest tests/test_dryad_frozen_pilot.py -q
```

Inputs: sibling `../data_dyrad/doi_10_5061_dryad_6djh9w16v__v20240527` and locally stored models and scalers. Does not modify the external dataset or model checkpoints. Selects 1 pause-associated, 2 rescue-associated, and 2 catastrophe-associated filenames. Filenames and group metadata are *not* time-resolved reference labels.

Each native 200 Hz `sR` (nm) recording is reduced to 0.6-second completed-bin medians and converted to micrometers. The synthetic simulator features assume **absolute microtubule length**, but experimental `sR` is tip position. The default reconstruction `length_um_observed = 0.5 + (sR - sR_initial) / 1000` uses an **arbitrary assumed 0.5 µm starting length**; it is not an experimentally verified length. Accordingly, output may be strongly sensitive to this offset. Force is plotted/stored but not input to the original models. This is not an equivalence of the two measurement modalities.

For each frozen source regime (A and B), SVM/CNN/LSTM use the exact source training feature function, source-fit scaler, 16-step historical windows (for CNN/LSTM), and original model architectures. RF uses its own original rolling 5-sample feature extractor, no retraining or fitting. All are evaluated after the same 15-sample warm-up.

Output: `results/dryad_pilot/frozen_transfer/{frozen_predictions.csv,trace_inventory.csv,feature_shift.csv,pilot_manifest.json,figures/dryad_*.png}`.

`feature_shift.csv` flags how often source-standardized features are outside five training standard deviations. The four-model agreement columns show agreement, NOT correctness. No true labels or experimental F1/accuracy are calculated. If a model's exact input contract cannot be met, the script fails rather than silently inventing inputs.

Data source: https://doi.org/10.5061/dryad.6djh9w16v
