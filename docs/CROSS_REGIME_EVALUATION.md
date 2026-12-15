# Cross-regime microtubule-state evaluation

## Purpose

Evaluate the six **saved, frozen** SVM/CNN/LSTM classifiers on the opposite biological regime's **test** trajectories. This is not retraining, hyperparameter selection, or experimental-data validation.

| Direction | Load model and fitted scaler from | Evaluate on |
|---|---|---|
| A → B | `results/microtubule_ml/regime_A/<model>/` | `datasets/literature_guided_200/regime_B/test.csv` |
| B → A | `results/microtubule_ml/regime_B/<model>/` | `datasets/literature_guided_200/regime_A/test.csv` |

A is moderate rescue (0.5/min); B is high rescue (2.64/min). Both use aligned trajectory-level train/validation/test ID assignments, with 140/30/30 trajectories per regime. The evaluator explicitly rejects source-train/validation versus target-test overlap.

## Run

From the repository root with your existing `deeplearning-env`:

```bash
python -m pytest tests/test_cross_regime.py -q
python -m ruff check scripts/evaluate_cross_regime.py pages/03_Cross_Regime.py tests/test_cross_regime.py
python scripts/evaluate_cross_regime.py --source both --model all
```

The six evaluations write **new, separate files**:

```text
results/microtubule_ml/cross_regime/A_to_B/{svm,cnn,lstm}/metrics.json
results/microtubule_ml/cross_regime/A_to_B/{svm,cnn,lstm}/test_predictions.csv
results/microtubule_ml/cross_regime/B_to_A/{svm,cnn,lstm}/metrics.json
results/microtubule_ml/cross_regime/B_to_A/{svm,cnn,lstm}/test_predictions.csv
```

Existing training histories, models, scalers, and within-regime results are not modified. Existing cross-evaluation outputs cannot be replaced without explicit `--overwrite`.

Open `python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8601`, then select **Cross Regime** in the sidebar. The extra page is read-only and does not require a new training run.

## Evaluation safeguards

- Rechecks all source and target split CSV SHA-256 hashes against their manifests.
- Confirms that the saved source model was trained on the exact source dataset and uses the expected five feature definitions, class order, and temporal-window length.
- Loads the **source** `scaler.joblib` and `model.joblib` or `model.pt` unchanged. It never fits a target scaler.
- Uses the original causal observed-length features, endpoint masks, and 16-observation temporal windows from the training pipeline.
- Uses **only target test labels** to calculate metrics *after* prediction. No target validation data is used for tuning.
- Stores confusion matrices, macro-F1, accuracy, per-state metrics, predicted rows, and model/scaler/dataset provenance.

**Interpretation:** A→B is not directly equivalent to B→A because the source training distributions differ. Compare each transfer with the corresponding source within-regime baseline and inspect paused-state recall. Since these are synthetic trajectories, domain-transfer performance does not establish real-world generalization.

## Next steps after recording cross-regime results

1. **Sensitivity:** one alternative CNN and LSTM learning rate (`0.0005` versus `0.001`) with the same 16-step window and batch size; select only by validation macro-F1, not test outcomes. Keep these exploratory runs in separate output directories.
2. **Stability:** repeat each neural baseline with two additional random seeds (e.g., 603 and 604), then report mean and spread of validation macro-F1. Only after freezing configurations, perform final held-out evaluation; don't use these test metrics for selection.
3. **Random Forest:** integrate collaborator's metrics and confirm the feature contract and exact trajectory split IDs before comparing.
4. **Final deliverables:** comparative figures, per-trajectory uncertainty analysis, scientific interpretation, and optional small Dryad experimental pilot with explicitly annotated ground truth.
