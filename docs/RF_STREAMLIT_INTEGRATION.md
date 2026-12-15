# Random Forest integration in Streamlit

This update displays the existing two-regime RF experiments alongside SVM, CNN and LSTM without retraining or changing saved metrics. It preserves the collaborator's pooled RF experiment separately.

Run `python scripts/apply_rf_streamlit.py` from the repository root after extracting the package. Refresh Streamlit. The ML Results page will display RF for A and B; the Cross Regime page will display RF for A→B and B→A.

Source files:
- RF within-regime: `results/rf_two_regimes/regime_{A,B}/metrics.json`
- RF transfer: `results/rf_two_regimes/transfer_{A_to_B,B_to_A}/metrics.json`
- Existing SVM/CNN/LSTM: `results/microtubule_ml/`

RF metrics lack persisted validation scores, training times, training history and dataset/model hashes. These are displayed as unavailable rather than estimated. RF reports its five causal engineered features and the 15 excluded initial observations per trajectory. The RF `test_predictions.csv` uses `state` for ground truth, while the neural pipeline uses `true_state`; both are handled.

The RF experiments were evaluated on the same final time points, but feature representations differ across models. The pooled RF result is not included in the two-regime comparison.
