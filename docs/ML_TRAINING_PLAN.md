# SVM, CNN & LSTM training: one-week plan

**Goal.** Predict `growing`, `paused`, `shortening` from *observed length only* on two fixed synthetic literature-informed regimes. **Do not alter simulator or CSV/manifest files.** RF is handled separately by the collaborator.

## Protocol

- Use each regime's existing `train.csv`, `validation.csv`, `test.csv` (140/30/30 **entire trajectories**). Train **separately** on A (0.50/min rescue) and B (2.64/min). No row-level random split; no dataset mixing for baseline runs.
- All three models use five causally derived features: observed length, backward-difference velocity, previous velocity, trailing 5-point mean velocity and trailing 5-point velocity standard deviation. No cap, GTP, clean length, event, seed or `state` as model input. Standardization is fitted on **training rows only**.
- CNN/LSTM use the **last 16 observed time points** (0.15 min between the first and last sample at dt=0.01); predict state at the **final** point. Windows do not cross trajectories. To make test sets comparable, SVM skips the first 15 rows per trajectory too.
- Tune SVM C only using validation macro-F1, no test peeking. Neural training uses 12 epochs maximum, validation macro-F1 selection and early stopping after four non-improving epochs. Run the test set once per finalized model. Save metrics, per-state precision/recall/F1, confusion matrices, training history, test predictions, dataset hash and commit SHA.
- Results use `results/microtubule_ml/regime_{A|B}/{svm|cnn|lstm}/`. Keep model weights out of Git unless explicitly needed; commit small `metrics.json`, `history.csv`, `test_predictions.csv` selectively, not necessarily `.pt`/`.joblib`.

## Commands (from repository root)

```bash
python -m pip install numpy pandas scikit-learn joblib torch plotly streamlit
python scripts/train_microtubule_models.py --model svm --regime both
python scripts/train_microtubule_models.py --model cnn --regime both --epochs 12
python scripts/train_microtubule_models.py --model lstm --regime both --epochs 12
python -m streamlit run streamlit_app.py
```

Open **ML Results** from Streamlit's multipage sidebar. It reads saved run artifacts; training occurs in the terminal, never automatically in the UI.

## Scope / schedule

- **Day 1:** SVM A/B and results page; inspect per-state F1/confusion.
- **Days 2–3:** CNN A/B; confirm sensible learning curves.
- **Days 4–5:** LSTM A/B; tune only if needed with validation data.
- **Days 6–7:** comparison, report, slides; optional cross-regime evaluation only if time allows.

**Important limitation:** these are *synthetic simulator labels*. High scores can reflect simulator-specific velocity patterns rather than generalization to experimental microscopy data. Don't claim experimental performance.
