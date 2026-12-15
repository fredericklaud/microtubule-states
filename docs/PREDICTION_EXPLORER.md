# Four-model Prediction Explorer

Adds a **Prediction Explorer** tab to the existing **ML Results** Streamlit page.
Does not alter training, simulation, model files, or saved experiment results.

## Installation

From the repository root, extract the ZIP so that the `scripts/`, `src/`, `tests/`,
and `docs/` directories merge into the existing project. Then run:

```bash
python scripts/apply_prediction_explorer.py
python -m ruff check \
  pages/02_ML_Results.py \
  src/microtubule_simulator/prediction_explorer.py \
  src/microtubule_simulator/prediction_explorer_ui.py \
  scripts/apply_prediction_explorer.py \
  tests/test_prediction_explorer.py
python -m pytest tests/test_prediction_explorer.py -q
python -m pytest -q
git diff --check
```

Launch Streamlit using the existing navigation entry point:

```bash
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8602
```

Open **ML Results → Prediction Explorer**.

## Usage

- Select within-regime (A→A or B→B) or cross-regime (A→B or B→A), if all four saved result files exist.
- Choose a held-out trajectory. Every row contains its recorded actual state and all four model predictions.
- Filter by the actual state, mismatches, inter-model disagreement, or errors from a particular model.
- Highlighted prediction cells are wrong relative to the simulator's held-out labels.
- Download the displayed table as CSV. A colored time-line shows actual and predicted states, plus disagreement points.

## Evaluation integrity

The loader requires identical `trajectory_id`, `time_min`, and actual-state values
for all four models. Inconsistent results raise a visible error rather than being
silently merged. The dashboard uses held-out saved predictions only and does not
make claims about biological ground truth outside the synthetic simulator.

**Model disagreement is not identical to an incorrect prediction:** all models may
agree on an incorrect state. The dedicated `All four wrong` filter catches that case.
