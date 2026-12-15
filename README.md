# Machine Learning Identification of Microtubule Dynamic States

🌐 **[Launch the Live Microtubule Dynamics Lab Dashboard](https://microtubule-dynamics-lab.streamlit.app)**

Explore the interactive trajectory simulator, machine-learning results,
cross-regime evaluation, statistical analysis, transition detection,
and experimental Dryad findings.


**From literature-informed simulation to machine-learning classification and exploratory experimental transfer.**

This project investigates whether machine-learning models can identify when a microtubule is **growing**, **paused**, or **shortening** from noisy time-series measurements. We developed a reproducible stochastic simulator, evaluated four classifiers (SVM, Random Forest, 1D CNN, and LSTM), studied errors at state transitions, and tested frozen models on selected experimental recordings. A six-page Streamlit dashboard makes the methods and results explorable.

> **Main finding:** CNN and LSTM achieved approximately **0.97 macro-F1** on held-out synthetic trajectories. However, exploratory transfer to experimental Dryad recordings produced overwhelmingly *paused* predictions. Strong synthetic performance does **not** establish experimental classification accuracy.

## Biological motivation

Microtubules are polymers of α/β-tubulin dimers whose dynamic ends can switch among three observable behaviors:

- **Growing:** length increases as tubulin is incorporated.
- **Paused:** little net change in length is observed.
- **Shortening:** length decreases, often rapidly.

The transitions are biologically important: **catastrophe** refers to a switch toward shortening, and **rescue** refers to recovery from shortening to growth. Reliable state identification can support measurements of growth and shortening rates, pause durations, and transition frequencies.

## Research question and approach

**Can classical and sequence-based machine-learning models distinguish three microtubule dynamic states, detect changes between them, and generalize beyond their training conditions?**

Our workflow has four stages:

1. **Simulate:** Generate noisy, labeled trajectories with growth, pause, catastrophe, rescue, and stochastic variability.
2. **Classify:** Train and compare SVM, Random Forest (RF), 1D CNN, and LSTM models.
3. **Validate:** Evaluate on unseen trajectories and across two simulation regimes, including transition-event metrics and uncertainty estimates.
4. **Explore experimental transfer:** Apply frozen synthetic-data models to selected published recordings without retraining and examine prediction behavior and feature mismatch.

### Data and leakage prevention

We generated **200 trajectories per regime** with independent identifiers and seeds:

| Dataset | Rescue-rate setting | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Regime A | 0.50 min⁻¹ | 140 | 30 | 30 |
| Regime B | 2.64 min⁻¹ | 140 | 30 | 30 |

Splits are made **by complete trajectory**, never by randomly shuffling individual time points. Models use observable trajectory-derived information rather than hidden simulator variables or ground-truth states. The CNN and LSTM use 16-observation temporal windows; SVM and RF use engineered, causally constructed temporal features. Consequently, differences between model families cannot be attributed solely to architecture.

## Models compared

| Model | Why it was included |
|---|---|
| **Support Vector Machine (SVM)** | Classical discriminative baseline using engineered length/velocity features. |
| **Random Forest (RF)** | Nonlinear tree-based baseline with interpretable feature-importance summaries. |
| **1D Convolutional Neural Network (CNN)** | Learns local patterns in short measurement sequences. |
| **Long Short-Term Memory network (LSTM)** | Uses sequential context to model evolving movement patterns. |

## Evaluation and main findings

**Macro-F1** is the primary state-classification metric: it gives the growing, paused, and shortening classes equal weight, even when their observation counts differ. We also report per-state precision/recall/F1, confusion matrices, balanced accuracy, and Matthews correlation coefficient (MCC).

### State classification: held-out test macro-F1

| Model | Within A | Within B | Train A → Test B | Train B → Test A |
|---|---:|---:|---:|---:|
| SVM | 0.9240 | 0.8671 | 0.9042 | 0.8782 |
| RF | 0.9581 | 0.9437 | 0.9391 | 0.9584 |
| CNN | **0.9741** | **0.9689** | **0.9652** | **0.9739** |
| LSTM | 0.9722 | 0.9684 | 0.9625 | 0.9727 |

The CNN and LSTM generally performed best on synthetic states. Their classification scores were close: **paired 95% confidence intervals did not establish a clear CNN-versus-LSTM difference** in the evaluated comparisons.

### Detecting transitions is harder

A model can label most time points correctly and still miss the precise moment a microtubule changes state. We therefore evaluated **event-level precision, recall, and F1**, matching predicted transitions to reference events within a tolerance of **±2 observations**.

| Model | Event F1: within A | Event F1: within B |
|---|---:|---:|
| SVM | 0.2324 | 0.1840 |
| RF | 0.3905 | 0.3721 |
| CNN | 0.6524 | 0.6875 |
| LSTM | **0.7039** | **0.6969** |

LSTM had the highest observed event F1 across the tested conditions, although these values alone do not establish a statistically significant advantage over CNN.

### Statistical reliability

We used **trajectory-cluster bootstrap resampling with 2,000 repetitions** to obtain 95% confidence intervals and conduct paired model comparisons. Resampling whole trajectories preserves the dependence among observations from the same simulated microtubule.

## Experimental Dryad pilot: an important limitation

We explored synthetic-to-experimental transfer using **five selected recordings** from [Dryad DOI: 10.5061/dryad.6djh9w16v](https://doi.org/10.5061/dryad.6djh9w16v). These recordings contain microtubule-tip displacement, time, and force measurements. They are not directly interchangeable with absolute microtubule-length trajectories, and the analyzed CSVs did not provide verified growing/paused/shortening labels at every observation.

Eight frozen models (four model types trained separately on regimes A and B) were applied without retraining. Across those predictions:

- Approximately **99.66–99.91%** of predictions were **paused**, depending on model and regime.
- Agreement among the four models within a regime was approximately **99.7%**, largely because their predictions collapsed to the same state.
- The experimental and synthetic feature distributions differed substantially. For example, the median rolling velocity standard deviation in the experimental pilot was approximately **0.257 µm/min**, versus **6.31–6.42 µm/min** in the synthetic training data.

**High agreement is not high accuracy.** Without verified time-point ground truth, we cannot calculate experimental classification accuracy or claim successful biological validation. The pilot illustrates the need for measurement-compatible preprocessing, domain adaptation, and labeled experimental evaluation.

The original large experimental files and trained-model binaries are **not** required to browse the saved dashboard results and are not intended for the cloud demo deployment.

## Explore the Streamlit dashboard

Launch the app from the project root:

```bash
# Python 3.12 recommended; activate your preferred virtual/Conda environment first.
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8602
```

Open <http://127.0.0.1:8602> in your browser. **Use `app.py` as the entry point** to get the complete navigation interface.

The dashboard contains six pages:

1. **Trajectory Simulator** — generate and inspect trajectories, states, and dataset summaries.
2. **ML Results** — compare classifier metrics and explore time-aligned predictions.
3. **Cross-Regime Evaluation** — assess A → B and B → A generalization.
4. **Scientific Analysis** — inspect aggregate metrics and uncertainty estimates.
5. **Transition Insights** — analyze performance near state changes and event detection.
6. **Experimental Data (Dryad)** — view experimental traces, frozen predictions, and feature-shift diagnostics.

### Cloud deployment

The dashboard is prepared for **Streamlit Community Cloud** as a visualization of precomputed results:

- **Repository:** `fredericklaud/microtubule-states`
- **Branch:** `main`
- **Application file:** `app.py`
- **Python:** `3.12`
- **Dependencies:** `requirements.txt`

Deploy from [share.streamlit.io](https://share.streamlit.io/). Cloud hosting does not require uploading the full Dryad source dataset or performing new PyTorch training. **A deployment URL will be added here after the app is published.**

## Repository guide

| Location | Purpose |
|---|---|
| `app.py` | Main Streamlit entry point and navigation |
| `pages/` | Dashboard analysis and visualization pages |
| `src/microtubule_simulator/` | Simulation, prediction, and visualization code |
| `scripts/train_microtubule_models.py` | SVM/CNN/LSTM training workflow |
| `scripts/evaluate_cross_regime.py` | Cross-regime evaluation |
| `scripts/analyze_microtubule_models.py` | Comparative scientific analysis |
| `scripts/run_dryad_frozen_pilot.py` | Frozen-model experimental inference |
| `scripts/compare_dryad_features.py` | Synthetic/experimental feature comparison |
| `datasets/` | Versioned synthetic data and split manifests |
| `results/` | Saved evaluation metrics, predictions, and figures |
| `tests/` | Automated validation and regression tests |
| `docs/` | Experiment details, analysis, and technical documentation |

To run code-quality and unit checks, install the development tools and execute:

```bash
python -m pip install -e '.[dev]' ruff
python -m ruff check .
python -m pytest -q
```

Re-running training or generating new experimental predictions may require additional packages (including PyTorch), model weights, and locally available data; the cloud dependency set is designed for **displaying saved results**, not for retraining models.

## Scope and scientific limitations

- The simulated regimes are **literature-informed**, not a validated substitute for real cellular dynamics.
- Temporal windows and engineered features differ by model family; performance gaps are not a controlled architecture-only comparison.
- The experimental pilot involved five selected recordings and **cannot establish real-data classification accuracy**.
- A comprehensive HMM comparison, formal velocity-threshold benchmark, and systematic noise/missing-frame robustness sweeps were envisioned in the original proposal but **are not included as completed final-study results**.

Future work includes experimental annotation, measurement alignment and calibration, testing on more varied experimental sources, and improving synthetic-to-real adaptation.

## Scientific references and data

1. F. L. Amoah-Darko Jr. and D. White, “Modeling microtubule dynamic instability: Microtubule growth, shortening and pause,” *Journal of Theoretical Biology*, vol. 553, article 111257, 2022. [doi:10.1016/j.jtbi.2022.111257](https://doi.org/10.1016/j.jtbi.2022.111257).
2. Experimental dataset: [Dryad, doi:10.5061/dryad.6djh9w16v](https://doi.org/10.5061/dryad.6djh9w16v). Consult the dataset record for its accompanying publication and reuse conditions.

**Project:** CSC 534 — AI Identification of Microtubule Dynamic States  
**Contributors:** Frederick Laud Amoah-Darko Jr. and Nii Bonney Opai-Tetteh
