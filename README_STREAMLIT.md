# Microtubule Dynamics Lab — Streamlit prototype (v0.3)

This add-on provides an interactive interface for the **existing** three-state
microtubule simulator in the `fredericklaud/microtubule-states` project.
It does not reimplement the simulator's physical model or edit notebooks.

Version 0.2 adds **adjustable train/validation/test percentages**. The
three values must be positive and total exactly 100%. The default is 70/15/15.
Version 0.2.1 replaces deprecated Streamlit `use_container_width=True` calls
with `width="stretch"` in charts and tables. No simulation or splitting logic
is changed.
Version 0.3 adds a Plotly comparison figure for **any selection of generated
trajectories**. It displays 15 by default; navigate pages of 10, 15, or 20,
select individual IDs, or overlay every trajectory. This does not alter
simulation, dataset splitting, or exported CSV/JSON artifacts.

## Integration

Copy the following files into the **root** of the checked-out
`feature/microtubule-simulator` repository:

```
microtubule-states/
├── streamlit_app.py                   # copy from this package
├── microtubule_dataset_utils.py      # copy from this package
├── microtubule_trajectory_plots.py   # copy from this package
├── tests/
│   ├── test_dataset_utils.py         # optional, new tests
│   └── test_trajectory_plots.py      # optional, new tests
└── src/
    └── microtubule_simulator/
        ├── config.py                 # existing, do not overwrite
        └── simulator.py              # existing, do not overwrite
```

The prototype targets the simulator API recorded in the November 9 project
work:

```python
from microtubule_simulator.config import SimulatorConfig
from microtubule_simulator.simulator import simulate_trajectory

df = simulate_trajectory(config=SimulatorConfig(), trajectory_id="mt_0000")
```

The expected DataFrame columns are `trajectory_id`, `time_min`,
`length_um_clean`, `length_um_observed`, `state`, `event`, and `seed` (plus
any other simulator-supplied scientific columns). Supported states are
`growing`, `paused`, and `shortening`.

## Install and run

From the repository root in the project's Python environment:

```bash
python -m pip install -e .
python -m pip install 'streamlit>=1.51' 'plotly>=5.20'
streamlit run streamlit_app.py
```

The app opens locally in a web browser. It contains:

1. **Single trajectory:** simulation controls, Plotly length curve, state
   timeline, event table, summary counts, CSV download.
2. **Batch data & splits:** independently seeded simulations, aggregate state
   balance, overlaid multi-trajectory Plotly comparison, per-trajectory
   summaries, deterministic configurable group splitting,
   downloadable train/validation/test CSVs, full dataset CSV, and a JSON
   experiment manifest with seed/configuration and SHA-256 checksums.

### Comparing multiple trajectories

After generating a batch, locate **Compare generated trajectories** in
the batch results. The comparison is initially populated with the first
15 trajectory IDs. Select a page size of 10, 15, or 20, change the page
number, and click **Show this page** to replace the current selection with
that group. Use **Trajectories to overlay** to add or remove individual IDs,
**Select all** to overlay the whole generated batch, or **Clear selection**.

Choose between **Observed length**, **True simulated length**, and **Both**
(observed solid, simulated true dotted in the same color). The shared axes
represent time in minutes and length in μm; a trajectory ending early stops
at its own final recorded time. Large overlays remain available but may be
visually dense or slower to render. Use zoom, legend toggling, and paging
to inspect them. All plotting reads the saved in-memory batch; it does not
regenerate trajectories or change split membership.

The app limits the requested batch to an estimated 600,000 samples so an
accidental huge interactive run is less likely. It leaves current scientific
source code and notebook outputs untouched.

## Scientific notes

- Seed assignment: trajectory `mt_00000` uses the chosen base seed, `mt_00001`
  uses base seed + 1, and so on.
- Splitting: shuffle **whole trajectory IDs** with a separate split seed; do
  not randomly split time-point rows. Change training, validation, and testing
  percentages in the UI (positive integers totaling 100%). The proportions
  target trajectory counts, not row counts. Integer rounding may change the
  realized percentages, especially for very small batches. Every split
  retains at least one complete trajectory.
- State proportions use observation counts. Short early-depolymerizing
  trajectories therefore contribute fewer samples. These are not averages
  across trajectories.
- The manifest documents trajectory memberships and hashes of the exact CSV
  exports. Keep the manifest alongside the CSV files when reporting results.
- Data are **synthetic simulator labels**, not automatically validated
  experimental ground truth. Evaluate ML generalization to different simulator
  seeds and parameters, and discuss synthetic-to-real limitations.
- Current app results stay in Streamlit session state. Downloads are explicit;
  no datasets are automatically written inside the repository.

## Verification

From the repository root:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

Then launch the app and verify a single run with seed 42, followed by a small
batch (10 trajectories). Compare the single-run result with the original
notebook's expected 364 samples / 3.63 min where simulator settings match
(the notebook used pause rate 0.5/min, not the SimulatorConfig default 0.1/min).
Check that 70/15/15 produces 7/1/2 trajectories for a 10-trajectory batch;
try a different valid ratio and confirm its realized split and manifest.
Then generate 20 trajectories and verify the comparison initially shows 15
curves, shows the final 5 on page 2, and shows all 20 after **Select all**.
Changing the plot selection should not change split counts or downloaded bytes.

This package has been checked with independent mock-simulator tests. The
Streamlit-to-simulator integration must be verified against the actual local
repository because that source tree was not mounted in the creation workspace.
