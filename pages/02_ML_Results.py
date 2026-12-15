"""Read-only training and evaluation dashboard for the shared Microtubule Dynamics Lab."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from microtubule_simulator.prediction_explorer_ui import render_prediction_explorer
from microtubule_simulator.results_display import (
    count_test_observations,
    report_rows,
    states_for,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "microtubule_ml"
RF_RESULTS = ROOT / "results" / "rf_two_regimes"

st.set_page_config(page_title="Microtubule ML Results", page_icon="📈", layout="wide")
st.title("Microtubule ML · Training & Results")
st.caption("Same trajectory-level splits for all models. Displayed test metrics are from held-out trajectories.")

runs = {}
for regime in ("A", "B"):
    for model in ("svm", "rf", "cnn", "lstm"):
        path = (
            RF_RESULTS / f"regime_{regime}" / "metrics.json"
            if model == "rf"
            else RESULTS / f"regime_{regime}" / model / "metrics.json"
        )
        if path.is_file():
            runs[(regime, model)] = path

if not runs:
    st.info("No training results yet. Run `python scripts/train_microtubule_models.py --model svm --regime both` from the repository root, then refresh this page.")
    st.stop()

summary_rows = []
for (regime, model), path in runs.items():
    m = json.loads(path.read_text(encoding="utf-8"))
    summary_rows.append({
        "Regime": regime, "Model": model.upper(), "Test macro-F1": m["test"]["macro_f1"],
        "Test accuracy": m["test"]["accuracy"],
        "Val macro-F1": m.get("validation", {}).get("macro_f1"),
        "Test samples": count_test_observations(m),
    })
st.subheader("Comparison")
summary_df = pd.DataFrame(summary_rows).sort_values(["Regime", "Model"])
st.dataframe(summary_df, hide_index=True, width="stretch")
st.bar_chart(summary_df.pivot(index="Model", columns="Regime", values="Test macro-F1"))
st.caption("RF has different engineered features and does not persist validation scores "
           "in its two-regime metrics files.")

selection = st.selectbox(
    "Inspect a run", sorted(runs), format_func=lambda item: f"Regime {item[0]} · {item[1].upper()}"
)
regime, model = selection
path = runs[selection]
m = json.loads(path.read_text(encoding="utf-8"))
col1, col2, col3, col4 = st.columns(4)
col1.metric("Test macro-F1", f"{m['test']['macro_f1']:.3f}")
col2.metric("Test accuracy", f"{m['test']['accuracy']:.3f}")
val_f1 = m.get("validation", {}).get("macro_f1")
col3.metric("Val macro-F1", f"{val_f1:.3f}" if val_f1 is not None else "Not saved")
col4.metric("Test observations", f"{count_test_observations(m):,}")

t1, t2, t3, t4 = st.tabs([
    "Confusion & per-class", "Training details", "Test predictions", "Prediction Explorer",
])
with t1:
    states = states_for(m)
    matrix = m["test"]["confusion_matrix"]
    fig = go.Figure(data=go.Heatmap(
        z=matrix, x=states, y=states, colorscale="Blues", text=matrix, texttemplate="%{text}",
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=420)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(report_rows(m)), hide_index=True, width="stretch")

with t2:
    st.write("**Features:**", ", ".join(m["features"]))
    if model == "rf":
        st.write("**Feature engineering:** 5-step backward-looking velocity statistics.")
        st.write("**Common evaluation window:** Excludes first 15 rows per trajectory.")
        st.caption("RF validation macro-F1, training runtime and full provenance "
                   "were not saved in the two-regime RF metrics file.")
        st.json({"experiment": m.get("experiment"), "features": m.get("features"),
                 "excluded_initial_samples_per_trajectory":
                 m.get("excluded_initial_samples_per_trajectory")})
    else:
        st.write(f"**Temporal window:** {m['window_samples']} observations "
                 "(CNN/LSTM); SVM uses current causal features")
        st.write("**Training samples:**", m["sample_counts"]["train"])
        st.write("**Training runtime:**", f"{m['runtime_seconds']:.1f} seconds")
        st.json({"hyperparameters": m["hyperparameters"],
                 "dataset_sha256": m["dataset_source_sha256"],
                 "code_commit": m.get("code_commit")})
    history_path = path.parent / "history.csv"
    if history_path.exists():
        history = pd.read_csv(history_path)
        if "epoch" in history:
            st.subheader("Training history")
            loss_col, f1_col = st.columns(2)
            with loss_col:
                st.caption("Training loss")
                st.line_chart(history.set_index("epoch")["train_loss"])
            with f1_col:
                st.caption("Validation macro-F1")
                st.line_chart(history.set_index("epoch")["validation_macro_f1"])
        else:
            st.subheader("SVM validation selection")
            st.dataframe(history, hide_index=True, width="stretch")

with t3:
    prediction_path = path.parent / "test_predictions.csv"
    if prediction_path.exists():
        frame = pd.read_csv(prediction_path)
        st.caption("Held-out predictions only; no test data was used to select hyperparameters.")
        trajectory = st.selectbox("Trajectory", sorted(frame["trajectory_id"].unique()))
        subset = frame.loc[frame["trajectory_id"] == trajectory].copy()
        st.dataframe(subset.head(200), hide_index=True, width="stretch")
        truth_column = "true_state" if "true_state" in subset else "state"
        mismatches = int((subset[truth_column] != subset["predicted_state"]).sum())
        st.write(f"Misclassified observations for this trajectory: {mismatches}/{len(subset)}")

with t4:
    render_prediction_explorer(ROOT)
