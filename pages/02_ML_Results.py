"""Read-only training and evaluation dashboard for the shared Microtubule Dynamics Lab."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "microtubule_ml"

st.set_page_config(page_title="Microtubule ML Results", page_icon="📈", layout="wide")
st.title("Microtubule ML · Training & Results")
st.caption("Same trajectory-level splits for all models. Displayed test metrics are from held-out trajectories.")

runs = {}
for regime in ("A", "B"):
    for model in ("svm", "cnn", "lstm"):
        path = RESULTS / f"regime_{regime}" / model / "metrics.json"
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
        "Test accuracy": m["test"]["accuracy"], "Val macro-F1": m["validation"]["macro_f1"],
        "Test samples": m["sample_counts"]["test"],
    })
st.subheader("Comparison")
st.dataframe(pd.DataFrame(summary_rows).sort_values(["Regime", "Model"]), hide_index=True, width="stretch")

selection = st.selectbox(
    "Inspect a run", sorted(runs), format_func=lambda item: f"Regime {item[0]} · {item[1].upper()}"
)
regime, model = selection
path = runs[selection]
m = json.loads(path.read_text(encoding="utf-8"))
col1, col2, col3, col4 = st.columns(4)
col1.metric("Test macro-F1", f"{m['test']['macro_f1']:.3f}")
col2.metric("Test accuracy", f"{m['test']['accuracy']:.3f}")
col3.metric("Val macro-F1", f"{m['validation']['macro_f1']:.3f}")
col4.metric("Test observations", f"{m['sample_counts']['test']:,}")

t1, t2, t3 = st.tabs(["Confusion & per-class", "Training details", "Test predictions"])
with t1:
    states = m["states"]
    matrix = m["test"]["confusion_matrix"]
    fig = go.Figure(data=go.Heatmap(
        z=matrix, x=states, y=states, colorscale="Blues", text=matrix, texttemplate="%{text}",
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=420)
    st.plotly_chart(fig, width="stretch")
    report = m["test"]["classification_report"]
    st.dataframe(pd.DataFrame([{"State": name, **{metric: report[name][metric] for metric in ("precision", "recall", "f1-score", "support")}} for name in states]), hide_index=True, width="stretch")

with t2:
    st.write("**Features:**", ", ".join(m["features"]))
    st.write(f"**Temporal window:** {m['window_samples']} observations (CNN/LSTM); SVM uses current causal features")
    st.write("**Training samples:**", m["sample_counts"]["train"])
    st.write("**Training runtime:**", f"{m['runtime_seconds']:.1f} seconds")
    st.json({"hyperparameters": m["hyperparameters"], "dataset_sha256": m["dataset_source_sha256"], "code_commit": m.get("code_commit")})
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
        mismatches = int((subset["true_state"] != subset["predicted_state"]).sum())
        st.write(f"Misclassified observations for this trajectory: {mismatches}/{len(subset)}")
