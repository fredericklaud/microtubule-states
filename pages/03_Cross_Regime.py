"""Read-only presentation of frozen model cross-regime evaluation results."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from microtubule_simulator.results_display import (
    count_test_observations,
    report_rows,
    states_for,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "microtubule_ml" / "cross_regime"
RF_RESULTS = ROOT / "results" / "rf_two_regimes"

def source_test_f1(source: str, model: str, evaluation: dict) -> float | None:
    if model != "rf":
        return evaluation.get("source_model_test_macro_f1")
    path = RF_RESULTS / f"regime_{source}" / "metrics.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["test"]["macro_f1"]

st.set_page_config(page_title="Cross-regime Evaluation", page_icon="🔄", layout="wide")
st.title("Microtubule ML · Cross-regime evaluation")
st.caption("Frozen models; training-fitted scalers where applicable. Target-regime TEST trajectories only; no retraining or target tuning.")

runs = {}
for source, target in (("A", "B"), ("B", "A")):
    for model in ("svm", "rf", "cnn", "lstm"):
        path = (
            RF_RESULTS / f"transfer_{source}_to_{target}" / "metrics.json"
            if model == "rf"
            else RESULTS / f"{source}_to_{target}" / model / "metrics.json"
        )
        if path.is_file():
            runs[(source, target, model)] = path
if not runs:
    st.info("No cross-regime evaluation results found. Run `python scripts/evaluate_cross_regime.py --source both --model all` from the repository root.")
    st.stop()

records = []
for (source, target, model), path in runs.items():
    m = json.loads(path.read_text(encoding="utf-8"))
    records.append({
        "Direction": f"{source} → {target}", "Model": model.upper(),
        "Target test macro-F1": m["test"]["macro_f1"],
        "Target test accuracy": m["test"]["accuracy"],
        "Source test macro-F1": source_test_f1(source, model, m),
        "Target observations": count_test_observations(m),
    })
st.subheader("Generalization comparison")
comparison_df = pd.DataFrame(records)
st.dataframe(comparison_df, hide_index=True, width="stretch")
st.bar_chart(comparison_df.pivot(index="Model", columns="Direction", values="Target test macro-F1"))
selection = st.selectbox(
    "Inspect evaluation", list(runs),
    format_func=lambda item: f"{item[0]} → {item[1]} · {item[2].upper()}",
)
source, target, model = selection
path = runs[selection]
m = json.loads(path.read_text(encoding="utf-8"))
a, b, c = st.columns(3)
a.metric("Target test macro-F1", f"{m['test']['macro_f1']:.3f}")
b.metric("Target test accuracy", f"{m['test']['accuracy']:.3f}")
source_f1 = source_test_f1(source, model, m)
c.metric("Source test macro-F1", f"{source_f1:.3f}" if source_f1 is not None else "Not saved")

st.caption("The source-test and target-test results use different trajectories across regimes, but the same split-ID grouping. Differences indicate domain shift, not a controlled paired comparison of identical observations.")

left, right = st.columns([1.4, 1])
with left:
    matrix = m["test"]["confusion_matrix"]
    fig = go.Figure(data=go.Heatmap(
        z=matrix, x=states_for(m), y=states_for(m), colorscale="Blues", text=matrix,
        texttemplate="%{text}", hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>%{z}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual", height=400)
    st.plotly_chart(fig, width="stretch")
with right:
    st.dataframe(pd.DataFrame(report_rows(m)), hide_index=True, width="stretch")

with st.expander("Evaluation provenance"):
    if model == "rf":
        st.json({
            "experiment": m.get("experiment"),
            "features": m.get("features"),
            "excluded_initial_samples_per_trajectory":
                m.get("excluded_initial_samples_per_trajectory"),
            "source_model": str(RF_RESULTS / f"regime_{source}" / "model.joblib"),
            "note": "The RF runner did not persist hashes for source model or datasets; "
                    "no scaler is required for RF.",
        })
    else:
        st.json({
            "source_model_sha256": m["source_model_sha256"],
            "source_scaler_sha256": m["source_scaler_sha256"],
            "source_dataset_sha256": m["source_training_dataset_sha256"],
            "target_dataset_sha256": m["target_dataset_sha256"],
            "temporal_window": m["window_samples"],
            "features": m["features"],
            "target_test_trajectories": m["target_test_trajectories"],
        })
