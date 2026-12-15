"""Read-only transition and trajectory diagnostics from frozen model predictions."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "microtubule_analysis" / "enhancements"

st.set_page_config(page_title="Microtubule Transition Insights", page_icon="🔬", layout="wide")
st.title("Microtubule ML · Transition Insights")
st.caption(
    "Secondary evaluation of frozen test predictions: balanced accuracy, MCC, "
    "trajectory-level errors, and transition-event detection."
)
files = {
    "classification": "classification_additions.csv",
    "trajectory": "trajectory_metrics.csv",
    "neighborhood": "transition_neighborhoods.csv",
    "events": "transition_events.csv",
}
missing = [name for name in files.values() if not (RESULTS / name).is_file()]
if missing:
    st.info(
        "Run `python scripts/analyze_transition_dynamics.py --replicates 2000 --seed 602` "
        "from the repository root, then refresh this page."
    )
    st.stop()

frames = {key: pd.read_csv(RESULTS / filename) for key, filename in files.items()}
classification = frames["classification"]
trajectories = frames["trajectory"]
neighborhoods = frames["neighborhood"]
events = frames["events"]

source_target = [("A", "A"), ("B", "B"), ("A", "B"), ("B", "A")]
condition = st.selectbox(
    "Evaluation condition", source_target,
    format_func=lambda value: f"Regime {value[0]} → Regime {value[1]}",
)
source, target = condition

scores_tab, trajectories_tab, events_tab = st.tabs([
    "Balanced accuracy & MCC", "Trajectory and boundary errors", "Transition events",
])

with scores_tab:
    subset = classification.query("source == @source and target == @target")
    st.dataframe(subset.round(4), hide_index=True, width="stretch")
    for name in ("balanced_accuracy.png", "mcc.png"):
        path = RESULTS / "figures" / name
        if path.is_file():
            st.image(str(path), width="stretch")

with trajectories_tab:
    subset = neighborhoods.query("source == @source and target == @target")
    st.subheader("Errors near versus far from true transitions")
    st.dataframe(subset.round(4), hide_index=True, width="stretch")
    path = RESULTS / "figures" / "transition_error_gap.png"
    if path.is_file():
        st.image(str(path), width="stretch")
    model = st.selectbox("Model to inspect", ("svm", "rf", "cnn", "lstm"), key="traj_model")
    detail = trajectories.query(
        "source == @source and target == @target and model == @model"
    )
    st.subheader("Held-out trajectories")
    st.dataframe(detail.round(4), hide_index=True, width="stretch")
    st.caption(
        "Rows with no true transition have no near-boundary region; their near error rate "
        "is undefined. Global near/far rates are weighted by observation counts."
    )

with events_tab:
    model = st.selectbox("Model to inspect", ("svm", "rf", "cnn", "lstm"), key="event_model")
    subset = events.query(
        "source == @source and target == @target and model == @model"
    )
    st.dataframe(subset.round(4), hide_index=True, width="stretch")
    path = RESULTS / "figures" / "event_f1.png"
    if path.is_file():
        st.image(str(path), width="stretch")
    st.caption(
        "Exact transition matching requires the same FROM→TO labels, within ±2 retained "
        "observations by default. Catastrophe = growth/pause→shortening; rescue = "
        "shortening→growth. NA means undefined due to absent events; no score is imputed."
    )

summary = RESULTS / "report_summary.md"
if summary.is_file():
    with st.expander("Report-ready interpretation and limitations"):
        st.markdown(summary.read_text(encoding="utf-8"))
