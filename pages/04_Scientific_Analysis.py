"""Final statistical analysis for microtubule-state classification."""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "microtubule_analysis"

st.set_page_config(
    page_title="Microtubule Scientific Analysis",
    page_icon="📊",
    layout="wide",
)

st.title("Microtubule ML · Scientific Analysis")
st.caption(
    "Four-model comparison with 95% confidence intervals "
    "from complete-trajectory bootstrap resampling."
)

uncertainty_path = RESULTS / "uncertainty_metrics.csv"
paired_path = RESULTS / "paired_differences.csv"

if not uncertainty_path.exists() or not paired_path.exists():
    st.warning(
        "Scientific analysis results not found. "
        "Run scripts/analyze_microtubule_models.py first."
    )
    st.stop()

uncertainty = pd.read_csv(uncertainty_path)
paired = pd.read_csv(paired_path)

st.header("Model performance and uncertainty")

metric = st.selectbox(
    "Evaluation metric",
    sorted(uncertainty["metric"].unique()),
)

filtered = uncertainty.loc[
    uncertainty["metric"] == metric,
    [
        "source",
        "target",
        "model",
        "estimate",
        "ci_low",
        "ci_high",
    ],
].copy()

st.dataframe(
    filtered.round(4),
    hide_index=True,
    width="stretch",
)

st.header("Comparative figures")

figures = [
    ("Within-regime comparison", "within_regime_macro_f1.png"),
    ("Cross-regime comparison", "cross_regime_macro_f1.png"),
]

for title, filename in figures:
    image_path = RESULTS / "figures" / filename

    if image_path.exists():
        st.subheader(title)
        st.image(str(image_path), width="stretch")

st.header("Paired model comparisons")

paired = paired.copy()

paired["interval_excludes_zero"] = (
    (paired["ci_low"] > 0)
    | (paired["ci_high"] < 0)
)

st.dataframe(
    paired.round(4),
    hide_index=True,
    width="stretch",
)

st.caption(
    "Paired intervals use complete held-out trajectories as "
    "resampling units. They do not measure experimental "
    "generalization or training-seed uncertainty. "
    "No multiple-testing adjustment was applied."
)

summary_path = RESULTS / "scientific_summary.md"

if summary_path.exists():
    with st.expander("Scientific summary"):
        st.markdown(summary_path.read_text(encoding="utf-8"))
