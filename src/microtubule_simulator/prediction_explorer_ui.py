"""Read-only Prediction Explorer embedded in the existing ML Results page."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from microtubule_simulator.prediction_explorer import (
    DISPLAY_MODELS,
    STATES,
    available_conditions,
    filter_predictions,
    load_comparison,
)

TABLE_COLUMNS = [
    "trajectory_id", "time_min", "actual_state", *DISPLAY_MODELS,
    "correct_models", "status",
]


def _highlight_errors(table: pd.DataFrame):
    """Give incorrect predictions a soft amber background."""
    styles = pd.DataFrame("", index=table.index, columns=table.columns)
    for model in DISPLAY_MODELS:
        styles.loc[table[model] != table["Actual state"], model] = (
            "background-color: #FFF0D6; color: #703900; font-weight: 600"
        )
    return styles


def _timeline(frame: pd.DataFrame) -> go.Figure:
    """Show actual states and all four model predictions on shared time axes."""
    series = ("actual_state", *DISPLAY_MODELS)
    codes = {state: index for index, state in enumerate(STATES)}
    states = np.asarray([frame[column].tolist() for column in series])
    values = np.asarray([[codes[state] for state in row] for row in states], dtype=int)
    steps = frame["time_min"].to_numpy()
    palette = [
        [0, "#438B91"], [1 / 3, "#438B91"],
        [1 / 3 + 0.000001, "#E7AC56"], [2 / 3, "#E7AC56"],
        [2 / 3 + 0.000001, "#7A67B4"], [1, "#7A67B4"],
    ]
    fig = go.Figure(go.Heatmap(
        z=values,
        x=steps,
        y=np.arange(len(series)),
        customdata=states,
        colorscale=palette,
        zmin=-0.5,
        zmax=2.5,
        colorbar={"title": {"text": "State"}, "tickvals": [0, 1, 2],
                  "ticktext": ["Growing", "Paused", "Shortening"]},
        hovertemplate="Time: %{x:.2f} min<br>State: %{customdata}<extra></extra>",
    ))
    disagreement = frame.loc[frame["disagreement"]]
    fig.add_trace(go.Scatter(
        x=disagreement["time_min"],
        y=[5] * len(disagreement),
        mode="markers",
        marker={"size": 5, "color": "#C04343"},
        name="Disagreement",
        hovertemplate="Models disagree at %{x:.2f} min<extra></extra>",
    ))
    fig.update_layout(
        height=330,
        margin={"l": 8, "r": 12, "t": 18, "b": 35},
        xaxis_title="Time (min)",
        yaxis={"tickvals": list(range(6)),
               "ticktext": ["Actual", *DISPLAY_MODELS, "Models disagree"],
               "range": [5.5, -0.5]},
        showlegend=False,
    )
    return fig


def render_prediction_explorer(root: Path) -> None:
    """Display a sortable four-model table, error filters, timeline, and CSV export."""
    st.subheader("Prediction Explorer · Four-model comparison")
    st.caption(
        "Compare the saved held-out predictions for RF, SVM, CNN and LSTM on the "
        "same time points. No models are retrained or run here."
    )
    conditions = available_conditions(root)
    if not conditions:
        st.info("Prediction files for all four models were not found. Run the existing "
                "within-regime or cross-regime evaluations first.")
        return

    source, target = st.selectbox(
        "Evaluation condition", conditions,
        format_func=lambda item: (
            f"Regime {item[0]} · within-regime" if item[0] == item[1]
            else f"Regime {item[0]} → {item[1]} · cross-regime"
        ),
        key="pred_explorer_condition",
    )
    try:
        all_predictions = load_comparison(root, source, target)
    except (OSError, ValueError) as error:
        st.error(f"Cannot compare these predictions safely: {error}")
        return

    ids = sorted(all_predictions["trajectory_id"].unique())
    trajectory_id = st.selectbox("Held-out trajectory", ids, key="pred_explorer_trajectory")
    trajectory = all_predictions.loc[
        all_predictions["trajectory_id"] == trajectory_id
    ].copy()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", f"{len(trajectory):,}")
    c2.metric("All four correct", f"{int((~trajectory['any_error']).sum()):,}")
    c3.metric("At least one wrong", f"{int(trajectory['any_error'].sum()):,}")
    c4.metric("Models disagree", f"{int(trajectory['disagreement'].sum()):,}")

    a, b = st.columns(2)
    with a:
        state = st.selectbox(
            "Actual state", ("All states", *STATES), key="pred_explorer_state"
        )
    with b:
        focus = st.selectbox(
            "Show observations", (
                "All observations", "Any incorrect prediction", "Models disagree",
                "All four correct", "All four wrong",
                *(f"{model} incorrect" for model in DISPLAY_MODELS),
            ), key="pred_explorer_focus",
        )
    filtered = filter_predictions(trajectory, state, focus)
    display = filtered[TABLE_COLUMNS].rename(columns={
        "trajectory_id": "Trajectory", "time_min": "Time (min)",
        "actual_state": "Actual state", "correct_models": "Models correct",
        "status": "Comparison",
    })
    st.write(f"**{len(display):,} of {len(trajectory):,} observations shown**")
    if display.empty:
        st.info("No observations match these filters.")
    else:
        st.caption("Highlighted model cells are incorrect predictions; click column headers to sort.")
        styled = display.style.apply(_highlight_errors, axis=None)
        st.dataframe(styled, hide_index=True, width="stretch", height=390)
    name = re.sub(r"[^A-Za-z0-9_-]+", "_", str(trajectory_id))
    st.download_button(
        "Download displayed predictions (CSV)",
        data=display.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{source}_to_{target}_{name}.csv",
        mime="text/csv",
        key="pred_explorer_download",
    )

    if st.checkbox("Show prediction timeline", value=True, key="pred_explorer_timeline"):
        st.plotly_chart(_timeline(trajectory), width="stretch")
        st.caption(
            "Each row shows the state over time. Red points on the bottom row mark "
            "different predictions between models, not necessarily incorrect predictions. "
            "The timeline always shows the whole selected trajectory."
        )
