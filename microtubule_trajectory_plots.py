"""Pure Plotly helpers for comparing independent microtubule trajectories."""

from __future__ import annotations

from collections.abc import Sequence
from colorsys import hsv_to_rgb

import pandas as pd
import plotly.graph_objects as go

SIGNAL_COLUMNS = {
    "Observed length": "length_um_observed",
    "True simulated length": "length_um_clean",
    "Both": "length_um_observed",
}


def page_trajectory_ids(ids: Sequence[str], page: int, page_size: int) -> list[str]:
    """Return one 1-indexed page of trajectory IDs, preserving their order."""
    if page < 1 or page_size < 1:
        raise ValueError("Page and page size must both be positive integers.")
    start = (page - 1) * page_size
    return list(ids[start : start + page_size])


def _color(index: int) -> str:
    """Use a stable spread of hues across the full dataset, not the current page."""
    hue = (index * 0.618033988749895) % 1
    rgb = hsv_to_rgb(hue, 0.70, 0.78)
    return "#" + "".join(f"{round(component * 255):02x}" for component in rgb)


def trajectory_overlay_figure(
    frame: pd.DataFrame,
    selected_ids: Sequence[str],
    signal: str = "Observed length",
    *,
    show_legend: bool = True,
) -> go.Figure:
    """Overlay only selected trajectories on shared time and length axes.

    Does not align, interpolate, trim, or modify individual time series.
    """
    import plotly.graph_objects as go

    if signal not in SIGNAL_COLUMNS:
        raise ValueError(f"Unknown length signal: {signal}")

    available = sorted(frame["trajectory_id"].dropna().unique().tolist())
    index_by_id = {trajectory_id: index for index, trajectory_id in enumerate(available)}
    unique_ids = list(dict.fromkeys(selected_ids))
    missing = [trajectory_id for trajectory_id in unique_ids if trajectory_id not in index_by_id]
    if missing:
        raise ValueError(f"Unknown trajectory IDs: {missing}")

    fig = go.Figure()
    selected_frame = frame.loc[frame["trajectory_id"].isin(unique_ids)]
    groups = {
        trajectory_id: rows.sort_values("time_min")
        for trajectory_id, rows in selected_frame.groupby("trajectory_id", sort=False)
    }

    for trajectory_id in unique_ids:
        rows = groups[trajectory_id]
        color = _color(index_by_id[trajectory_id])
        main_column = SIGNAL_COLUMNS[signal]
        fig.add_trace(go.Scattergl(
            x=rows["time_min"],
            y=rows[main_column],
            name=trajectory_id,
            legendgroup=trajectory_id,
            mode="lines",
            line={"color": color, "width": 1.7},
            opacity=0.80,
            showlegend=show_legend,
            hovertemplate=(
                "Time: %{x:.2f} min<br>Length: %{y:.3f} μm"
                f"<extra>{trajectory_id}</extra>"
            ),
        ))
        if signal == "Both":
            fig.add_trace(go.Scattergl(
                x=rows["time_min"],
                y=rows["length_um_clean"],
                name=f"{trajectory_id} (true)",
                legendgroup=trajectory_id,
                mode="lines",
                line={"color": color, "width": 1.2, "dash": "dot"},
                opacity=0.65,
                showlegend=False,
                hovertemplate=(
                    "True length<br>Time: %{x:.2f} min<br>Length: %{y:.3f} μm"
                    f"<extra>{trajectory_id}</extra>"
                ),
            ))

    fig.update_layout(
        title=f"Length trajectories ({len(unique_ids)} of {len(available)} selected)",
        xaxis_title="Time (min)",
        yaxis_title="Microtubule length (μm)",
        hovermode="closest",
        height=540,
        showlegend=show_legend,
        legend={"title": "Trajectory", "orientation": "v", "x": 1.01, "y": 1},
        margin={"t": 65, "b": 55, "r": 35},
    )
    return fig
