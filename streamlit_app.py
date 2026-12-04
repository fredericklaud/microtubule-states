"""Streamlit research interface for the existing microtubule simulator.

Run from the microtubule-states repository root after installing the project:
    streamlit run streamlit_app.py

No simulation physics is reimplemented here.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from microtubule_dataset_utils import (
    STATE_ORDER,
    create_manifest,
    csv_bytes,
    generate_batch,
    split_by_trajectory,
    state_distribution,
    validate_trajectory,
)
from microtubule_simulator.config import SimulatorConfig
from microtubule_simulator.simulator import simulate_trajectory
from microtubule_trajectory_plots import (
    SIGNAL_COLUMNS,
    page_trajectory_ids,
    trajectory_overlay_figure,
)

STATE_COLORS = {"growing": "#18a999", "paused": "#e3a018", "shortening": "#d95368"}
MAX_BATCH_SAMPLES_ESTIMATE = 600_000

st.set_page_config(page_title="Microtubule Dynamics Lab", page_icon="🧬", layout="wide")


def simulator_controls() -> SimulatorConfig:
    """Create a new immutable config from a small, scientifically useful control set."""
    d = SimulatorConfig()
    st.sidebar.header("Simulation parameters")

    preset = st.sidebar.selectbox(
        "Simulation regime",
        (
            "Original baseline",
            "Literature - Moderate rescue",
            "Literature - High rescue",
            "Custom",
        ),
    )

    literature_preset = preset.startswith("Literature")

    pause_default = (
        1.2 if literature_preset else float(d.pause_rate_per_min)
    )
    rescue_default = {
        "Literature - Moderate rescue": 0.5,
        "Literature - High rescue": 2.64,
    }.get(preset, float(d.rescue_rate_per_min))

    pause_exit_mode = st.sidebar.selectbox(
        "Pause-exit mode",
        ("observable", "paper", "literature"),
        index=2 if literature_preset else 0,
        key=f"pause_mode_{preset}",
    )

    st.sidebar.caption(
        "Presets initialize parameters; individual controls remain editable."
    )
    duration = st.sidebar.number_input(
        "Maximum duration (min)", min_value=0.1, max_value=120.0,
        value=float(d.duration_min), step=1.0,
    )
    dt = st.sidebar.number_input(
        "Sampling interval (min)", min_value=0.001, max_value=1.0,
        value=float(d.dt_min), step=0.005, format="%.3f",
    )
    initial_length = st.sidebar.number_input(
        "Initial length (μm)", min_value=0.01, max_value=100.0,
        value=float(d.initial_length_um), step=0.1,
    )
    mean_gtp = st.sidebar.number_input(
        "Mean GTP-tubulin (μM)", min_value=0.0, max_value=50.0,
        value=float(d.mean_gtp_tubulin_micromolar), step=0.2,
    )
    noise_sd = st.sidebar.number_input(
        "Measurement noise SD (μm)", min_value=0.0, max_value=5.0,
        value=float(d.measurement_noise_sd_um), step=0.01, format="%.3f",
    )

    with st.sidebar.expander("Advanced kinetic controls"):
        growth_alpha = st.number_input(
            "Growth coefficient (μm/min/μM)", min_value=0.0, max_value=100.0,
            value=float(d.growth_alpha_um_per_min_per_micromolar), step=0.1,
        )
        hydrolysis = st.number_input(
            "Hydrolysis rate (μm/min)", min_value=0.0, max_value=200.0,
            value=float(d.hydrolysis_rate_um_per_min), step=0.5,
        )
        shortening = st.number_input(
            "Shortening rate (μm/min)", min_value=0.0, max_value=200.0,
            value=float(d.shortening_rate_um_per_min), step=0.5,
        )
        pause_rate = st.number_input(
            "Pause rate (1/min)", min_value=0.0, max_value=100.0,
            value=pause_default, step=0.01, format="%.3f",
            key=f"pause_rate_{preset}",
        )
        rescue_rate = st.number_input(
            "Rescue rate (1/min)", min_value=0.0, max_value=100.0,
            value=rescue_default, step=0.01, format="%.3f",
            key=f"rescue_rate_{preset}",
        )
        pause_to_growth = d.pause_to_growth_rate_per_min
        pause_to_shortening = d.pause_to_shortening_rate_per_min

        if pause_exit_mode == "literature":
            pause_to_growth = st.number_input(
                "Pause to growth (1/min)",
                min_value=0.0, max_value=100.0,
                value=float(d.pause_to_growth_rate_per_min),
                step=0.1, format="%.3f",
            )
            pause_to_shortening = st.number_input(
                "Pause to shortening (1/min)",
                min_value=0.0, max_value=100.0,
                value=float(d.pause_to_shortening_rate_per_min),
                step=0.1, format="%.3f",
            )

        initial_cap = st.number_input(
            "Initial GTP cap size (μm)", min_value=0.0, max_value=100.0,
            value=float(d.initial_cap_um), step=0.1,
        )

    return replace(
        d,
        duration_min=duration,
        dt_min=dt,
        initial_length_um=initial_length,
        initial_cap_um=initial_cap,
        mean_gtp_tubulin_micromolar=mean_gtp,
        measurement_noise_sd_um=noise_sd,
        growth_alpha_um_per_min_per_micromolar=growth_alpha,
        hydrolysis_rate_um_per_min=hydrolysis,
        shortening_rate_um_per_min=shortening,
        pause_rate_per_min=pause_rate,
        rescue_rate_per_min=rescue_rate,
        pause_exit_mode=pause_exit_mode,
        pause_to_growth_rate_per_min=pause_to_growth,
        pause_to_shortening_rate_per_min=pause_to_shortening,
    )


def trajectory_figure(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=frame["time_min"], y=frame["length_um_clean"],
        name="True length", mode="lines", line={"color": "#3175c5", "width": 2},
    ))
    fig.add_trace(go.Scattergl(
        x=frame["time_min"], y=frame["length_um_observed"],
        name="Observed length", mode="lines", opacity=0.55,
        line={"color": "#818b98", "width": 1},
    ))
    events = frame.loc[frame["event"].ne("none")]
    for event, records in events.groupby("event", sort=True):
        fig.add_trace(go.Scatter(
            x=records["time_min"], y=records["length_um_clean"],
            name=f"Event: {event}", mode="markers",
            marker={"size": 11, "symbol": "diamond", "line": {"width": 1, "color": "white"}},
            hovertemplate="%{x:.3f} min, %{y:.3f} μm<extra>" + str(event) + "</extra>",
        ))
    fig.update_layout(
        title="Microtubule length trajectory", xaxis_title="Time (min)",
        yaxis_title="Length (μm)", hovermode="x unified",
        legend={"orientation": "h", "y": -0.25}, margin={"t": 60, "b": 65},
    )
    return fig


def state_timeline_figure(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for state in STATE_ORDER:
        records = frame.loc[frame["state"].eq(state)]
        fig.add_trace(go.Scattergl(
            x=records["time_min"], y=[state] * len(records),
            name=state.title(), mode="markers",
            marker={"color": STATE_COLORS[state], "size": 6, "symbol": "square"},
            hovertemplate="%{x:.3f} min<extra>" + state + "</extra>",
        ))
    fig.update_layout(
        title="Ground-truth dynamic state timeline", xaxis_title="Time (min)",
        yaxis_title="State", legend={"orientation": "h", "y": -0.3},
        margin={"t": 60, "b": 75}, height=300,
    )
    return fig


def show_distribution(frame: pd.DataFrame, title: str) -> None:
    distribution = state_distribution(frame)
    fig = go.Figure(go.Bar(
        x=distribution["state"], y=distribution["fraction"] * 100,
        marker_color=[STATE_COLORS[state] for state in distribution["state"]],
        text=[f"{value:.1f}%" for value in distribution["fraction"] * 100],
        textposition="outside",
    ))
    fig.update_layout(
        title=title, xaxis_title="State", yaxis_title="Observation share (%)",
        yaxis={"range": [0, 110]}, height=330, margin={"t": 60, "b": 40},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Proportions are based on sampled time points. Trajectories ending early "
        "contribute fewer points; this is not a per-trajectory average."
    )


def show_single_run(config: SimulatorConfig) -> None:
    st.subheader("Explore one trajectory")
    seed = st.number_input("Random seed", min_value=0, max_value=2_000_000_000, value=42, step=1)
    if st.button("Run simulation", type="primary", key="single_run"):
        try:
            run_config = replace(config, seed=int(seed))
            frame = simulate_trajectory(config=run_config, trajectory_id="streamlit_single")
            validate_trajectory(frame, "streamlit_single")
            st.session_state["single_result"] = {"frame": frame, "config": asdict(run_config)}
        except Exception as exc:  # noqa: BLE001
            st.error(f"Simulation failed: {exc}")

    result = st.session_state.get("single_result")
    if result is None:
        st.info("Choose parameters and select Run simulation to see a trajectory.")
        return

    frame = result["frame"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Samples", f"{len(frame):,}")
    m2.metric("Last time (min)", f"{frame['time_min'].iloc[-1]:.2f}")
    m3.metric("Last event", str(frame["event"].iloc[-1]))
    st.plotly_chart(trajectory_figure(frame), width="stretch")
    st.plotly_chart(state_timeline_figure(frame), width="stretch")
    left, right = st.columns(2)
    with left:
        show_distribution(frame, "State occupancy")
    with right:
        st.markdown("**Transition and termination events**")
        event_rows = frame.loc[frame["event"].ne("none"), ["time_min", "event", "state"]]
        if event_rows.empty:
            st.info("No marked transition events in this trajectory.")
        else:
            st.dataframe(event_rows, width="stretch", hide_index=True)

    with st.expander("Configuration used for this run"):
        st.json(result["config"])
    st.download_button(
        "Download trajectory CSV", data=csv_bytes(frame),
        file_name="microtubule_single_trajectory.csv", mime="text/csv",
    )


def show_trajectory_comparison(dataset: pd.DataFrame) -> None:
    """Browse pages or overlay any number of the currently generated trajectories."""
    st.markdown("#### Compare generated trajectories")
    st.write(
        "View 15 trajectories initially. Browse other groups, choose individual IDs, "
        "or overlay **all** generated trajectories on the same time-versus-length figure."
    )

    trajectory_ids = sorted(dataset["trajectory_id"].unique().tolist())
    selection_key = "batch_overlay_selected_ids"
    page_key = "batch_overlay_page"
    page_size_key = "batch_overlay_page_size"

    if selection_key not in st.session_state:
        st.session_state[selection_key] = trajectory_ids[:15]
    else:
        # A newly generated batch can have a different number of trajectories.
        st.session_state[selection_key] = [
            trajectory_id for trajectory_id in st.session_state[selection_key]
            if trajectory_id in trajectory_ids
        ]

    left, right = st.columns(2)
    with left:
        page_size = st.selectbox(
            "Trajectories per page", options=[10, 15, 20], index=1,
            key=page_size_key,
        )
    total_pages = (len(trajectory_ids) + page_size - 1) // page_size
    if st.session_state.get(page_key, 1) > total_pages:
        st.session_state[page_key] = total_pages
    with right:
        page = st.number_input(
            "Page", min_value=1, max_value=total_pages, value=1,
            step=1, key=page_key,
        )

    show_page, show_all, clear = st.columns(3)
    with show_page:
        if st.button("Show this page", key="batch_overlay_show_page", width="stretch"):
            st.session_state[selection_key] = page_trajectory_ids(
                trajectory_ids, int(page), int(page_size)
            )
    with show_all:
        if st.button("Select all", key="batch_overlay_show_all", width="stretch"):
            st.session_state[selection_key] = trajectory_ids.copy()
    with clear:
        if st.button("Clear selection", key="batch_overlay_clear", width="stretch"):
            st.session_state[selection_key] = []

    selected_ids = st.multiselect(
        "Trajectories to overlay",
        options=trajectory_ids,
        key=selection_key,
        help="Add or remove any number of complete trajectory IDs.",
    )
    options_col, legend_col = st.columns(2)
    with options_col:
        signal = st.selectbox(
            "Length signal", options=list(SIGNAL_COLUMNS),
            key="batch_overlay_signal",
        )
    with legend_col:
        show_legend = st.checkbox(
            "Show trajectory legend", value=True, key="batch_overlay_legend",
        )

    st.caption(
        f"Selected: {len(selected_ids)} of {len(trajectory_ids)} trajectories. "
        "Each curve stops at its recorded final time; no interpolation or extension is applied."
    )
    if not selected_ids:
        st.info("Choose one or more trajectory IDs, or click Show this page or Select all.")
        return
    if len(selected_ids) > 60:
        st.warning(
            "Large overlays can look crowded and take longer to render. "
            "You can hide the legend or show a smaller page to examine individual curves."
        )
    st.plotly_chart(
        trajectory_overlay_figure(dataset, selected_ids, signal, show_legend=show_legend),
        width="stretch", key="batch_overlay_figure",
    )
    st.caption(
        "Observed length includes simulated measurement noise. "
        "True simulated length is a diagnostic signal, not an observable ML input. "
        "Use the Plotly toolbar to zoom, pan, and download the figure."
    )


def show_batch_run(config: SimulatorConfig) -> None:
    st.subheader("Generate a reproducible ML dataset")
    st.write(
        "Generate independent trajectories, inspect state occupancy, then split by "
        "**whole trajectory** so consecutive points cannot leak between datasets."
    )
    col_n, col_seed, col_split = st.columns(3)
    with col_n:
        n = st.number_input("Number of trajectories", min_value=10, max_value=300, value=100, step=10)
    with col_seed:
        base_seed = st.number_input("First trajectory seed", min_value=0, max_value=2_000_000_000, value=42, step=1)
    with col_split:
        split_seed = st.number_input("Split seed", min_value=0, max_value=2_000_000_000, value=602, step=1)

    st.markdown("#### Dataset split proportions")
    ratio_train_col, ratio_val_col, ratio_test_col = st.columns(3)
    with ratio_train_col:
        train_pct = st.number_input(
            "Training (%)", min_value=1, max_value=98, value=70, step=1,
        )
    with ratio_val_col:
        validation_pct = st.number_input(
            "Validation (%)", min_value=1, max_value=98, value=15, step=1,
        )
    with ratio_test_col:
        test_pct = st.number_input(
            "Testing (%)", min_value=1, max_value=98, value=15, step=1,
        )
    total_pct = int(train_pct + validation_pct + test_pct)
    ratios_valid = total_pct == 100
    st.caption(f"Total allocation: {total_pct}% (required: 100%).")
    if not ratios_valid:
        st.error("Adjust the three proportions so their total is exactly 100%.")
    ratios = {
        "train": float(train_pct) / 100,
        "validation": float(validation_pct) / 100,
        "test": float(test_pct) / 100,
    }

    estimated_samples = int(n) * (int(config.duration_min / config.dt_min) + 1)
    st.caption(
        f"Upper-bound samples: approximately {estimated_samples:,}. "
        "Actual count may be lower when trajectories depolymerize early. "
        "The requested proportions apply to whole trajectories, not individual rows."
    )
    exceeds_limit = estimated_samples > MAX_BATCH_SAMPLES_ESTIMATE
    if exceeds_limit:
        st.warning(
            "This batch exceeds the 600,000-sample interactive safety limit. "
            "Reduce the number of trajectories, duration, or sampling frequency."
        )

    if st.button(
        "Generate and split dataset", type="primary",
        disabled=exceeds_limit or not ratios_valid, key="batch_run",
    ):
        progress = st.progress(0, text="Generating trajectories")
        try:
            with st.spinner("Running the simulator"):
                dataset, summaries = generate_batch(
                    simulate_trajectory, config, int(n), int(base_seed),
                    on_progress=lambda done, total: progress.progress(
                        done / total, text=f"Generated {done}/{total} trajectories"
                    ),
                )
                splits = split_by_trajectory(
                    dataset,
                    split_seed=int(split_seed),
                    train_fraction=ratios["train"],
                    validation_fraction=ratios["validation"],
                    test_fraction=ratios["test"],
                )
                st.session_state["batch_result"] = {
                    "dataset": dataset,
                    "summaries": summaries,
                    "splits": splits,
                    "config": config,
                    "base_seed": int(base_seed),
                    "split_seed": int(split_seed),
                    "ratios": ratios,
                }
                st.session_state.pop("batch_overlay_selected_ids", None)
                st.session_state.pop("batch_overlay_page", None)
            st.success("Dataset generated and split by complete trajectory.")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Batch generation failed: {exc}")
        finally:
            progress.empty()

    result = st.session_state.get("batch_result")
    if result is None:
        st.info("Select Generate and split dataset to create a labeled ML dataset.")
        return

    dataset = result["dataset"]
    summaries = result["summaries"]
    splits = result["splits"]
    st.caption(
        "Displayed results are from the last generated batch. Changing controls does not "
        "change this dataset until you click Generate and split dataset again."
    )
    a, b, c = st.columns(3)
    a.metric("Trajectories", f"{dataset['trajectory_id'].nunique():,}")
    b.metric("Time-point observations", f"{len(dataset):,}")
    c.metric("Depolymerized runs", f"{summaries['last_event'].eq('depolymerized').sum():,}")
    show_trajectory_comparison(dataset)
    show_distribution(dataset, "Overall state distribution")

    st.markdown("#### Split sizes and state balance")
    split_summary = []
    for name, frame in splits.items():
        counts = frame["state"].value_counts(normalize=True)
        split_summary.append({
            "split": name,
            "trajectories": frame["trajectory_id"].nunique(),
            "observations": len(frame),
            **{f"{state}_pct": round(float(counts.get(state, 0)) * 100, 2) for state in STATE_ORDER},
        })
    st.dataframe(pd.DataFrame(split_summary), width="stretch", hide_index=True)
    st.caption(
        "Random grouping does not guarantee identical state distributions across splits. "
        "Inspect class balance before training; do not redistribute individual time points."
    )

    with st.expander("Per-trajectory summary"):
        st.dataframe(summaries, width="stretch", hide_index=True)
    with st.expander("Configuration and split settings"):
        st.json({
            "simulator_config": asdict(result["config"]),
            "first_seed": result["base_seed"],
            "split_seed": result["split_seed"],
            "requested_split_ratios": result["ratios"],
        })

    payloads = {"all": csv_bytes(dataset)}
    payloads.update({name: csv_bytes(frame) for name, frame in splits.items()})
    manifest = create_manifest(
        result["config"], result["base_seed"], result["split_seed"],
        dataset, splits, payloads, requested_ratios=result["ratios"],
    )
    st.markdown("#### Download experiment artifacts")
    st.download_button("All trajectories (CSV)", payloads["all"], "microtubule_all.csv", "text/csv")
    download_cols = st.columns(3)
    for column, name in zip(download_cols, ("train", "validation", "test")):
        with column:
            st.download_button(
                f"{name.title()} (CSV)", payloads[name],
                f"microtubule_{name}.csv", "text/csv", key=f"download_{name}",
            )
    st.download_button(
        "Experiment manifest (JSON)", manifest,
        "microtubule_manifest.json", "application/json",
    )


st.title("🧬 Microtubule Dynamics Lab")
st.write("Simulation, visualization, and leakage-safe dataset preparation for microtubule dynamics ML research · v0.3")
st.info("Research prototype: simulated ground-truth labels are not experimental measurements!")
current_config = simulator_controls()
single_tab, batch_tab = st.tabs(["Single trajectory", "Batch data & splits"])
with single_tab:
    show_single_run(current_config)
with batch_tab:
    show_batch_run(current_config)
