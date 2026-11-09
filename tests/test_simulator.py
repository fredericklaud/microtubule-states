"""Focused tests for the trajectory-level microtubule simulator."""

import numpy as np
import pandas as pd
import pytest

from microtubule_simulator.config import SimulatorConfig
from microtubule_simulator.simulator import simulate_trajectory


REQUIRED_COLUMNS = {
    "trajectory_id",
    "time_min",
    "length_um_clean",
    "length_um_observed",
    "cap_size_um",
    "gtp_tubulin_micromolar",
    "polymerization_rate_um_per_min",
    "cap_change_rate_um_per_min",
    "state",
    "event",
    "seed",
}


def test_simulation_is_reproducible() -> None:
    """The same configuration and seed must produce identical data."""

    config = SimulatorConfig(pause_rate_per_min=0.5)

    first = simulate_trajectory(config, trajectory_id="test")
    second = simulate_trajectory(config, trajectory_id="test")

    pd.testing.assert_frame_equal(first, second)


def test_output_contract_and_physical_bounds() -> None:
    """The simulator must produce a valid, physically bounded table."""

    trajectory = simulate_trajectory(
        SimulatorConfig(pause_rate_per_min=0.5)
    )

    assert REQUIRED_COLUMNS.issubset(trajectory.columns)
    assert trajectory["time_min"].is_monotonic_increasing
    assert trajectory["time_min"].is_unique

    assert (trajectory["length_um_clean"] >= 0.0).all()
    assert (trajectory["length_um_observed"] >= 0.0).all()
    assert (trajectory["cap_size_um"] >= 0.0).all()

    assert (
        trajectory["cap_size_um"]
        <= trajectory["length_um_clean"] + 1e-12
    ).all()

    assert set(trajectory["state"]).issubset(
        {"growing", "paused", "shortening"}
    )


def test_pause_and_shortening_follow_model_rates() -> None:
    """Pause and shortening durations should match their equations."""

    config = SimulatorConfig(pause_rate_per_min=0.5)
    trajectory = simulate_trajectory(config)

    events = trajectory.loc[trajectory["event"] != "none"]

    pause = events.loc[events["event"] == "pause"].iloc[0]
    catastrophe = events.loc[
        events["event"] == "catastrophe"
    ].iloc[0]
    depolymerized = events.loc[
        events["event"] == "depolymerized"
    ].iloc[0]

    simulated_pause_duration = (
        catastrophe["time_min"] - pause["time_min"]
    )
    expected_pause_duration = (
        pause["cap_size_um"]
        / config.hydrolysis_rate_um_per_min
    )

    assert np.isclose(
        simulated_pause_duration,
        expected_pause_duration,
        atol=config.dt_min,
    )

    simulated_shortening_duration = (
        depolymerized["time_min"]
        - catastrophe["time_min"]
    )
    expected_shortening_duration = (
        catastrophe["length_um_clean"]
        / config.shortening_rate_um_per_min
    )

    assert np.isclose(
        simulated_shortening_duration,
        expected_shortening_duration,
        atol=config.dt_min,
    )


def test_invalid_configuration_is_rejected() -> None:
    """Invalid numerical or biological parameters must fail early."""

    with pytest.raises(ValueError):
        SimulatorConfig(dt_min=0.0)

    with pytest.raises(ValueError):
        SimulatorConfig(shortening_rate_um_per_min=-1.0)

    with pytest.raises(ValueError):
        SimulatorConfig(pause_exit_mode="invalid")