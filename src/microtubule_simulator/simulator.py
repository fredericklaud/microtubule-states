"""Trajectory-level stochastic microtubule simulator."""

from __future__ import annotations

from math import exp, pi, sin

import numpy as np
import pandas as pd

from microtubule_simulator.config import SimulatorConfig

STATES = {"growing", "paused", "shortening"}
# EVENTS = {"none", "pause", "catastrophe", "rescue", "depolymerized"}
EVENTS = {
    "none",
    "pause",
    "resume",
    "catastrophe",
    "rescue",
    "depolymerized",
}


def _event_occurs(
    rate_per_min: float,
    dt_min: float,
    rng: np.random.Generator,
) -> bool:
    """Sample a continuous-time event over one finite time step."""

    if rate_per_min <= 0:
        return False

    probability = 1.0 - exp(-rate_per_min * dt_min)
    return bool(rng.random() < probability)


def _gtp_concentration(
    time_min: float,
    phase: float,
    config: SimulatorConfig,
    rng: np.random.Generator,
) -> float:
    """Return the reduced time-varying free GTP-tubulin concentration."""

    oscillation = (
        config.gtp_oscillation_amplitude_micromolar
        * sin(
            (2.0 * pi * time_min / config.gtp_oscillation_period_min)
            + phase
        )
    )
    noise = rng.normal(0.0, config.gtp_noise_sd_micromolar)

    return max(
        0.0,
        config.mean_gtp_tubulin_micromolar + oscillation + noise,
    )


def _polymerization_rate(
    gtp_concentration: float,
    config: SimulatorConfig,
) -> float:
    """Calculate the paper's concentration-dependent growth rate."""

    if gtp_concentration <= config.critical_tubulin_micromolar:
        return 0.0

    return (
        config.growth_alpha_um_per_min_per_micromolar
        * (
            gtp_concentration
            - config.critical_tubulin_micromolar
        )
    )


def simulate_trajectory(
    config: SimulatorConfig | None = None,
    trajectory_id: str = "mt_0000",
) -> pd.DataFrame:
    """Simulate one labeled microtubule length-history trajectory.

    The state recorded at each noninitial sample is the state responsible
    for the length change during the interval ending at that sample.
    An event marks a transition that occurs at the end of that interval.
    """

    if config is None:
        config = SimulatorConfig()

    rng = np.random.default_rng(config.seed)
    # phase = rng.uniform(0.0, 2.0 * pi)
    phase = config.gtp_phase_rad

    times = list(
        np.arange(
            0.0,
            config.duration_min,
            config.dt_min,
            dtype=float,
        )
    )

    if not times or not np.isclose(times[-1], config.duration_min):
        times.append(config.duration_min)

    state = "growing"
    length_um = config.initial_length_um
    cap_um = min(config.initial_cap_um, length_um)

    records: list[dict[str, object]] = []

    initial_gtp = _gtp_concentration(0.0, phase, config, rng)
    initial_growth_rate = _polymerization_rate(initial_gtp, config)
    initial_cap_rate = (
        initial_growth_rate - config.hydrolysis_rate_um_per_min
    )

    records.append(
        {
            "trajectory_id": trajectory_id,
            "time_min": 0.0,
            "length_um_clean": length_um,
            "length_um_observed": max(
                0.0,
                length_um
                + rng.normal(0.0, config.measurement_noise_sd_um),
            ),
            "cap_size_um": cap_um,
            "gtp_tubulin_micromolar": initial_gtp,
            "polymerization_rate_um_per_min": initial_growth_rate,
            "cap_change_rate_um_per_min": initial_cap_rate,
            "state": state,
            "event": "none",
            "seed": config.seed,
        }
    )

    previous_time = 0.0

    for time_min in times[1:]:
        step_dt = time_min - previous_time
        previous_time = time_min

        active_state = state
        event = "none"

        gtp_concentration = _gtp_concentration(
            time_min,
            phase,
            config,
            rng,
        )
        growth_rate = _polymerization_rate(
            gtp_concentration,
            config,
        )
        cap_change_rate = (
            growth_rate - config.hydrolysis_rate_um_per_min
        )

        if active_state == "growing":
            length_um += growth_rate * step_dt
            cap_um += cap_change_rate * step_dt
            cap_um = min(length_um, max(0.0, cap_um))

            if cap_um <= 0.0 and cap_change_rate < 0.0:
                state = "shortening"
                event = "catastrophe"

            elif _event_occurs(
                config.pause_rate_per_min,
                step_dt,
                rng,
            ):
                state = "paused"
                event = "pause"

        elif active_state == "paused":
            cap_um = max(
                0.0,
                cap_um
                - config.hydrolysis_rate_um_per_min * step_dt,
            )

            if config.pause_exit_mode == "literature":
                growth_exit = config.pause_to_growth_rate_per_min
                shortening_exit = (
                    config.pause_to_shortening_rate_per_min
                )
                total_exit = growth_exit + shortening_exit

                if _event_occurs(total_exit, step_dt, rng):
                    if rng.random() < growth_exit / total_exit:
                        state = "growing"
                        event = "resume"
                    else:
                        state = "shortening"
                        event = "catastrophe"

            elif cap_um <= 0.0:
                if config.pause_exit_mode == "paper":
                    length_um = 0.0
                    event = "depolymerized"
                else:
                    state = "shortening"
                    event = "catastrophe"

        elif active_state == "shortening":
            cap_um = 0.0
            length_um = max(
                0.0,
                length_um
                - config.shortening_rate_um_per_min * step_dt,
            )

            if length_um <= 0.0:
                event = "depolymerized"

            elif (
                (
                    config.pause_exit_mode == "literature"
                    and growth_rate > 0.0
                )
                or cap_change_rate >= 0.0
            ) and _event_occurs(
                config.rescue_rate_per_min,
                step_dt,
                rng,
            ):
                state = "growing"
                event = "rescue"

                if config.pause_exit_mode == "literature":
                    # Empirical cap reformation after rescue.
                    cap_um = min(
                        length_um,
                        max(
                            config.initial_cap_um,
                            growth_rate * step_dt,
                        ),
                    )

        else:
            raise RuntimeError(f"Unknown simulator state: {active_state}")

        observed_length = max(
            0.0,
            length_um
            + rng.normal(0.0, config.measurement_noise_sd_um),
        )

        records.append(
            {
                "trajectory_id": trajectory_id,
                "time_min": time_min,
                "length_um_clean": length_um,
                "length_um_observed": observed_length,
                "cap_size_um": cap_um,
                "gtp_tubulin_micromolar": gtp_concentration,
                "polymerization_rate_um_per_min": growth_rate,
                "cap_change_rate_um_per_min": cap_change_rate,
                "state": active_state,
                "event": event,
                "seed": config.seed,
            }
        )

        if event == "depolymerized":
            break

    result = pd.DataFrame.from_records(records)

    if not set(result["state"]).issubset(STATES):
        raise RuntimeError("Simulation produced an invalid state label.")

    if not set(result["event"]).issubset(EVENTS):
        raise RuntimeError("Simulation produced an invalid event label.")

    return result