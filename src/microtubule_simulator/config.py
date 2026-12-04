"""Configuration for the trajectory-level microtubule simulator."""

from dataclasses import dataclass
from typing import Literal

PauseExitMode = Literal["paper", "observable", "literature"]


@dataclass(frozen=True)
class SimulatorConfig:
    """Biological and numerical parameters for one simulation.

    The defaults use baseline parameters from Amoah-Darko and White
    where directly applicable. The GTP oscillation is a reduced
    trajectory-level approximation of the population-level free-tubulin
    dynamics in the full PDE/ODE model.
    """

    # Numerical settings
    duration_min: float = 15.0
    dt_min: float = 0.01
    seed: int = 42

    # Initial microtubule state
    initial_length_um: float = 0.5
    initial_cap_um: float = 0.2

    # Paper-derived biological parameters
    critical_tubulin_micromolar: float = 2.0
    growth_alpha_um_per_min_per_micromolar: float = 2.5
    hydrolysis_rate_um_per_min: float = 6.0
    shortening_rate_um_per_min: float = 20.0
    pause_rate_per_min: float = 0.1
    rescue_rate_per_min: float = 0.136
    
    # Experimental pause-exit rates from Grigoriev et al. (2006)
    # Swiss 3T3 fibroblasts, control condition
    pause_to_growth_rate_per_min: float = 2.1
    pause_to_shortening_rate_per_min: float = 0.9

    # Reduced representation of time-varying free GTP-tubulin
    mean_gtp_tubulin_micromolar: float = 4.4
    gtp_oscillation_amplitude_micromolar: float = 1.2
    gtp_oscillation_period_min: float = 4.0
    gtp_noise_sd_micromolar: float = 0.05
    gtp_phase_rad: float = 0.0

    # Observation model
    measurement_noise_sd_um: float = 0.05

    # "paper": pause -> complete depolymerization
    # "observable": pause -> shortening
    pause_exit_mode: PauseExitMode = "observable"

    def __post_init__(self) -> None:
        """Reject invalid configurations before simulation begins."""

        positive_values = {
            "duration_min": self.duration_min,
            "dt_min": self.dt_min,
            "initial_length_um": self.initial_length_um,
            "growth_alpha_um_per_min_per_micromolar":
                self.growth_alpha_um_per_min_per_micromolar,
            "hydrolysis_rate_um_per_min":
                self.hydrolysis_rate_um_per_min,
            "shortening_rate_um_per_min":
                self.shortening_rate_um_per_min,
            "gtp_oscillation_period_min":
                self.gtp_oscillation_period_min,
        }

        for name, value in positive_values.items():
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero.")

        nonnegative_values = {
            "initial_cap_um": self.initial_cap_um,
            "critical_tubulin_micromolar":
                self.critical_tubulin_micromolar,
            "pause_rate_per_min": self.pause_rate_per_min,
            "rescue_rate_per_min": self.rescue_rate_per_min,
            "mean_gtp_tubulin_micromolar":
                self.mean_gtp_tubulin_micromolar,
            "gtp_oscillation_amplitude_micromolar":
                self.gtp_oscillation_amplitude_micromolar,
            "gtp_noise_sd_micromolar":
                self.gtp_noise_sd_micromolar,
            "measurement_noise_sd_um":
                self.measurement_noise_sd_um,
            "pause_to_growth_rate_per_min":
                self.pause_to_growth_rate_per_min,
            "pause_to_shortening_rate_per_min":
                self.pause_to_shortening_rate_per_min,
        }

        for name, value in nonnegative_values.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")

        if self.dt_min > self.duration_min:
            raise ValueError("dt_min cannot exceed duration_min.")
        
        if self.pause_exit_mode not in {
            "paper", "observable", "literature"
        }:
            raise ValueError(
                "pause_exit_mode must be 'paper', "
                "'observable', or 'literature'."
            )
