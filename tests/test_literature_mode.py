from collections import Counter

from microtubule_simulator.config import SimulatorConfig
from microtubule_simulator.simulator import simulate_trajectory


def test_original_mode_is_reproducible():
    config = SimulatorConfig(
        seed=42,
        pause_rate_per_min=0.5,
    )

    df = simulate_trajectory(config)

    assert len(df) == 364

    counts = Counter(df["state"])
    assert counts["growing"] == 212
    assert counts["paused"] == 67
    assert counts["shortening"] == 85


def test_literature_mode_can_resume_growth():
    config = SimulatorConfig(
        duration_min=1.0,
        seed=42,
        pause_rate_per_min=1000.0,
        pause_exit_mode="literature",
        pause_to_growth_rate_per_min=1000.0,
        pause_to_shortening_rate_per_min=0.0,
    )

    df = simulate_trajectory(config)

    assert "resume" in set(df["event"])


def test_invalid_literature_rate_is_rejected():
    try:
        SimulatorConfig(
            pause_to_growth_rate_per_min=-1.0,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Negative rate was accepted")

def test_literature_rescue_with_negative_cap_change():
    config = SimulatorConfig(
        duration_min=0.3,
        initial_cap_um=0.01,
        pause_rate_per_min=0.0,
        rescue_rate_per_min=1000.0,
        hydrolysis_rate_um_per_min=7.0,
        shortening_rate_um_per_min=1.0,
        gtp_oscillation_amplitude_micromolar=0.0,
        gtp_noise_sd_micromolar=0.0,
        pause_exit_mode="literature",
    )

    df = simulate_trajectory(config)

    rescues = df[df["event"] == "rescue"]
    assert not rescues.empty

    assert (
        rescues["cap_change_rate_um_per_min"] < 0
    ).all()

    assert (rescues["cap_size_um"] > 0).all()
