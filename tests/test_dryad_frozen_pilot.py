"""Small checks for the exploratory Dryad preprocessing and label safety."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_dryad_frozen_pilot.py"
spec = importlib.util.spec_from_file_location("run_dryad_frozen_pilot", SCRIPT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def sample_raw(duration_seconds=24):
    t = np.arange(0, duration_seconds, 0.005)
    return pd.DataFrame({"timewave": t, "sR": t * 10, "sFi": np.ones(len(t)) * 2})


def test_bins_match_simulator_time_grid():
    out = pilot.resample_trace(sample_raw(), "test_1")
    assert len(out) == 40
    assert np.allclose(np.diff(out.time_min), 0.01)
    assert out.length_um_observed.iloc[0] == pytest.approx(0.5)
    assert out.displacement_um.iloc[-1] > 0
    assert out.force_pN.iloc[0] == 2


def test_no_future_bins_are_used_in_first_prediction():
    out1 = pilot.resample_trace(sample_raw(24), "test_1")
    extended = sample_raw(25)
    extended.loc[extended.timewave >= 24, "sR"] += 1000
    out2 = pilot.resample_trace(extended, "test_1")
    pd.testing.assert_frame_equal(out1, out2.iloc[:len(out1)].reset_index(drop=True))


def test_reject_wrong_time_units():
    df = sample_raw()
    df["timewave"] *= 100
    with pytest.raises(ValueError, match="sampling interval"):
        pilot.resample_trace(df, "test")


def test_rf_class_map_rejects_numeric_labels():
    with pytest.raises(ValueError, match="not explicit state strings"):
        pilot.map_rf_classes(np.array([0, 1, 2]))
    assert pilot.map_rf_classes(np.array(["paused", "growing"])).tolist() == ["paused", "growing"]


def test_trace_selection_is_deterministic(tmp_path):
    for pattern, count in pilot.SELECTION:
        for index in range(count):
            (tmp_path / f"{pattern}_{index}.csv").touch()
    first = pilot.select_traces(tmp_path)
    assert first == pilot.select_traces(tmp_path)
    assert len(first) == 5
