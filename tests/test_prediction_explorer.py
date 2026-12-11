"""Focused checks for aligned, frozen four-model prediction exploration."""

from pathlib import Path

import pandas as pd
import pytest

from microtubule_simulator.prediction_explorer import (
    DISPLAY_MODELS,
    available_conditions,
    filter_predictions,
    load_comparison,
    prediction_path,
    standardize_predictions,
)
from scripts.apply_prediction_explorer import patch


def _make_files(root: Path, source: str = "A", target: str = "A") -> None:
    # Two trajectories, two observations each; deliberately unsorted.
    keys = [("t2", 0.20), ("t1", 0.10), ("t2", 0.10), ("t1", 0.20)]
    truth = ["paused", "growing", "growing", "shortening"]
    predictions = {
        "svm": ["paused", "growing", "growing", "growing"],
        "rf": ["paused", "paused", "growing", "shortening"],
        "cnn": ["paused", "growing", "growing", "shortening"],
        "lstm": ["growing", "growing", "growing", "shortening"],
    }
    for model in ("svm", "rf", "cnn", "lstm"):
        path = prediction_path(root, source, target, model)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "trajectory_id": [x[0] for x in keys],
            "time_min": [x[1] for x in keys],
            "state" if model == "rf" else "true_state": truth,
            "predicted_state": predictions[model],
        }).to_csv(path, index=False)


def test_align_four_models_and_compute_disagreements(tmp_path):
    _make_files(tmp_path)
    result = load_comparison(tmp_path, "A", "A")
    assert len(result) == 4
    assert list(result["trajectory_id"]) == ["t1", "t1", "t2", "t2"]
    assert set(DISPLAY_MODELS).issubset(result.columns)
    assert list(result["correct_models"]) == [3, 3, 4, 3]
    assert list(result["disagreement"]) == [True, True, False, True]
    assert list(result["status"]) == [
        "Models disagree", "Models disagree", "All correct", "Models disagree"
    ]


def test_filter_predictions_without_modifying_source(tmp_path):
    _make_files(tmp_path)
    frame = load_comparison(tmp_path, "A", "A")
    assert len(filter_predictions(frame, "All states", "Models disagree")) == 3
    assert len(filter_predictions(frame, "growing", "Any incorrect prediction")) == 1
    assert len(filter_predictions(frame, "All states", "All four correct")) == 1
    assert len(filter_predictions(frame, "shortening", "SVM incorrect")) == 1
    assert len(frame) == 4


def test_all_models_wrong_is_distinct_from_disagreement(tmp_path):
    _make_files(tmp_path)
    for model in ("svm", "rf", "cnn", "lstm"):
        path = prediction_path(tmp_path, "A", "A", model)
        frame = pd.read_csv(path)
        frame.loc[frame["trajectory_id"] == "t1", "predicted_state"] = "paused"
        frame.to_csv(path, index=False)
    result = load_comparison(tmp_path, "A", "A")
    row = result.query("trajectory_id == 't1' and time_min == 0.10").iloc[0]
    assert row["status"] == "All models wrong"
    assert not row["disagreement"]
    assert len(filter_predictions(result, "All states", "All four wrong")) == 2


def test_reject_mismatched_true_states(tmp_path):
    _make_files(tmp_path)
    path = prediction_path(tmp_path, "A", "A", "lstm")
    frame = pd.read_csv(path)
    frame.loc[0, "true_state"] = "shortening"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differ in trajectory, time, or actual state"):
        load_comparison(tmp_path, "A", "A")


def test_reject_mismatched_times_and_duplicates(tmp_path):
    _make_files(tmp_path)
    path = prediction_path(tmp_path, "A", "A", "rf")
    frame = pd.read_csv(path)
    frame.loc[0, "time_min"] += 0.01
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="differ in trajectory, time, or actual state"):
        load_comparison(tmp_path, "A", "A")
    frame.loc[0, "time_min"] = frame.loc[2, "time_min"]
    frame.loc[0, "trajectory_id"] = frame.loc[2, "trajectory_id"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate trajectory/time"):
        standardize_predictions(path)


def test_conditions_include_transfer_only_when_all_four_available(tmp_path):
    _make_files(tmp_path)
    assert available_conditions(tmp_path) == [("A", "A")]
    _make_files(tmp_path, "A", "B")
    assert available_conditions(tmp_path) == [("A", "A"), ("A", "B")]
    prediction_path(tmp_path, "A", "B", "rf").unlink()
    assert available_conditions(tmp_path) == [("A", "A")]


def test_patch_idempotent_and_preserves_existing_tabs():
    original = (
        "import streamlit as st\n\n"
        "from microtubule_simulator.results_display import (\n"
        "    count_test_observations,\n)\n\n"
        + 't1, t2, t3 = st.tabs(["Confusion & per-class", "Training details", "Test predictions"])'
        + "\nwith t3:\n    pass\n"
    )
    updated = patch(original)
    assert updated == patch(updated)
    assert '"Prediction Explorer"' in updated
    assert "with t3:\n    pass" in updated
    assert "with t4:\n    render_prediction_explorer(ROOT)" in updated
    compile(updated, "pages/02_ML_Results.py", "exec")


def test_patch_refuses_unknown_layout():
    with pytest.raises(ValueError, match="Unexpected ML Results page layout"):
        patch("import streamlit as st\n")
