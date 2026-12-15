"""Focused tests for paired trajectory-bootstrap analysis."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FILE = Path(__file__).resolve().parents[1] / "scripts" / "analyze_microtubule_models.py"
SPEC = importlib.util.spec_from_file_location("analyze_microtubule_models", FILE)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def test_confusion_metrics_and_bootstrap_identical_models():
    trajectory_matrix = np.array([
        [[3, 0, 0], [1, 2, 0], [0, 0, 2]],
        [[2, 1, 0], [0, 2, 0], [0, 1, 2]],
        [[3, 0, 0], [0, 3, 0], [0, 0, 3]],
    ])
    combined = trajectory_matrix.sum(axis=0)
    result = ANALYSIS.measures(combined)
    assert result["accuracy"] == pytest.approx(np.trace(combined) / combined.sum())
    assert result["paused_recall"] == pytest.approx(combined[1, 1] / combined[1].sum())
    same_models = np.stack([trajectory_matrix, trajectory_matrix])
    boot = ANALYSIS.paired_bootstrap(same_models, n_replicates=500, seed=602)
    assert np.array_equal(boot["macro_f1"][0], boot["macro_f1"][1])
    assert np.all(boot["macro_f1"][0] - boot["macro_f1"][1] == 0)


def test_strict_row_alignment():
    reference = pd.DataFrame({
        "trajectory_id": ["mt_00001", "mt_00001"],
        "time_min": [0.15, 0.16],
        "true_state": ["growing", "paused"],
        "predicted_state": ["growing", "paused"],
    })
    candidate = reference.copy()
    candidate.loc[1, "time_min"] = 0.17
    with pytest.raises(ValueError, match="identical"):
        ANALYSIS.check_same_rows(reference, candidate)
    candidate = reference.copy()
    candidate["predicted_state"] = ["paused", "growing"]
    ANALYSIS.check_same_rows(reference, candidate)


def test_rf_label_column_normalization(tmp_path):
    filename = tmp_path / "test_predictions.csv"
    pd.DataFrame({"trajectory_id": ["mt_001"], "time_min": [0.16],
                  "state": ["paused"], "predicted_state": ["growing"]}).to_csv(filename, index=False)
    result = ANALYSIS.standardize_predictions(filename)
    assert result.loc[0, "true_state"] == "paused"


def test_bootstrap_reproducible():
    counts = np.ones((4, 30, 3, 3), dtype=np.int64)
    first = ANALYSIS.paired_bootstrap(counts, 500, seed=101)
    second = ANALYSIS.paired_bootstrap(counts, 500, seed=101)
    assert np.array_equal(first["macro_f1"], second["macro_f1"])


def test_missing_true_labels_rejected(tmp_path):
    filename = tmp_path / "predictions.csv"
    pd.DataFrame({"trajectory_id": ["mt_001"], "time_min": [0.16],
                  "predicted_state": ["growing"]}).to_csv(filename, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        ANALYSIS.standardize_predictions(filename)
