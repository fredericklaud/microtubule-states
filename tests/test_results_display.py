"""Regression checks for both dashboard metrics formats."""

from microtubule_simulator.results_display import (
    count_test_observations,
    report_rows,
    states_for,
)

STATES = ["growing", "paused", "shortening"]
MATRIX = [[2, 1, 0], [0, 2, 1], [0, 1, 1]]


def test_random_forest_schema():
    metrics = {
        "n_test_samples": 8,
        "test": {
            "macro_f1": 0.88,
            "confusion_matrix": MATRIX,
            "per_state": {
                name: {"precision": 0.8, "recall": 0.7, "f1-score": 0.75}
                for name in STATES
            },
        },
    }
    assert states_for(metrics) == STATES
    assert count_test_observations(metrics) == 8
    assert [r["support"] for r in report_rows(metrics)] == [3, 3, 2]


def test_existing_training_schema():
    metrics = {
        "states": STATES,
        "sample_counts": {"test": 8},
        "test": {
            "confusion_matrix": MATRIX,
            "classification_report": {
                name: {
                    "precision": 0.9,
                    "recall": 0.8,
                    "f1-score": 0.85,
                    "support": [3, 3, 2][i],
                }
                for i, name in enumerate(STATES)
            },
        },
    }
    assert count_test_observations(metrics) == 8
    assert report_rows(metrics)[1]["f1-score"] == 0.85


def test_cross_regime_test_count():
    metrics = {
        "target_test_observations": 8902,
        "test": {"confusion_matrix": MATRIX},
    }
    assert count_test_observations(metrics) == 8902
