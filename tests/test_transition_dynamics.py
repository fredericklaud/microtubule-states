"""Tests for supplementary classification and event-detection diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import analyze_transition_dynamics as diagnostic
from analyze_microtubule_models import measures, source_paths


def test_balanced_accuracy_and_multiclass_mcc_match_sklearn():
    actual = np.array(["growing", "growing", "paused", "paused", "shortening", "shortening"])
    predicted = np.array(["growing", "paused", "paused", "shortening", "shortening", "growing"])
    counts = diagnostic.confusion_matrix(actual, predicted)
    ba, mcc = diagnostic.balanced_accuracy_mcc(counts)
    assert ba == pytest.approx(balanced_accuracy_score(actual, predicted))
    assert mcc == pytest.approx(matthews_corrcoef(actual, predicted))
    sampled = np.stack([counts, counts])
    ba_many, mcc_many = diagnostic.balanced_accuracy_mcc(sampled)
    np.testing.assert_array_equal(ba_many, [ba, ba])
    np.testing.assert_array_equal(mcc_many, [mcc, mcc])


def test_transitions_and_neighborhood_exclude_first_sample_and_merge_overlaps():
    true = np.array(["growing", "growing", "paused", "paused", "shortening"])
    assert diagnostic.change_positions(true).tolist() == [2, 4]
    assert diagnostic.near_transition_mask(true, 1).tolist() == [False, True, True, True, True]
    assert diagnostic.near_transition_mask(np.array(["paused"] * 5), 3).sum() == 0


def test_event_matching_requires_exact_type_and_nearest_one_to_one():
    truth = [(2, 0.02, "growing_to_shortening"), (8, 0.08, "shortening_to_growing")]
    predicted = [
        (3, 0.03, "growing_to_shortening"),
        (4, 0.04, "growing_to_shortening"),
        (8, 0.08, "shortening_to_paused"),
    ]
    tp, fp, fn, delays = diagnostic.event_matches(truth, predicted, 2, "all_exact")
    assert (tp, fp, fn) == (1, 2, 1)
    assert delays == pytest.approx([0.6])
    assert diagnostic.event_matches(truth, predicted, 2, "any_change")[:3] == (2, 1, 0)
    assert diagnostic.event_matches(truth, predicted, 2, "catastrophe")[:3] == (1, 1, 0)
    with pytest.raises(ValueError, match="nonnegative"):
        diagnostic.event_matches(truth, predicted, -1, "all_exact")


def test_absent_event_handling_is_not_perfect_score():
    no_events = diagnostic.event_scores(0, 0, 0)
    assert np.isnan(no_events["precision"])
    assert np.isnan(no_events["recall"])
    assert np.isnan(no_events["f1"])
    false_alarm = diagnostic.event_scores(0, 2, 0)
    assert false_alarm["precision"] == 0
    assert np.isnan(false_alarm["recall"])
    assert np.isnan(false_alarm["f1"])
    assert diagnostic.event_scores(0, 0, 2)["f1"] == 0


def test_trajectory_bootstrap_is_deterministic_and_validated():
    counts = np.ones((4, 30, 3, 3), dtype=np.int64)
    first = diagnostic.condition_confidence_intervals(counts, 200, 602)
    second = diagnostic.condition_confidence_intervals(counts, 200, 602)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="100"):
        diagnostic.condition_confidence_intervals(counts, 30, 602)


def test_end_to_end_outputs_with_same_row_contract(tmp_path: Path):
    """Mock all 16 already-trained-model outputs, including RF's state column."""
    root = tmp_path / "repo"
    identifiers = [f"mt_{i:05d}" for i in range(30)]
    n_retained = 25
    templates = {
        "A": ["growing"] * 8 + ["paused"] * 8 + ["shortening"] * 9,
        "B": ["growing"] * 7 + ["paused"] * 10 + ["shortening"] * 8,
    }
    for regime in ("A", "B"):
        dest = root / "datasets" / "literature_guided_200" / f"regime_{regime}"
        dest.mkdir(parents=True)
        manifest = {
            "split_counts": {
                "test": {
                    "trajectory_ids": identifiers,
                    "samples": (n_retained + 15) * len(identifiers),
                }
            }
        }
        (dest / "manifest.json").write_text(json.dumps(manifest))

    for source, target in diagnostic.CONDITIONS:
        for model_idx, model in enumerate(diagnostic.MODELS):
            rows = []
            for tid in identifiers:
                reference = templates[target]
                for i, true_state in enumerate(reference):
                    guessed = true_state
                    if model_idx < 3 and i == (4 + model_idx):
                        guessed = "paused"
                    rows.append({
                        "trajectory_id": tid, "time_min": round(0.15 + i * 0.01, 5),
                        "true_state": true_state, "predicted_state": guessed,
                    })
            frame = pd.DataFrame(rows)
            cm = diagnostic.confusion_matrix(frame["true_state"], frame["predicted_state"])
            score = measures(cm)
            pred_path, metric_path = source_paths(root, source, target, model)
            pred_path.parent.mkdir(parents=True, exist_ok=True)
            if model == "rf":
                frame.rename(columns={"true_state": "state"}).to_csv(pred_path, index=False)
            else:
                frame.to_csv(pred_path, index=False)
            metrics = {
                "test": {
                    "accuracy": float(score["accuracy"]),
                    "macro_f1": float(score["macro_f1"]),
                    "confusion_matrix": cm.tolist(),
                }
            }
            metric_path.write_text(json.dumps(metrics))

    output = root / "results" / "microtubule_analysis" / "enhancements"
    diagnostic.run(root, output, n_replicates=100, seed=602)
    assert len(pd.read_csv(output / "classification_additions.csv")) == 16
    assert len(pd.read_csv(output / "trajectory_metrics.csv")) == 16 * 30
    assert len(pd.read_csv(output / "transition_neighborhoods.csv")) == 16
    assert len(pd.read_csv(output / "event_by_trajectory.csv")) == 16 * 30 * 3
    assert len(pd.read_csv(output / "transition_events.csv")) == 16 * len(diagnostic.EVENT_CATEGORIES)
    assert (output / "figures" / "event_f1.pdf").is_file()
    assert (output / "report_summary.md").is_file()
    assert json.loads((output / "manifest.json").read_text())["seed"] == 602
    exact = pd.read_csv(output / "transition_events.csv").query("category == 'all_exact'")
    assert (exact["n_true_events"] == 60).all()
