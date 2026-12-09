"""Protect frozen cross-regime evaluation and endpoint feature alignment."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
# The standalone evaluator imports the trainer feature definitions from scripts/.
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location(
    "evaluate_cross_regime", ROOT / "scripts" / "evaluate_cross_regime.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def manifests():
    ids = {"train": ["mt_00001"], "validation": ["mt_00002"], "test": ["mt_00000"]}
    return {
        "base_seed": 1000,
        "split_seed": 602,
        "export_sha256": {"all": "dataset-hash"},
        "split_counts": {key: {"trajectory_ids": value} for key, value in ids.items()},
    }


def metadata():
    return {
        "model": "cnn", "regime": "A", "dataset_source_sha256": "dataset-hash",
        "split_seed": 602, "features": list(module.FEATURES),
        "states": list(module.STATES), "window_samples": 3,
    }


def test_accepts_aligned_trajectory_groups():
    assert module.check_run("A", "B", "cnn", metadata(), manifests(), manifests()) == 3


def test_rejects_leakage_between_source_train_and_target_test():
    target = manifests()
    target["split_counts"]["test"]["trajectory_ids"] = ["mt_00001"]
    with pytest.raises(ValueError, match="membership|overlap"):
        module.check_run("A", "B", "cnn", metadata(), manifests(), target)


def test_rejects_changed_feature_contract():
    saved = metadata()
    saved["features"] = ["state"]
    with pytest.raises(ValueError, match="feature contract"):
        module.check_run("A", "B", "cnn", saved, manifests(), manifests())


def test_target_scaler_not_fitted_and_windows_causal():
    frame = pd.DataFrame({
        "trajectory_id": ["a"] * 4 + ["b"] * 4,
        "time_min": [0.0, 0.01, 0.02, 0.03] * 2,
        "length_um_observed": [0.5, 0.6, 0.7, 0.8, 1.0, 0.9, 0.8, 0.7],
        "state": ["growing"] * 4 + ["shortening"] * 4,
    })
    original = module.observed_features(frame).to_numpy(np.float32)
    scaler = StandardScaler().fit(original[:4])
    mean_before, scale_before = scaler.mean_.copy(), scaler.scale_.copy()
    x, y, mask = module.target_inputs(frame, scaler, "cnn", window=3)
    assert x.shape == (4, 3, len(module.FEATURES))
    assert len(y) == mask.sum() == 4
    np.testing.assert_allclose(scaler.mean_, mean_before)
    np.testing.assert_allclose(scaler.scale_, scale_before)
    np.testing.assert_allclose(x[1, -1], scaler.transform(original)[3])
    np.testing.assert_allclose(x[2, 0], scaler.transform(original)[4])
