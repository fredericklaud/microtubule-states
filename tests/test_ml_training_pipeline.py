"""Focused tests for causal features and temporal-window boundaries."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("train_microtubule_models", ROOT / "scripts" / "train_microtubule_models.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample_frame():
    return pd.DataFrame({
        "trajectory_id": ["a"] * 5 + ["b"] * 5,
        "time_min": [0.0, 0.01, 0.02, 0.03, 0.04] * 2,
        "length_um_observed": [1, 2, 3, 4, 5, 100, 99, 98, 97, 96],
        "state": ["growing"] * 5 + ["shortening"] * 5,
    })


def test_causal_features_do_not_depend_on_future():
    original = sample_frame()
    before = module.observed_features(original)
    changed = original.copy()
    changed.loc[4, "length_um_observed"] = 9999
    after = module.observed_features(changed)
    np.testing.assert_allclose(before.iloc[:4], after.iloc[:4])
    np.testing.assert_allclose(before.iloc[5:], after.iloc[5:])


def test_windows_do_not_cross_trajectory_boundaries():
    df = sample_frame()
    features = np.asarray(df[["length_um_observed"]], dtype=np.float32)
    windows = module.make_windows(features, df, window=3)
    assert windows.shape == (6, 3, 1)
    np.testing.assert_allclose(windows[2, :, 0], [3, 4, 5])
    np.testing.assert_allclose(windows[3, :, 0], [100, 99, 98])
    assert module.valid_endpoint_mask(df, 3).sum() == len(windows)
