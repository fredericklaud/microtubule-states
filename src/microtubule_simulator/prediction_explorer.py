"""Align and inspect existing held-out predictions from four frozen classifiers.

No fitting, inference, or mutation of recorded experiment results occurs here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("svm", "rf", "cnn", "lstm")
STATES = ("growing", "paused", "shortening")
CONDITIONS = (("A", "A"), ("B", "B"), ("A", "B"), ("B", "A"))
DISPLAY_MODELS = tuple(model.upper() for model in MODELS)
KEYS = ["trajectory_id", "time_min", "actual_state"]


def prediction_path(root: Path, source: str, target: str, model: str) -> Path:
    """Resolve previously saved predictions without selecting model checkpoints."""
    if model not in MODELS or source not in {"A", "B"} or target not in {"A", "B"}:
        raise ValueError("Unexpected source, target, or model")
    if model == "rf":
        folder = (
            root / "results" / "rf_two_regimes" / f"regime_{source}"
            if source == target
            else root / "results" / "rf_two_regimes" / f"transfer_{source}_to_{target}"
        )
    else:
        folder = (
            root / "results" / "microtubule_ml" / f"regime_{source}" / model
            if source == target
            else root / "results" / "microtubule_ml" / "cross_regime"
            / f"{source}_to_{target}" / model
        )
    return folder / "test_predictions.csv"


def available_conditions(root: Path) -> list[tuple[str, str]]:
    """Show only conditions with all four stored prediction files."""
    return [
        (source, target)
        for source, target in CONDITIONS
        if all(prediction_path(root, source, target, model).is_file() for model in MODELS)
    ]


def standardize_predictions(path: Path) -> pd.DataFrame:
    """Handle RF's `state` and neural/SVM's `true_state` schemas."""
    frame = pd.read_csv(path)
    if "true_state" not in frame and "state" in frame:
        frame = frame.rename(columns={"state": "true_state"})
    required = {"trajectory_id", "time_min", "true_state", "predicted_state"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: missing columns {sorted(required - set(frame.columns))}")
    frame = frame[["trajectory_id", "time_min", "true_state", "predicted_state"]].copy()
    if frame.empty or frame.isna().any().any():
        raise ValueError(f"{path}: empty file or missing values")
    frame["trajectory_id"] = frame["trajectory_id"].astype(str)
    frame["time_min"] = pd.to_numeric(frame["time_min"], errors="raise")
    if not np.isfinite(frame["time_min"].to_numpy()).all():
        raise ValueError(f"{path}: non-finite time values")
    if frame.duplicated(["trajectory_id", "time_min"]).any():
        raise ValueError(f"{path}: duplicate trajectory/time observations")
    for column in ("true_state", "predicted_state"):
        if not set(frame[column]).issubset(STATES):
            raise ValueError(f"{path}: unexpected state in {column}")
    return (
        frame.rename(columns={"true_state": "actual_state"})
        .sort_values(["trajectory_id", "time_min"], kind="stable")
        .reset_index(drop=True)
    )


def load_comparison(root: Path, source: str, target: str) -> pd.DataFrame:
    """Read four models; fail rather than silently joining misaligned observations."""
    aligned = None
    for model in MODELS:
        path = prediction_path(root, source, target, model)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {model.upper()} predictions: {path}")
        frame = standardize_predictions(path)
        if aligned is None:
            aligned = frame[KEYS].copy()
        elif not aligned[KEYS].equals(frame[KEYS]):
            raise ValueError(
                f"{model.upper()} predictions differ in trajectory, time, or actual state "
                "from the other models. No comparison was made."
            )
        aligned[model.upper()] = frame["predicted_state"].to_numpy()

    if aligned is None:
        raise ValueError("No prediction data were loaded")
    correct = aligned[list(DISPLAY_MODELS)].eq(aligned["actual_state"], axis=0)
    aligned["correct_models"] = correct.sum(axis=1).astype(int)
    aligned["any_error"] = ~correct.all(axis=1)
    aligned["disagreement"] = aligned[list(DISPLAY_MODELS)].nunique(axis=1) > 1
    aligned["status"] = np.select(
        [~aligned["any_error"], ~aligned["disagreement"]],
        ["All correct", "All models wrong"],
        default="Models disagree",
    )
    return aligned


def filter_predictions(
    frame: pd.DataFrame, actual_state: str, focus: str
) -> pd.DataFrame:
    """Restrict a single-trajectory display; leave source results unchanged."""
    if actual_state != "All states":
        if actual_state not in STATES:
            raise ValueError(f"Unknown actual-state filter: {actual_state}")
        frame = frame.loc[frame["actual_state"] == actual_state]
    if focus == "All observations":
        return frame.copy()
    if focus == "Any incorrect prediction":
        mask = frame["any_error"]
    elif focus == "Models disagree":
        mask = frame["disagreement"]
    elif focus == "All four correct":
        mask = ~frame["any_error"]
    elif focus == "All four wrong":
        mask = frame["correct_models"] == 0
    elif focus.endswith(" incorrect") and focus.removesuffix(" incorrect") in DISPLAY_MODELS:
        model = focus.removesuffix(" incorrect")
        mask = frame[model] != frame["actual_state"]
    else:
        raise ValueError(f"Unknown prediction filter: {focus}")
    return frame.loc[mask].copy()
