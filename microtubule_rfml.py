"""Random Forest classification helpers for microtubule state identification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

FEATURE_COLUMNS = [
    "length_um_observed",
    "velocity_um_per_min",
    "previous_velocity_um_per_min",
    "rolling_mean_velocity_um_per_min",
    "rolling_std_velocity_um_per_min",
]
TARGET_COLUMN = "state"
STATE_ORDER = ["growing", "paused", "shortening"]


def extract_features(frame: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Extract backward-looking features within each trajectory.

    Keeps trajectory IDs and target labels; removes rows with undefined features.
    The rolling window is measured in samples, not minutes.
    """
    required = {"trajectory_id", "time_min", "length_um_observed", TARGET_COLUMN}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if window < 2:
        raise ValueError("window must be at least 2")

    df = frame.sort_values(["trajectory_id", "time_min"]).copy()
    grouped = df.groupby("trajectory_id", sort=False)

    dt = grouped["time_min"].diff()
    dlength = grouped["length_um_observed"].diff()
    df["velocity_um_per_min"] = dlength / dt.where(dt > 0)

    velocity_group = df.groupby("trajectory_id", sort=False)["velocity_um_per_min"]
    df["previous_velocity_um_per_min"] = velocity_group.shift(1)
    df["rolling_mean_velocity_um_per_min"] = velocity_group.transform(
        lambda s: s.rolling(window, min_periods=2).mean()
    )
    df["rolling_std_velocity_um_per_min"] = velocity_group.transform(
        lambda s: s.rolling(window, min_periods=2).std(ddof=0)
    )

    needed = FEATURE_COLUMNS + [TARGET_COLUMN]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    return df.reset_index(drop=True)


def train_random_forest(
    train_frame: pd.DataFrame,
    *,
    n_estimators: int = 300,
    max_depth: int | None = None,
    min_samples_leaf: int = 2,
    random_state: int = 602,
) -> RandomForestClassifier:
    """Fit a Random Forest using only the designated training split."""
    if train_frame.empty:
        raise ValueError("Training split is empty")
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(train_frame.columns)
    if missing:
        raise ValueError(f"Missing training columns: {sorted(missing)}")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(train_frame[FEATURE_COLUMNS], train_frame[TARGET_COLUMN])
    return model


def evaluate_model(
    model: RandomForestClassifier,
    frame: pd.DataFrame,
) -> dict:
    """Evaluate a fitted model on a held-out split."""
    if frame.empty:
        raise ValueError("Evaluation split is empty")

    y_true = frame[TARGET_COLUMN]
    y_pred = model.predict(frame[FEATURE_COLUMNS])

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, labels=STATE_ORDER, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, labels=STATE_ORDER, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, labels=STATE_ORDER, average="macro", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=STATE_ORDER),
        "classification_report": classification_report(
            y_true, y_pred, labels=STATE_ORDER, zero_division=0, output_dict=True
        ),
        "feature_importance": pd.DataFrame(
            {"feature": FEATURE_COLUMNS, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False).reset_index(drop=True),
    }
