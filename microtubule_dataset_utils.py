"""Pure, reusable dataset helpers for the microtubule Streamlit research app.

The simulator is deliberately imported by the UI, not by this module, so
dataset preparation can be tested independently of Streamlit.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "trajectory_id",
    "time_min",
    "length_um_clean",
    "length_um_observed",
    "state",
    "event",
    "seed",
}
STATE_ORDER = ("growing", "paused", "shortening")


def validate_trajectory(frame: pd.DataFrame, trajectory_id: str) -> None:
    """Reject malformed simulator output before incorporating it into a dataset."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{trajectory_id}: simulator returned no DataFrame rows")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{trajectory_id}: missing simulator columns: {sorted(missing)}")
    if frame["trajectory_id"].isna().any() or not frame["trajectory_id"].eq(trajectory_id).all():
        raise ValueError(f"{trajectory_id}: trajectory_id column does not match the run")
    if frame["time_min"].isna().any() or not frame["time_min"].is_monotonic_increasing:
        raise ValueError(f"{trajectory_id}: invalid or unsorted simulation time")
    invalid_states = set(frame["state"].dropna().unique()) - set(STATE_ORDER)
    if invalid_states or frame["state"].isna().any():
        raise ValueError(f"{trajectory_id}: unexpected state labels: {sorted(map(str, invalid_states))}")


def generate_batch(
    simulate_trajectory: Callable,
    config,
    n_trajectories: int,
    base_seed: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate independent, deterministic trajectories with distinct IDs/seeds.

    `config` must be the existing frozen SimulatorConfig dataclass. All
    scientific parameters except seed remain unchanged across a batch.
    """
    if n_trajectories < 3:
        raise ValueError("At least three trajectories are required for three-way splitting")
    if base_seed < 0:
        raise ValueError("base_seed must be nonnegative")

    frames: list[pd.DataFrame] = []
    summaries: list[dict] = []

    for index in range(n_trajectories):
        trajectory_id = f"mt_{index:05d}"
        trajectory_seed = base_seed + index
        run_config = replace(config, seed=trajectory_seed)
        frame = simulate_trajectory(config=run_config, trajectory_id=trajectory_id)
        validate_trajectory(frame, trajectory_id)
        if not frame["seed"].eq(trajectory_seed).all():
            raise ValueError(f"{trajectory_id}: output seed does not match configured seed")

        frames.append(frame.copy())
        states = frame["state"].value_counts()
        events = frame.loc[frame["event"].ne("none"), "event"]
        summaries.append(
            {
                "trajectory_id": trajectory_id,
                "seed": trajectory_seed,
                "samples": len(frame),
                "last_time_min": float(frame["time_min"].iloc[-1]),
                "last_event": str(frame["event"].iloc[-1]),
                "n_events": len(events),
                **{f"n_{state}": int(states.get(state, 0)) for state in STATE_ORDER},
            }
        )
        if on_progress is not None:
            on_progress(index + 1, n_trajectories)

    return pd.concat(frames, ignore_index=True), pd.DataFrame(summaries)


def split_by_trajectory(
    dataset: pd.DataFrame,
    split_seed: int = 602,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """Partition whole trajectories, never adjacent points from one trajectory."""
    if "trajectory_id" not in dataset.columns or dataset.empty:
        raise ValueError("A nonempty dataset with trajectory_id is required")
    if dataset["trajectory_id"].isna().any():
        raise ValueError("Missing trajectory_id values are not supported")
    if not all(0 < fraction < 1 for fraction in (train_fraction, validation_fraction, test_fraction)):
        raise ValueError("Training, validation, and test fractions must each lie between 0 and 1")
    if not math.isclose(train_fraction + validation_fraction + test_fraction, 1.0, abs_tol=1e-9):
        raise ValueError("Training, validation, and test fractions must total 1.0")

    ids = np.array(sorted(dataset["trajectory_id"].unique()))
    if len(ids) < 3:
        raise ValueError("Three-way splitting requires at least three trajectories")

    rng = np.random.default_rng(split_seed)
    shuffled = rng.permutation(ids)
    n = len(shuffled)
    n_train = max(1, min(n - 2, int(np.floor(n * train_fraction))))
    n_val = max(1, min(n - n_train - 1, int(np.floor(n * validation_fraction))))

    groups = {
        "train": set(shuffled[:n_train]),
        "validation": set(shuffled[n_train : n_train + n_val]),
        "test": set(shuffled[n_train + n_val :]),
    }
    splits = {
        name: dataset.loc[dataset["trajectory_id"].isin(group)].copy().reset_index(drop=True)
        for name, group in groups.items()
    }
    if any(frame.empty for frame in splits.values()):
        raise AssertionError("Every split must contain data")
    if sum(len(frame) for frame in splits.values()) != len(dataset):
        raise AssertionError("Dataset rows were lost or duplicated during splitting")
    return splits


def state_distribution(dataset: pd.DataFrame) -> pd.DataFrame:
    """Sample-based proportions; trajectories of unequal length have unequal weight."""
    counts = dataset["state"].value_counts()
    total = len(dataset)
    return pd.DataFrame(
        {
            "state": STATE_ORDER,
            "samples": [int(counts.get(state, 0)) for state in STATE_ORDER],
            "fraction": [float(counts.get(state, 0)) / total if total else 0 for state in STATE_ORDER],
        }
    )


def csv_bytes(frame: pd.DataFrame) -> bytes:
    """Use one byte representation for downloads and manifest checksums."""
    return frame.to_csv(index=False, float_format="%.12g", lineterminator="\n").encode("utf-8")


def create_manifest(
    config,
    base_seed: int,
    split_seed: int,
    dataset: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    csv_payloads: dict[str, bytes],
    requested_ratios: dict[str, float] | None = None,
) -> bytes:
    """Record settings, group membership, state totals, and export fingerprints."""
    ratios = requested_ratios or {"train": 0.70, "validation": 0.15, "test": 0.15}
    if set(ratios) != {"train", "validation", "test"} or not math.isclose(sum(ratios.values()), 1.0, abs_tol=1e-9):
        raise ValueError("Manifest ratios must include train, validation, and test and total 1.0")
    manifest = {
        "schema_version": "microtubule_streamlit_dataset_v0.1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "simulator_config_base": asdict(config),
        "trajectory_seed_rule": "seed = base_seed + zero_based_trajectory_index",
        "base_seed": base_seed,
        "split_seed": split_seed,
        "split_method": "deterministic random permutation of complete trajectory IDs",
        "requested_trajectory_ratios": ratios,
        "n_trajectories": int(dataset["trajectory_id"].nunique()),
        "n_samples": len(dataset),
        "split_counts": {
            name: {
                "trajectories": int(frame["trajectory_id"].nunique()),
                "samples": len(frame),
                "trajectory_ids": sorted(frame["trajectory_id"].unique().tolist()),
                "state_samples": {
                    str(state): int(count)
                    for state, count in frame["state"].value_counts().sort_index().items()
                },
            }
            for name, frame in splits.items()
        },
        "export_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in csv_payloads.items()},
    }
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
