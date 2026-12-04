#!/usr/bin/env python3
"""Verify the two released datasets and their manifest-defined splits.

Uses the Python standard library only. Run from the repository root:
    python scripts/verify_literature_datasets.py
"""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "literature_guided_200"
EXPECTED_RATES = {"A": 0.5, "B": 2.64}
REQUIRED_STATES = {"growing", "paused", "shortening"}


def verify(regime):
    folder = DATA / f"regime_{regime}"
    csv_path = folder / "trajectories.csv"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256()
    with csv_path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(block)
    assert sha.hexdigest() == manifest["export_sha256"]["all"], f"{regime}: SHA mismatch"
    assert manifest["base_seed"] == 1000 and manifest["split_seed"] == 602
    assert manifest["n_trajectories"] == 200
    assert manifest["simulator_config_base"]["pause_exit_mode"] == "literature"
    assert manifest["simulator_config_base"]["rescue_rate_per_min"] == EXPECTED_RATES[regime]

    groups = {k: set(v["trajectory_ids"]) for k, v in manifest["split_counts"].items()}
    assert {k: len(v) for k, v in groups.items()} == {"train": 140, "validation": 30, "test": 30}
    assert all(not (groups[a] & groups[b]) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")))
    all_ids = set.union(*groups.values())
    assert len(all_ids) == 200

    rows = 0
    seen_ids = set()
    seen_states = set()
    split_counts = {k: 0 for k in groups}
    last_time = {}
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows += 1
            ident = row["trajectory_id"]
            assert ident in all_ids, f"{regime}: unknown trajectory {ident}"
            seen_ids.add(ident)
            seen_states.add(row["state"])
            assert int(row["seed"]) == 1000 + int(ident.rsplit("_", 1)[1]), f"{regime}: bad seed"
            t = float(row["time_min"])
            if ident in last_time:
                assert t > last_time[ident], f"{regime}: nonincreasing time {ident}"
            last_time[ident] = t
            for split, ids in groups.items():
                if ident in ids:
                    split_counts[split] += 1
                    break
    assert rows == manifest["n_samples"]
    assert seen_ids == all_ids
    assert seen_states == REQUIRED_STATES
    for split, count in split_counts.items():
        assert count == manifest["split_counts"][split]["samples"]
    print(f"Regime {regime}: PASS | {rows:,} rows | {len(seen_ids)} trajectories | SHA-256 verified")
    return groups


if __name__ == "__main__":
    a = verify("A")
    b = verify("B")
    assert all(a[split] == b[split] for split in a), "Regimes have different trajectory splits"
    print("PASS | matched train/validation/test trajectory IDs across both regimes")
