#!/usr/bin/env python3
"""Create verified train/validation/test CSVs from the complete datasets.

Run from any directory: python scripts/materialize_literature_splits.py
Uses only the standard library. Does not change source CSVs or manifests.
"""

import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "datasets" / "literature_guided_200"
SPLITS = ("train", "validation", "test")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    if not DATA.is_dir():
        raise SystemExit(f"Missing datasets directory: {DATA}")
    # All six outputs are checked before anything is installed.
    with tempfile.TemporaryDirectory(prefix=".splits_tmp_", dir=DATA) as temp:
        stage = Path(temp)
        pending = []
        assignment_by_regime = {}
        for regime in ("A", "B"):
            folder = DATA / f"regime_{regime}"
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            source = folder / "trajectories.csv"
            if sha256(source) != manifest["export_sha256"]["all"]:
                raise ValueError(f"Regime {regime}: complete CSV differs from manifest SHA-256")
            if manifest["n_trajectories"] != 200 or manifest["base_seed"] != 1000:
                raise ValueError(f"Regime {regime}: not the expected 200-trajectory dataset")
            assignments = {
                split: set(manifest["split_counts"][split]["trajectory_ids"])
                for split in SPLITS
            }
            if [len(assignments[x]) for x in SPLITS] != [140, 30, 30]:
                raise ValueError(f"Regime {regime}: unexpected trajectory split sizes")
            if (assignments["train"] & assignments["validation"]
                    or assignments["train"] & assignments["test"]
                    or assignments["validation"] & assignments["test"]):
                raise ValueError(f"Regime {regime}: overlapping trajectory splits")
            assignment_by_regime[regime] = assignments
            id_to_split = {
                trajectory_id: split
                for split, ids in assignments.items()
                for trajectory_id in ids
            }
            count = dict.fromkeys(SPLITS, 0)
            staged = {split: stage / f"regime_{regime}_{split}.csv" for split in SPLITS}
            with source.open("r", newline="", encoding="utf-8") as input_stream:
                reader = csv.DictReader(input_stream)
                streams = {split: staged[split].open("w", newline="", encoding="utf-8") for split in SPLITS}
                try:
                    writers = {
                        split: csv.DictWriter(streams[split], reader.fieldnames, lineterminator="\n")
                        for split in SPLITS
                    }
                    for writer in writers.values():
                        writer.writeheader()
                    for row in reader:
                        split = id_to_split.get(row["trajectory_id"])
                        if split is None:
                            raise ValueError(f"Regime {regime}: unassigned trajectory {row['trajectory_id']}")
                        writers[split].writerow(row)
                        count[split] += 1
                finally:
                    for stream in streams.values():
                        stream.close()
            if sum(count.values()) != manifest["n_samples"]:
                raise ValueError(f"Regime {regime}: incomplete rows")
            for split in SPLITS:
                expected = manifest["split_counts"][split]["samples"]
                if count[split] != expected:
                    raise ValueError(f"Regime {regime} {split}: expected {expected} rows, got {count[split]}")
                if sha256(staged[split]) != manifest["export_sha256"][split]:
                    raise ValueError(f"Regime {regime} {split}: SHA-256 does not match the original export")
                target = folder / f"{split}.csv"
                if target.exists():
                    if sha256(target) != manifest["export_sha256"][split]:
                        raise ValueError(f"Refusing to overwrite a different file: {target}")
                    print(f"EXISTS {target.relative_to(DATA)} | verified")
                else:
                    pending.append((staged[split], target, regime, split, count[split]))

        if assignment_by_regime["A"] != assignment_by_regime["B"]:
            raise ValueError("Regime A and B have different trajectory split memberships")
        for staged_path, target, regime, split, rows in pending:
            os.replace(staged_path, target)
            print(f"CREATED {target.relative_to(DATA)} | {rows:,} rows | SHA-256 verified")
        print("PASS: all six split files match their manifests; source datasets unchanged")


if __name__ == "__main__":
    main()
