#!/usr/bin/env python3
"""Relocate only verified 200-trajectory dataset exports from experiments/.

Usage (repo root):
  python scripts/organize_literature_datasets.py         # show plan only
  python scripts/organize_literature_datasets.py --apply # perform move

Unrelated experimental files are left untouched. Standard library only.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments"
DEST = ROOT / "datasets" / "literature_guided_200"
EXPECTED = {
    "A": (0.5, 56436, "240f3cb853623957129e03dac394dc53a8cd0377531086c4e887ec0404db3057"),
    "B": (2.64, 77515, "fb3da4976055eff381b7214430309c28a5d4adcb6ed89c646694ade082985cdd"),
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_manifest(regime, rate, n_rows, expected_hash):
    matches = []
    for file in SOURCE.rglob("*.json"):
        try:
            payload = json.loads(file.read_text(encoding="utf-8"))
            cfg = payload.get("simulator_config_base", {})
            if (
                payload.get("n_trajectories") == 200
                and payload.get("n_samples") == n_rows
                and payload.get("base_seed") == 1000
                and payload.get("split_seed") == 602
                and cfg.get("pause_exit_mode") == "literature"
                and cfg.get("rescue_rate_per_min") == rate
                and payload.get("export_sha256", {}).get("all") == expected_hash
            ):
                matches.append(file)
        except (OSError, UnicodeError, json.JSONDecodeError, AttributeError):
            continue
    if len(matches) != 1:
        raise SystemExit(f"Regime {regime}: expected one manifest in experiments/, found {len(matches)}: {matches}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Move after inspection")
    args = parser.parse_args()
    if not SOURCE.is_dir():
        raise SystemExit(f"Missing source directory: {SOURCE}")

    csv_by_hash = {}
    for path in SOURCE.rglob("*.csv"):
        h = digest(path)
        csv_by_hash.setdefault(h, []).append(path)

    moves = []
    for regime, (rate, count, required_hash) in EXPECTED.items():
        manifest = find_manifest(regime, rate, count, required_hash)
        candidates = csv_by_hash.get(required_hash, [])
        if len(candidates) != 1:
            raise SystemExit(f"Regime {regime}: expected one matching CSV in experiments/, found {len(candidates)}: {candidates}")
        target = DEST / f"regime_{regime}"
        moves.extend([
            (candidates[0], target / "trajectories.csv"),
            (manifest, target / "manifest.json"),
        ])

    for original, target in moves:
        if target.exists():
            raise SystemExit(f"Destination already exists; no changes made: {target}")
        print(f"{'MOVE' if args.apply else 'PLAN'} {original.relative_to(ROOT)} -> {target.relative_to(ROOT)}")

    if not args.apply:
        print("No files moved. Rerun with --apply after reviewing the plan.")
        return

    for original, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(original), str(target))
    print("Moved four verified files. Other experiments/ files were not modified.")
    print("Next: python scripts/verify_literature_datasets.py")


if __name__ == "__main__":
    main()
