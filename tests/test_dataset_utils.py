"""Run with `python -m unittest discover -s tests -v` from this directory."""

from __future__ import annotations

import json
import unittest
from dataclasses import dataclass

import pandas as pd

from microtubule_dataset_utils import (
    create_manifest,
    csv_bytes,
    generate_batch,
    split_by_trajectory,
    state_distribution,
    validate_trajectory,
)


@dataclass(frozen=True)
class FakeConfig:
    seed: int = 42
    duration_min: float = 15.0


def fake_simulate_trajectory(config: FakeConfig, trajectory_id: str) -> pd.DataFrame:
    # Unequal lengths deliberately exercise the grouped split logic.
    count = 2 + config.seed % 4
    return pd.DataFrame(
        {
            "trajectory_id": [trajectory_id] * count,
            "time_min": [i * 0.01 for i in range(count)],
            "length_um_clean": [0.5 + i * 0.1 for i in range(count)],
            "length_um_observed": [0.5 + i * 0.1 for i in range(count)],
            "state": ["growing", "paused", "shortening", "growing", "paused"][:count],
            "event": ["none"] * (count - 1) + ["depolymerized"],
            "seed": [config.seed] * count,
        }
    )


class DatasetUtilsTests(unittest.TestCase):
    def setUp(self):
        self.config = FakeConfig()
        self.frame, self.summaries = generate_batch(fake_simulate_trajectory, self.config, 20, 100)

    def test_batch_uses_independent_ids_and_seeds(self):
        self.assertEqual(self.frame["trajectory_id"].nunique(), 20)
        self.assertEqual(set(self.summaries["seed"]), set(range(100, 120)))
        self.assertEqual(self.config.seed, 42)
        self.assertEqual(len(self.summaries), 20)

    def test_batch_is_deterministic(self):
        again, summaries = generate_batch(fake_simulate_trajectory, self.config, 20, 100)
        pd.testing.assert_frame_equal(self.frame, again)
        pd.testing.assert_frame_equal(self.summaries, summaries)

    def test_split_keeps_trajectory_groups_exclusive(self):
        splits = split_by_trajectory(self.frame, split_seed=602)
        group_ids = [set(df["trajectory_id"]) for df in splits.values()]
        self.assertTrue(group_ids[0].isdisjoint(group_ids[1]))
        self.assertTrue(group_ids[0].isdisjoint(group_ids[2]))
        self.assertTrue(group_ids[1].isdisjoint(group_ids[2]))
        self.assertEqual(sum(map(len, splits.values())), len(self.frame))
        self.assertEqual([len(x) for x in group_ids], [14, 3, 3])
        second = split_by_trajectory(self.frame, split_seed=602)
        for name in splits:
            pd.testing.assert_frame_equal(splits[name], second[name])

    def test_split_smallest_supported_batch(self):
        tiny, _ = generate_batch(fake_simulate_trajectory, self.config, 3, 10)
        splits = split_by_trajectory(tiny)
        self.assertEqual([df["trajectory_id"].nunique() for df in splits.values()], [1, 1, 1])

    def test_adjustable_trajectory_ratios(self):
        splits = split_by_trajectory(
            self.frame, split_seed=602,
            train_fraction=0.60, validation_fraction=0.20, test_fraction=0.20,
        )
        self.assertEqual(
            [frame["trajectory_id"].nunique() for frame in splits.values()],
            [12, 4, 4],
        )
        group_ids = [set(frame["trajectory_id"]) for frame in splits.values()]
        self.assertTrue(group_ids[0].isdisjoint(group_ids[1]))
        self.assertTrue(group_ids[0].isdisjoint(group_ids[2]))
        self.assertTrue(group_ids[1].isdisjoint(group_ids[2]))

    def test_invalid_ratios_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must total 1.0"):
            split_by_trajectory(
                self.frame, train_fraction=0.70,
                validation_fraction=0.20, test_fraction=0.20,
            )
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            split_by_trajectory(
                self.frame, train_fraction=0.85,
                validation_fraction=0.15, test_fraction=0.0,
            )

    def test_state_distribution_sums_to_one(self):
        distribution = state_distribution(self.frame)
        self.assertAlmostEqual(distribution["fraction"].sum(), 1.0)

    def test_validation_rejects_inconsistent_ids(self):
        bad = fake_simulate_trajectory(FakeConfig(), "one")
        with self.assertRaises(ValueError):
            validate_trajectory(bad, "another")

    def test_manifest_records_membership_and_checksums(self):
        splits = split_by_trajectory(self.frame, 602)
        payloads = {"all": csv_bytes(self.frame)}
        payloads.update({name: csv_bytes(df) for name, df in splits.items()})
        manifest = json.loads(create_manifest(self.config, 100, 602, self.frame, splits, payloads))
        self.assertEqual(manifest["n_trajectories"], 20)
        self.assertEqual(manifest["split_counts"]["train"]["trajectories"], 14)
        self.assertEqual(len(manifest["export_sha256"]["all"]), 64)

    def test_manifest_records_custom_ratios(self):
        ratios = {"train": 0.60, "validation": 0.20, "test": 0.20}
        splits = split_by_trajectory(
            self.frame, split_seed=602,
            train_fraction=ratios["train"],
            validation_fraction=ratios["validation"],
            test_fraction=ratios["test"],
        )
        payloads = {"all": csv_bytes(self.frame)}
        payloads.update({name: csv_bytes(df) for name, df in splits.items()})
        manifest = json.loads(create_manifest(
            self.config, 100, 602, self.frame, splits, payloads,
            requested_ratios=ratios,
        ))
        self.assertEqual(manifest["requested_trajectory_ratios"], ratios)
        self.assertEqual(manifest["split_counts"]["validation"]["trajectories"], 4)


if __name__ == "__main__":
    unittest.main()
