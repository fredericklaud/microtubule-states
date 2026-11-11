"""Tests for the multi-trajectory comparison figure without requiring Streamlit."""

from __future__ import annotations

import importlib.util
import unittest

import pandas as pd

from microtubule_trajectory_plots import (
    page_trajectory_ids,
    trajectory_overlay_figure,
)


class TrajectoryPageTests(unittest.TestCase):
    def test_page_navigation_keeps_complete_id_groups(self):
        ids = [f"mt_{i:05d}" for i in range(42)]
        self.assertEqual(page_trajectory_ids(ids, 1, 15), ids[:15])
        self.assertEqual(page_trajectory_ids(ids, 2, 15), ids[15:30])
        self.assertEqual(page_trajectory_ids(ids, 3, 15), ids[30:])
        self.assertEqual(page_trajectory_ids(ids, 4, 15), [])

    def test_page_rejects_nonpositive_inputs(self):
        with self.assertRaises(ValueError):
            page_trajectory_ids(["mt_00000"], 0, 15)
        with self.assertRaises(ValueError):
            page_trajectory_ids(["mt_00000"], 1, 0)


@unittest.skipUnless(importlib.util.find_spec("plotly"), "Plotly is not installed")
class TrajectoryPlotTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "trajectory_id": ["mt_00002", "mt_00001", "mt_00001", "mt_00002", "mt_00003"],
            "time_min": [0.0, 0.01, 0.0, 0.01, 0.0],
            "length_um_observed": [1.0, 1.9, 2.0, 0.8, 3.0],
            "length_um_clean": [1.1, 2.1, 2.2, 0.9, 3.1],
        })

    def test_observed_lengths_follow_requested_selection_order(self):
        before = self.frame.copy(deep=True)
        figure = trajectory_overlay_figure(self.frame, ["mt_00002", "mt_00001"])
        self.assertEqual(len(figure.data), 2)
        self.assertEqual([trace.name for trace in figure.data], ["mt_00002", "mt_00001"])
        self.assertEqual(list(figure.data[0].x), [0.0, 0.01])
        self.assertEqual(list(figure.data[0].y), [1.0, 0.8])
        self.assertEqual(list(figure.data[1].x), [0.0, 0.01])
        pd.testing.assert_frame_equal(self.frame, before)

    def test_both_signals_share_color_and_display_two_traces_per_id(self):
        figure = trajectory_overlay_figure(
            self.frame, ["mt_00001", "mt_00003"], "Both", show_legend=False
        )
        self.assertEqual(len(figure.data), 4)
        self.assertEqual(list(figure.data[1].y), [2.2, 2.1])
        self.assertEqual(figure.data[0].line.color, figure.data[1].line.color)
        self.assertEqual(figure.data[0].legendgroup, figure.data[1].legendgroup)
        self.assertTrue(all(not trace.showlegend for trace in figure.data))

    def test_all_ids_can_be_overlaid_without_cap(self):
        ids = [f"mt_{i:05d}" for i in range(120)]
        frame = pd.DataFrame({
            "trajectory_id": ids,
            "time_min": [0.0] * 120,
            "length_um_observed": list(range(120)),
            "length_um_clean": list(range(120)),
        })
        figure = trajectory_overlay_figure(frame, ids)
        self.assertEqual(len(figure.data), 120)

    def test_empty_selection_and_unknown_ids(self):
        figure = trajectory_overlay_figure(self.frame, [])
        self.assertEqual(len(figure.data), 0)
        with self.assertRaisesRegex(ValueError, "Unknown trajectory IDs"):
            trajectory_overlay_figure(self.frame, ["missing"])
        with self.assertRaisesRegex(ValueError, "Unknown length signal"):
            trajectory_overlay_figure(self.frame, ["mt_00001"], "unknown")


if __name__ == "__main__":
    unittest.main()
