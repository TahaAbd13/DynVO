import unittest

import numpy as np

from dynvo.window_ate import candidate_windows, run_window_errors, window_statistics


class WindowATETest(unittest.TestCase):
    def test_candidates_exclude_input_gaps_missing_reference_and_partial_tail(self):
        times = np.arange(0, 9.25, 0.25)
        times = times[times != 5.0]
        windows = list(candidate_windows(times, times != 2.25, 2.0, 0.26))
        self.assertEqual([times[window.start] for window in windows], [0.0, 6.0])
        self.assertTrue(all(window.stop - window.start == 8 for window in windows))

    def test_run_alignment_excludes_tracking_loss_and_segment_changes(self):
        x = np.arange(12, dtype=float)
        reference = np.column_stack((x, np.sin(x), np.zeros_like(x)))
        positions = reference + [2.0, -4.0, 1.0]
        valid = np.ones(len(x), dtype=bool)
        valid[1] = False
        segments = np.zeros(len(x), dtype=int)
        segments[10:] = 1
        errors = run_window_errors(positions, valid, segments, reference,
                                   [slice(0, 4), slice(4, 8), slice(8, 12)])
        self.assertTrue(np.isnan(errors[0]))
        self.assertAlmostEqual(errors[1], 0.0)
        self.assertTrue(np.isnan(errors[2]))

    def test_comparison_scores_the_intersection_across_variants_and_repeats(self):
        shared, stats = window_statistics({
            "baseline": np.array([[0.2, 0.1, 0.9], [0.4, 0.5, np.nan]]),
            "semantic": np.array([[np.nan, 0.25, 0.2], [0.1, 0.35, 0.4]]),
        })
        self.assertEqual(shared, 1)
        for completed, median in stats.values():
            self.assertEqual(completed, 2)
            self.assertAlmostEqual(median, 0.3)

    def test_no_shared_windows_leaves_error_unavailable(self):
        shared, stats = window_statistics({
            "baseline": np.array([[0.1, np.nan]]),
            "semantic": np.array([[np.nan, 0.2]]),
        })
        self.assertEqual(shared, 0)
        self.assertEqual(stats, {"baseline": (1, None), "semantic": (1, None)})
