import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dynvo.data import associate
from dynvo.filters import OpticalFlow
from dynvo.metrics import evaluate, trajectory


class ExperimentTest(unittest.TestCase):
    def test_timestamp_pairing_is_unique(self):
        pairs = associate([(0.0, "r0"), (0.018, "r1"), (0.03, "r2")],
                          [(0.016, "d0"), (0.031, "d1")])
        self.assertEqual([(p.rgb, p.depth) for p in pairs], [("r1", "d0"), ("r2", "d1")])

    def test_rpe_does_not_cross_gaps_or_map_resets(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            gt = run / "gt.txt"
            gt.write_text("".join(f"{i / 100:.2f} {i} 0 0 0 0 0 1\n" for i in range(9))
                          + "0.01 100 0 0 0 0 0 1\n")
            self.assertEqual(len(trajectory(gt, reference=True)), 9)
            states = ((0, 0), (1, 0), (1, 0), (0, 0), (1, 0), (1, 1), (1, 1))
            with (run / "frames.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("timestamp", "valid_pose", "segment", "restarts", "extracted",
                                 "retained", "mask_status", "feature_fallback", "mask_generation_ms",
                                 "mask_read_ms", "track_ms", "total_ms"))
                for i, (valid, segment) in enumerate(states):
                    writer.writerow((i / 100, valid, segment, int(i == 5),
                                     800, 800, "ok", 0, 0, 0, 20, 20))
            with (run / "CameraTrajectory.txt").open("w") as stream:
                for i, (valid, segment) in enumerate(states):
                    if valid:
                        stream.write(f"{i / 100:.2f} {i + 10 * segment} 0 0 0 0 0 1\n")
            metrics = evaluate(run, gt, {"max_gt_gap_s": 0.05, "max_rpe_gap_s": 0.10})
            self.assertEqual(metrics["rpe_pair_count"], 2)
            self.assertAlmostEqual(metrics["rpe_trans_median_m"], 0.0)
            self.assertAlmostEqual(metrics["ate_rmse_m"], 0.0)
            self.assertEqual(metrics["tracking_loss_episodes"], 1)
            self.assertEqual(metrics["restarts"], 1)

    def test_flow_selects_motion_in_a_static_scene(self):
        options = json.loads((Path(__file__).resolve().parents[1] / "experiment.json").read_text())
        camera = {"Camera1.fx": 300, "Camera1.fy": 300, "Camera1.cx": 160, "Camera1.cy": 120,
                  "RGBD.DepthMapFactor": 5000}
        cv2.setRNGSeed(42)
        cv2.setNumThreads(1)
        rng = np.random.default_rng(42)
        static = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        object_image = rng.integers(0, 256, (65, 65), dtype=np.uint8)
        first, second = static.copy(), static.copy()
        first[85:150, 100:165] = object_image
        second[85:150, 112:177] = object_image
        depth = rng.integers(7500, 17000, first.shape, dtype=np.uint16)
        mask_generator = OpticalFlow(camera, options["flow"])
        keep, status = mask_generator(cv2.cvtColor(first, cv2.COLOR_GRAY2BGR), depth, 0.0)
        self.assertEqual(status, "first_frame")
        self.assertTrue(np.all(keep == 255))
        keep, status = mask_generator(cv2.cvtColor(second, cv2.COLOR_GRAY2BGR), depth, 0.033)
        self.assertEqual(status, "ok")
        self.assertGreater(np.count_nonzero(keep[90:145, 118:171] == 0), 100)
        self.assertGreater(np.mean(keep[:65] == 255), 0.98)


if __name__ == "__main__":
    unittest.main()
