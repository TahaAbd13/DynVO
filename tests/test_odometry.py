import unittest

import cv2
import numpy as np

from dynvo.odometry import DEFAULT_OPTIONS, Features, Odometry


class OdometryTest(unittest.TestCase):
    def setUp(self):
        camera = {
            "Camera1.fx": 535.4, "Camera1.fy": 539.2,
            "Camera1.cx": 320.1, "Camera1.cy": 247.6, "RGBD.DepthMapFactor": 5000,
        }
        config = {"vo": DEFAULT_OPTIONS, "min_features": 200, "min_initial_features": 501}
        self.odometry = Odometry(camera, config)
        cv2.setRNGSeed(42)
        rng = np.random.default_rng(42)
        self.xyz = rng.uniform((-0.8, -0.6, 1.5), (0.8, 0.6, 4.0), (50, 3))
        self.descriptors = rng.integers(0, 256, (len(self.xyz), 32), dtype=np.uint8)

    def features(self, rotation=None, translation=None):
        rotation = np.zeros(3) if rotation is None else rotation
        translation = np.zeros(3) if translation is None else translation
        points, _ = cv2.projectPoints(self.xyz, rotation, translation, self.odometry.matrix,
                                      self.odometry.distortion)
        matrix, _ = cv2.Rodrigues(rotation)
        xyz = self.xyz @ matrix.T + translation
        return Features(points.reshape(-1, 2), self.descriptors, xyz, xyz[:, 2] > 0, len(xyz), False)

    def test_frame_to_frame_motion_accumulates_camera_to_world_poses(self):
        rotation = np.array([0.03, -0.06, 0.04])
        translation = np.array([0.13, -0.025, 0.08])
        matrix, _ = cv2.Rodrigues(rotation)
        pose0 = self.odometry.track(self.features(), 0.0).pose
        pose1 = self.odometry.track(self.features(rotation, translation), 0.03).pose
        accumulated_translation = matrix @ translation + translation
        pose2 = self.odometry.track(self.features(2 * rotation, accumulated_translation), 0.06).pose
        self.assertIsNotNone(pose1)
        self.assertIsNotNone(pose2)
        inverse_rotation = (matrix @ matrix).T
        np.testing.assert_allclose(pose0.position, np.zeros(3), atol=1e-6)
        np.testing.assert_allclose(pose1.position, -matrix.T @ translation, atol=1e-5)
        np.testing.assert_allclose(pose2.position, -inverse_rotation @ accumulated_translation, atol=1e-5)
        np.testing.assert_allclose(pose2.rotation, inverse_rotation, atol=1e-5)

    def test_gap_starts_a_new_trajectory_segment(self):
        features = self.features()
        missing = Features(features.points[:0], features.descriptors[:0], features.xyz[:0],
                           features.has_depth[:0], 0, False)
        self.odometry.track(features, 0.0)
        failure = self.odometry.track(missing, 0.03)
        self.assertIsNone(failure.pose)
        self.assertFalse(failure.restarted)
        resumed = self.odometry.track(features, 0.25)
        self.assertTrue(resumed.restarted)
        self.assertEqual(resumed.segment, 1)
        np.testing.assert_allclose(resumed.pose.position, np.zeros(3), atol=1e-6)
