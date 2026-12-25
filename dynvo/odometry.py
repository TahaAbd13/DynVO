"""Frame-to-frame RGB-D odometry using ORB correspondences."""

import csv
import logging
from dataclasses import dataclass
from time import perf_counter, sleep

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

DEFAULT_OPTIONS = {
    "ratio_test": 0.8,
    "reprojection_px": 3.0,
    "min_inliers": 20,
    "min_inlier_ratio": 0.35,
    "max_reference_gap_s": 0.20,
}

FRAME_COLUMNS = (
    "timestamp", "tracking_state", "valid_pose", "segment", "restarts", "extracted", "retained",
    "mask_status", "feature_fallback", "mask_generation_ms", "mask_read_ms", "track_ms", "total_ms",
)

INITIALIZING = 1
TRACKING = 2
LOST = 4


@dataclass(frozen=True)
class Features:
    points: np.ndarray
    descriptors: np.ndarray
    xyz: np.ndarray
    has_depth: np.ndarray
    extracted: int
    fallback: bool


@dataclass(frozen=True)
class Pose:
    rotation: np.ndarray
    position: np.ndarray

    def advance(self, relative_rotation, relative_translation):
        """Compose the inverse of the reference-to-current camera transform."""
        rotation = self.rotation @ relative_rotation.T
        return Pose(rotation, self.position - rotation @ relative_translation.ravel())


@dataclass(frozen=True)
class TrackingResult:
    pose: Pose | None
    state: int
    segment: int
    restarted: bool


class Odometry:
    def __init__(self, camera, config):
        fx, fy, cx, cy = (camera[f"Camera1.{key}"] for key in ("fx", "fy", "cx", "cy"))
        self.matrix = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        self.distortion = np.array([camera.get(f"Camera1.{key}", 0)
                                    for key in ("k1", "k2", "p1", "p2", "k3")], dtype=np.float64)
        self.depth_scale = camera["RGBD.DepthMapFactor"]
        self.config = config
        self.options = config["vo"]
        self.minimum_inliers = self.options["min_inliers"]
        if self.minimum_inliers < 4:
            raise ValueError("vo.min_inliers must be at least 4 for PnP")
        self.detector = cv2.ORB_create(
            nfeatures=int(camera.get("ORBextractor.nFeatures", 1000)),
            scaleFactor=camera.get("ORBextractor.scaleFactor", 1.2),
            nlevels=int(camera.get("ORBextractor.nLevels", 8)),
            fastThreshold=int(camera.get("ORBextractor.iniThFAST", 20)),
        )
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.reference = None
        self.reference_time = None
        self.reference_pose = None
        self.segment = 0

    def expired(self, timestamp):
        return (self.reference_time is not None
                and timestamp - self.reference_time > self.options["max_reference_gap_s"])

    def extract(self, rgb, depth, mask, timestamp):
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.detector.detectAndCompute(gray, None)
        count = len(keypoints)
        if not count:
            size = self.detector.descriptorSize()
            return Features(np.empty((0, 2)), np.empty((0, size), dtype=np.uint8),
                            np.empty((0, 3)), np.empty(0, dtype=bool), 0, False)

        points = np.array([point.pt for point in keypoints], dtype=np.float64)
        fallback = False
        if mask is not None:
            x, y = points.astype(int).T
            retained = mask[y, x] != 0
            initializing = self.reference is None or self.expired(timestamp)
            minimum = self.config["min_initial_features" if initializing else "min_features"]
            fallback = np.count_nonzero(retained) < min(minimum, count)
            if not fallback:
                points, descriptors = points[retained], descriptors[retained]
        if not len(points):
            return Features(points, descriptors, np.empty((0, 3)), np.empty(0, dtype=bool), count, False)

        x, y = points.astype(int).T
        z = depth[y, x].astype(np.float64) / self.depth_scale
        normalized = cv2.undistortPoints(points, self.matrix, self.distortion).reshape(-1, 2)
        xyz = np.column_stack((normalized, np.ones(len(z)))) * z[:, None]
        return Features(points, descriptors, xyz, z > 0, count, bool(fallback))

    def relative_pose(self, current):
        if len(current.descriptors) < 2:
            return None

        reference = self.reference
        descriptors = reference.descriptors[reference.has_depth]
        matches = self.matcher.knnMatch(descriptors, current.descriptors, k=2)
        reverse = {match.queryIdx: match.trainIdx
                   for match in self.matcher.match(current.descriptors, descriptors)}
        reference_ids, current_ids = [], []
        for pair in matches:
            if len(pair) != 2:
                continue
            best, next_best = pair
            if (best.distance < self.options["ratio_test"] * next_best.distance
                    and reverse.get(best.trainIdx) == best.queryIdx):
                reference_ids.append(best.queryIdx)
                current_ids.append(best.trainIdx)
        if len(reference_ids) < self.minimum_inliers:
            return None

        xyz = reference.xyz[reference.has_depth][reference_ids]
        pixels = current.points[current_ids]
        threshold = self.options["reprojection_px"]
        required = max(self.minimum_inliers, self.options["min_inlier_ratio"] * len(xyz))
        try:
            ok, rotation, translation, inliers = cv2.solvePnPRansac(
                xyz, pixels, self.matrix, self.distortion, iterationsCount=150,
                reprojectionError=threshold, confidence=0.995, flags=cv2.SOLVEPNP_EPNP,
            )
            if not ok or inliers is None or len(inliers) < required:
                return None
            ids = inliers.ravel()
            rotation, translation = cv2.solvePnPRefineLM(
                xyz[ids], pixels[ids], self.matrix, self.distortion, rotation, translation,
            )
            projection, _ = cv2.projectPoints(xyz[ids], rotation, translation, self.matrix, self.distortion)
            matrix, _ = cv2.Rodrigues(rotation)
        except cv2.error:
            return None

        depth = (xyz[ids] @ matrix.T + translation.ravel())[:, 2]
        error = np.linalg.norm(projection.reshape(-1, 2) - pixels[ids], axis=1)
        if np.count_nonzero((depth > 0) & (error <= threshold)) < required:
            return None
        return matrix, translation

    def track(self, features, timestamp):
        enough_depth = np.count_nonzero(features.has_depth) >= self.minimum_inliers
        restarted = self.expired(timestamp)
        if restarted:
            self.reference = None
            self.reference_time = None
            self.reference_pose = None
            self.segment += 1

        if self.reference is None:
            if not enough_depth:
                state = LOST if self.segment else INITIALIZING
                return TrackingResult(None, state, self.segment, restarted)
            pose = Pose(np.eye(3), np.zeros(3))
        else:
            relative = self.relative_pose(features)
            if relative is None:
                return TrackingResult(None, LOST, self.segment, False)
            pose = self.reference_pose.advance(*relative)

        if enough_depth:
            self.reference = features
            self.reference_time = timestamp
            self.reference_pose = pose
        return TrackingResult(pose, TRACKING, self.segment, restarted)


def run_odometry(work, sequence, pairs, masks, camera, config):
    cv2.setRNGSeed(config["seed"])
    cv2.setNumThreads(1)
    estimator = Odometry(camera, config)
    width, height = (int(camera[f"Camera.{key}"]) for key in ("width", "height"))
    with (
        (work / "frames.csv").open("w", newline="") as frames,
        (work / "CameraTrajectory.txt").open("w") as poses,
        (work / "vo.log").open("w") as log,
    ):
        writer = csv.writer(frames)
        writer.writerow(FRAME_COLUMNS)
        log.write("Frame-to-frame RGB-D odometry using OpenCV ORB and PnP–RANSAC\n")
        for index, (pair, (mask_path, generation_ms, mask_status)) in enumerate(zip(pairs, masks)):
            rgb = cv2.imread(str(sequence / pair.rgb), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(sequence / pair.depth), cv2.IMREAD_UNCHANGED)
            if (rgb is None or rgb.shape[:2] != (height, width)
                    or depth is None or depth.shape != (height, width) or depth.dtype != np.uint16):
                raise ValueError(f"Expected aligned native-resolution TUM RGB-D images at {pair.rgb}")

            frame_start = perf_counter()
            mask, mask_read_ms = None, 0.0
            if mask_path:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (height, width):
                    raise ValueError(f"Missing or mis-sized keep mask {mask_path}")
                mask_read_ms = (perf_counter() - frame_start) * 1000
            start = perf_counter()
            features = estimator.extract(rgb, depth, mask, pair.timestamp)
            result = estimator.track(features, pair.timestamp)
            track_ms = (perf_counter() - start) * 1000

            if result.pose is not None:
                pose = result.pose
                quaternion = Rotation.from_matrix(pose.rotation).as_quat()
                values = " ".join(f"{value:.9f}" for value in (*pose.position, *quaternion))
                poses.write(f"{pair.timestamp:.9f} {values}\n")
            writer.writerow((
                f"{pair.timestamp:.6f}", result.state, int(result.pose is not None),
                result.segment, int(result.restarted), features.extracted, len(features.points),
                mask_status, int(features.fallback), generation_ms, f"{mask_read_ms:.6f}",
                f"{track_ms:.6f}", f"{float(generation_ms) + mask_read_ms + track_ms:.6f}",
            ))

            if result.restarted:
                message = f"Frame {index + 1}: restarted odometry in segment {result.segment}"
                log.write(message + "\n")
                logger.info("%s", message)
            if (index + 1) % 100 == 0 or index + 1 == len(pairs):
                message = f"Processed {index + 1}/{len(pairs)} RGB/depth pairs"
                log.write(message + "\n")
                logger.info("%s", message)
            if config["pace"] and index + 1 < len(pairs):
                interval = pairs[index + 1].timestamp - pair.timestamp
                sleep(max(0.0, interval - (perf_counter() - frame_start)))
