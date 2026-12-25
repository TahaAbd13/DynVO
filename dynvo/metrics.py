"""Pose errors and tracking coverage for the RGB-D experiment."""

import csv
from collections import Counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def trajectory(path, *, reference=False, allow_empty=False):
    with path.open() as stream:
        has_data = any(line.partition("#")[0].strip() for line in stream)
    if not has_data and allow_empty:
        return np.empty((0, 8))
    if not has_data:
        raise ValueError(f"Empty trajectory: {path}")
    table = np.loadtxt(path, ndmin=2)
    if (table.shape[1] != 8 or not np.isfinite(table).all()
            or np.any(np.linalg.norm(table[:, 4:], axis=1) < 1e-10)):
        raise ValueError(f"Invalid TUM trajectory in {path}")
    if reference:
        # The benchmark includes a repeated mocap timestamp in walking_static.
        _, first = np.unique(table[:, 0], return_index=True)
        table = table[first]
    elif np.any(np.diff(table[:, 0]) <= 0):
        raise ValueError(f"Estimated timestamps must increase in {path}")
    return table


def interpolate_groundtruth(gt, times, max_gap):
    if len(gt) < 2:
        raise ValueError("Ground truth must contain at least two poses")
    stamps = gt[:, 0]
    right = np.searchsorted(stamps, times)
    clamped = np.minimum(right, len(stamps) - 1)
    exact = np.abs(stamps[clamped] - times) < 1e-7
    left = np.maximum(0, clamped - 1)
    valid = exact | ((right > 0) & (right < len(stamps)) & (stamps[clamped] - stamps[left] <= max_gap))
    query = times[valid].clip(stamps[0], stamps[-1])
    xyz = np.column_stack([np.interp(query, stamps, gt[:, i]) for i in (1, 2, 3)])
    orientation = Slerp(stamps, Rotation.from_quat(gt[:, 4:]))(query) if len(query) else None
    return valid, xyz, orientation


def align_positions(reference, estimate):
    """Rigidly align the estimated positions to the reference at fixed scale."""
    reference_center = reference.mean(axis=0)
    centered_estimate = estimate - estimate.mean(axis=0)
    u, _, vt = np.linalg.svd(centered_estimate.T @ (reference - reference_center))
    sign = np.linalg.det(u @ vt)
    rotation = u @ np.diag([1, 1, sign]) @ vt
    return centered_estimate @ rotation + reference_center


def aligned_ate(reference, estimate):
    """Return translational RMSE after rigid SE(3) alignment with fixed scale."""
    error = align_positions(reference, estimate) - reference
    return float(np.sqrt(np.mean(np.sum(error * error, axis=1))))


def read_frames(run):
    with (run / "frames.csv").open(newline="") as stream:
        frames = list(csv.DictReader(stream))
    if not frames:
        raise ValueError(f"No logged frames in {run}")
    return frames


def estimated_trajectory(run, frame_times, valid_indices):
    estimate = trajectory(run / "CameraTrajectory.txt", allow_empty=True)
    if (len(valid_indices) != len(estimate)
            or not np.allclose(frame_times[valid_indices], estimate[:, 0], atol=1e-6, rtol=0)):
        raise ValueError(f"Pose and frame logs disagree in {run}")
    return estimate


def main_segment(segments):
    """Select the segment with the most poses in the supplied selection."""
    segment = Counter(segments).most_common(1)[0][0]
    return segments == segment


def evaluate(run, groundtruth, options):
    frames = read_frames(run)
    timestamps = np.array([float(frame["timestamp"]) for frame in frames])
    valid = np.array([frame["valid_pose"] == "1" for frame in frames])
    segments = np.array([int(frame["segment"]) for frame in frames])
    valid_indices = np.flatnonzero(valid)
    estimate = estimated_trajectory(run, timestamps, valid_indices)
    gt = trajectory(groundtruth, reference=True)

    gt_valid, gt_xyz, gt_rotation = interpolate_groundtruth(gt, estimate[:, 0], options["max_gt_gap_s"])
    aligned_indices = valid_indices[gt_valid]
    estimate = estimate[gt_valid]
    used_segments = segments[aligned_indices]

    ate, ate_count = None, 0
    rpe_trans, rpe_rot = np.array([]), np.array([])
    if len(estimate):
        in_largest = main_segment(used_segments)
        ate_count = int(in_largest.sum())
        if ate_count >= 3:
            ate = aligned_ate(gt_xyz[in_largest], estimate[in_largest, 1:4])

        adjacent = (np.diff(aligned_indices) == 1) & (np.diff(used_segments) == 0)
        adjacent &= np.diff(estimate[:, 0]) <= options["max_rpe_gap_s"]
        start = np.flatnonzero(adjacent)
        stop = start + 1
        if len(start):
            est_xyz, est_rotation = estimate[:, 1:4], Rotation.from_quat(estimate[:, 4:])
            gt_delta = gt_rotation[start].inv().apply(gt_xyz[stop] - gt_xyz[start])
            est_delta = est_rotation[start].inv().apply(est_xyz[stop] - est_xyz[start])
            rpe_trans = np.linalg.norm(est_delta - gt_delta, axis=1)
            relative_gt = gt_rotation[start].inv() * gt_rotation[stop]
            relative_est = est_rotation[start].inv() * est_rotation[stop]
            rpe_rot = np.rad2deg((relative_gt.inv() * relative_est).magnitude())

    def frame_mean(key):
        return float(np.mean([float(frame[key]) for frame in frames]))

    def error_summary(array, operation):
        return float(operation(array)) if len(array) else None

    started = np.maximum.accumulate(valid)
    lost = started & ~valid
    loss_episodes = np.count_nonzero(lost & ~np.r_[False, lost[:-1]])
    reasons = Counter(frame["mask_status"] for frame in frames if frame["mask_status"] != "ok")
    return {
        "frames": len(frames),
        "valid_poses": int(valid.sum()),
        "valid_pose_fraction": float(valid.mean()),
        "initialization_frames": int(valid_indices[0]) if len(valid_indices) else len(frames),
        "tracking_loss_episodes": int(loss_episodes),
        "lost_frames": int(lost.sum()),
        "restarts": sum(int(frame["restarts"]) for frame in frames),
        "mean_extracted_keypoints": frame_mean("extracted"),
        "mean_retained_keypoints": frame_mean("retained"),
        "feature_fallback_frames": sum(int(frame["feature_fallback"]) for frame in frames),
        "mask_fallback_reasons": dict(reasons),
        "mean_mask_generation_ms": frame_mean("mask_generation_ms"),
        "mean_mask_read_ms": frame_mean("mask_read_ms"),
        "mean_track_ms": frame_mean("track_ms"),
        "mean_total_ms": frame_mean("total_ms"),
        "p95_total_ms": float(np.percentile([float(frame["total_ms"]) for frame in frames], 95)),
        "matched_gt_poses": int(len(aligned_indices)),
        "ate_pose_count": ate_count,
        "ate_rmse_m": ate,
        "rpe_pair_count": int(len(rpe_trans)),
        "rpe_trans_median_m": error_summary(rpe_trans, np.median),
        "rpe_trans_rmse_m": error_summary(rpe_trans, lambda values: np.sqrt(np.mean(values ** 2))),
        "rpe_rot_median_deg": error_summary(rpe_rot, np.median),
        "rpe_rot_rmse_deg": error_summary(rpe_rot, lambda values: np.sqrt(np.mean(values ** 2))),
    }
