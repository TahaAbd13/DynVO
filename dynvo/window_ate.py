"""Compare fixed-duration ATE across runs on the same input timestamps."""

import csv
import logging
import sys

import numpy as np

from .data import sequence_dir
from .experiment import comparable_runs, digest
from .metrics import aligned_ate, estimated_trajectory, interpolate_groundtruth, read_frames, trajectory

ATE_METRIC = "median_shared_ate_rmse_m"
CSV_COLUMNS = (
    "sequence", "variant", "runs", "window_seconds", "candidate_windows", "completed_windows",
    "shared_windows", ATE_METRIC, "ate_reduction_vs_baseline_pct",
)
logger = logging.getLogger(__name__)


def candidate_windows(timestamps, reference_valid, seconds, max_gap):
    """Find complete input windows with matching ground-truth poses."""
    elapsed = timestamps - timestamps[0]
    if len(elapsed) < 3 or seconds <= np.min(elapsed[2:] - elapsed[:-2]):
        return
    # Group occupied bins instead of allocating one bin for every wall-clock interval.
    bins = np.floor(elapsed / seconds)
    boundaries = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, len(timestamps)]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        if stop - start < 3:
            continue
        first = bins[start] * seconds
        last = first + seconds
        window = slice(start, stop)
        if (last <= elapsed[-1] and elapsed[start] - first <= max_gap
                and last - elapsed[stop - 1] <= max_gap
                and np.all(np.diff(elapsed[window]) <= max_gap)
                and reference_valid[window].all()):
            yield window


def run_window_errors(positions, valid, segments, reference, windows):
    errors = np.full(len(windows), np.nan)
    for i, window in enumerate(windows):
        if valid[window].all() and np.all(segments[window] == segments[window.start]):
            errors[i] = aligned_ate(reference[window], positions[window])
    return errors


def window_statistics(errors_by_mode):
    """Return each variant's completed windows and median error on their intersection."""
    completed = {mode: np.isfinite(errors).all(axis=0) for mode, errors in errors_by_mode.items()}
    shared = np.logical_and.reduce(list(completed.values()))
    count = int(shared.sum())
    statistics = {}
    for mode, errors in errors_by_mode.items():
        median = float(np.median(np.median(errors[:, shared], axis=0))) if count else None
        statistics[mode] = (int(completed[mode].sum()), median)
    return count, statistics


def window_ate_rows(runs, data, names, seconds, *, skip_missing=False):
    for name in names:
        groups = comparable_runs(runs, name)
        if not groups:
            continue
        groundtruth = sequence_dir(data, name) / "groundtruth.txt"
        required = [groundtruth]
        for group in groups.values():
            for run, _ in group:
                required.extend((run / "frames.csv", run / "CameraTrajectory.txt"))
        missing = next((path for path in required if not path.is_file()), None)
        if missing is not None:
            if skip_missing:
                logger.info("%s: shared-window ATE unavailable (missing %s)", name, missing)
                continue
            raise FileNotFoundError(f"Shared-window ATE requires {missing}")

        reference_hash = digest(groundtruth)
        gt = trajectory(groundtruth, reference=True)
        errors_by_mode = {}
        timestamps = None
        for mode, group in groups.items():
            errors = []
            for run, info in group:
                if reference_hash != info["groundtruth_sha256"]:
                    raise ValueError(f"Ground truth differs from the evaluation input for {run}")
                frames = read_frames(run)
                times = np.array([float(frame["timestamp"]) for frame in frames])
                if timestamps is None:
                    timestamps = times
                    options = info["config"]["evaluation"]
                    supported, xyz, _ = interpolate_groundtruth(gt, times, options["max_gt_gap_s"])
                    reference = np.full((len(times), 3), np.nan)
                    reference[supported] = xyz
                    windows = list(candidate_windows(times, supported, seconds, options["max_rpe_gap_s"]))
                elif not np.array_equal(times, timestamps):
                    raise ValueError(f"Frame timestamps differ across saved runs for {name}")
                valid = np.array([frame["valid_pose"] == "1" for frame in frames])
                segments = np.array([int(frame["segment"]) for frame in frames])
                estimate = estimated_trajectory(run, times, np.flatnonzero(valid))
                positions = np.full_like(reference, np.nan)
                positions[valid] = estimate[:, 1:4]
                errors.append(run_window_errors(positions, valid, segments, reference, windows))
            errors_by_mode[mode] = np.stack(errors)

        shared, statistics = window_statistics(errors_by_mode)
        baseline = statistics.get("baseline", (0, None))[1]
        for mode, (completed, median) in statistics.items():
            reduction = 100 * (baseline - median) / baseline if baseline and median is not None else None
            yield {
                "sequence": name, "variant": mode, "runs": len(groups[mode]), "window_seconds": seconds,
                "candidate_windows": len(windows), "completed_windows": completed,
                "shared_windows": shared, ATE_METRIC: median,
                "ate_reduction_vs_baseline_pct": reduction,
            }


def summarize_window_ate(runs, data, names, seconds):
    rows = list(window_ate_rows(runs, data, names, seconds))
    if not rows:
        raise ValueError(f"No completed DynVO runs for the selected sequences in {runs}")
    writer = csv.DictWriter(sys.stdout, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
