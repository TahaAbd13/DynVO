"""Figures built from saved DynVO evaluation results."""

import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import sequence_dir
from .experiment import VARIANTS, completed_runs, digest, summary_rows
from .metrics import (align_positions, estimated_trajectory, interpolate_groundtruth,
                      main_segment, read_frames, trajectory)
from .window_ate import ATE_METRIC, window_ate_rows

COLORS = {"baseline": "#526781", "flow": "#087f8c", "semantic": "#b65e13"}
MARKERS = {"baseline": "o", "flow": "s", "semantic": "D"}
logger = logging.getLogger(__name__)
METRICS = (
    ("rpe_trans_median_m", "Median translational RPE", "m", 1),
    ("rpe_rot_median_deg", "Median rotational RPE", "°", 1),
    (ATE_METRIC, "Median shared-window ATE RMSE", "m", 1),
    ("valid_pose_fraction", "Valid poses", "%", 100),
    ("tracking_loss_episodes", "Tracking loss episodes", "count", 1),
    ("restarts", "Tracking restarts", "count", 1),
    ("mean_retained_keypoints", "Mean retained keypoints", "count", 1),
    ("mean_total_ms", "Mean frame time", "ms", 1),
    ("p95_total_ms", "95th-percentile frame time", "ms", 1),
)


def comparison_figure(plt, name, rows, window_scores, window_seconds):
    figure, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    figure.suptitle(f"{name} · run and shared-window metrics", fontsize=14)
    modes = [mode for mode in VARIANTS if (mode, "frames") in rows]
    for axis, (metric, title, unit, scale) in zip(axes.flat, METRICS):
        labels = []
        for index, mode in enumerate(modes):
            if metric == ATE_METRIC:
                row = window_scores.get(mode, {})
                value, spread = row.get(ATE_METRIC), None
                coverage = f'{row["completed_windows"]}/{row["candidate_windows"]} completed' if row else "Unavailable"
                labels.append(f"{mode}\n{coverage}")
            else:
                row = rows.get((mode, metric), {})
                total = rows[mode, "frames"]["runs"]
                labels.append(f'{mode}\n{row.get("scored_runs", 0)}/{total} scored')
                value, spread = row.get("mean"), row.get("stddev")
            if value is not None:
                axis.bar(index, value * scale, color=COLORS[mode], width=0.6,
                         yerr=spread * scale if spread is not None else None, capsize=4)
        if metric == ATE_METRIC:
            shared = next(iter(window_scores.values()), {}).get("shared_windows")
            description = "Unavailable" if shared is None else f"{shared} shared {window_seconds:g} s windows"
            title = f"{title}\n{description}"
        axis.set(xticks=range(len(modes)), xticklabels=labels, title=title, ylabel=unit,
                 ylim=(0, None))
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    return figure


def scorecard_figure(plt, summaries, window_scores, window_seconds):
    """Compare filtered variants against each sequence's baseline."""
    names = [name for name, rows in summaries.items() if ("baseline", "frames") in rows]
    modes = [mode for mode in VARIANTS[1:]
             if any((mode, "frames") in summaries[name] for name in names)]
    if not modes:
        return None

    metrics = (
        ("rpe_trans_median_m", "Translational RPE reduction (%)", True),
        ("valid_pose_fraction", "Valid-pose change (percentage points)", False),
        (ATE_METRIC, f"Shared {window_seconds:g} s window ATE reduction (%)", True),
        ("mean_total_ms", "Frame time reduction (%)", True),
    )
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    figure.suptitle("Change versus baseline · positive values favor the filter", fontsize=14)
    colors = plt.get_cmap("RdBu").with_extremes(bad="#edf1f6")
    for axis, (key, title, relative) in zip(axes.flat, metrics):
        values = np.full((len(names), len(modes)), np.nan)
        for i, name in enumerate(names):
            rows = summaries[name]
            baseline = rows.get(("baseline", key), {}).get("mean")
            for j, mode in enumerate(modes):
                if key == ATE_METRIC:
                    reduction = window_scores[name].get(mode, {}).get("ate_reduction_vs_baseline_pct")
                    if reduction is not None:
                        values[i, j] = reduction
                    continue
                value = rows.get((mode, key), {}).get("mean")
                if baseline is None or value is None:
                    continue
                if relative and baseline:
                    values[i, j] = 100 * (baseline - value) / baseline
                elif key == "valid_pose_fraction":
                    values[i, j] = 100 * (value - baseline)
        finite = values[np.isfinite(values)]
        limit = max(1.0, np.abs(finite).max()) if finite.size else 1.0
        axis.imshow(values, cmap=colors, vmin=-limit, vmax=limit, aspect="auto")
        axis.set(title=title, xticks=range(len(modes)), xticklabels=modes,
                 yticks=range(len(names)), yticklabels=names)
        for (i, j), value in np.ndenumerate(values):
            label = f"{value:+.1f}" if np.isfinite(value) else "—"
            color = "white" if abs(value) > 0.7 * limit else "#17243a"
            axis.text(j, i, label, color=color, ha="center", va="center")
    return figure


def tradeoff_figure(plt, name, results):
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    figure.suptitle(f"{name} · individual runs and variant means", fontsize=14)
    measures = (
        ("rpe_trans_median_m", "Median translational RPE (mm)", 1000),
        ("valid_pose_fraction", "Valid poses (%)", 100),
    )
    for axis, (key, label, scale) in zip(axes, measures):
        for mode, runs in results.items():
            pairs = [(row["mean_total_ms"], row[key] * scale) for row in runs
                     if row.get("mean_total_ms") is not None and row.get(key) is not None]
            if pairs:
                x, y = np.array(pairs).T
                axis.scatter(x, y, color=COLORS[mode], marker=MARKERS[mode], alpha=0.32, s=22)
                axis.scatter(x.mean(), y.mean(), color=COLORS[mode], marker=MARKERS[mode], s=75,
                             edgecolors="white", linewidths=0.7, label=mode, zorder=3)
        axis.set(xlabel="Mean frame time (ms)", ylabel=label)
        axis.grid(alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(title="Variant means")
        else:
            axis.text(0.5, 0.5, "No scored runs", transform=axis.transAxes, ha="center", va="center")
    return figure


def tracking_comparison_figure(plt, name, frame_logs):
    figure, axes = plt.subplots(3, 1, figsize=(11, 7.2), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": (1.2, 2, 1.2)})
    figure.suptitle(f"{name} · tracking across repeats", fontsize=14)
    modes = list(frame_logs)
    labels = [f"{mode} ({len(frame_logs[mode])})" for mode in modes]
    times = np.array([float(frame["timestamp"]) for frame in frame_logs[modes[0]][0]])
    elapsed = times - times[0]
    if len(elapsed) == 1:
        edges = np.array([-0.5, 0.5])
    else:
        centers = (elapsed[:-1] + elapsed[1:]) / 2
        edges = np.r_[elapsed[0] - (centers[0] - elapsed[0]), centers,
                      elapsed[-1] + (elapsed[-1] - centers[-1])]

    coverage, keypoints, events = axes
    event_specs = (
        ("restarts", "|", -0.14, "Restart"),
        ("feature_fallback", ".", 0.14, "Feature fallback"),
    )
    valid_rows = []
    for index, mode in enumerate(modes):
        runs = frame_logs[mode]
        for frames in runs:
            stamps = np.array([float(frame["timestamp"]) for frame in frames])
            if not np.array_equal(times, stamps):
                plt.close(figure)
                raise ValueError(f"Frame timestamps differ across saved runs for {name}")
        column = {key: np.array([[int(frame[key]) for frame in frames] for frames in runs])
                  for key in ("valid_pose", "retained", "restarts", "feature_fallback")}
        valid_rows.append(100 * column["valid_pose"].mean(axis=0))
        keypoints.plot(elapsed, column["retained"].mean(axis=0), color=COLORS[mode], label=mode)
        for key, marker, offset, _ in event_specs:
            active = (column[key] > 0).any(axis=0)
            events.scatter(elapsed[active], np.full(active.sum(), index + offset), marker=marker,
                           s=24, color=COLORS[mode])

    palette = plt.get_cmap("Blues")
    image = coverage.pcolormesh(edges, np.arange(len(modes) + 1) - 0.5, np.vstack(valid_rows),
                                vmin=0, vmax=100, cmap=palette, shading="flat")
    coverage.set(yticks=range(len(modes)), yticklabels=labels,
                 title="Share of repeats with a valid pose at each frame")
    coverage.invert_yaxis()
    figure.colorbar(image, ax=coverage, location="right", fraction=0.035, pad=0.03, label="Valid poses (%)")
    keypoints.set(ylabel="Mean retained keypoints", ylim=(0, None))
    keypoints.legend(loc="best")
    events.set(yticks=range(len(modes)), yticklabels=labels, ylim=(len(modes) - 0.5, -0.5),
               xlabel="Elapsed sequence time (s)", title="Events seen in any repeat")
    for _, marker, _, label in event_specs:
        events.scatter([], [], marker=marker, color="#334155", label=label)
    events.legend(loc="upper right", ncol=2)
    for axis in (keypoints, events):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    return figure


def diagnostics_figure(plt, title, elapsed, frames, mode):
    figure, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained",
                                gridspec_kw={"height_ratios": (2, 2, 1.2)})
    figure.suptitle(title, fontsize=14)

    def column(key):
        return np.array([float(frame[key]) for frame in frames])

    features, timing, events = axes
    features.plot(elapsed, column("extracted"), color="#64748b", label="Extracted")
    features.plot(elapsed, column("retained"), color=COLORS[mode], label="Retained")
    features.set(ylabel="Keypoints")
    features.legend(loc="upper right", ncol=2)

    timing.stackplot(elapsed, column("track_ms"), column("mask_read_ms"),
                     column("mask_generation_ms"), labels=("Tracking", "Mask read", "Mask generation"),
                     colors=("#526781", "#087f8c", "#e6a34b"), alpha=0.8)
    timing.plot(elapsed, column("total_ms"), color="#182335", linewidth=0.75, label="Total")
    timing.set(ylabel="Time (ms)")
    timing.legend(loc="upper right", ncol=4)
    for axis in (features, timing):
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)

    series = (
        ("Restart", column("restarts") > 0, "#b54432"),
        ("Feature fallback", column("feature_fallback") > 0, "#773fa1"),
        ("Mask fallback", np.array([frame["mask_status"] != "ok" for frame in frames]), "#b65e13"),
        ("Valid pose", column("valid_pose") == 1, "#087f8c"),
    )
    for level, (_, active, color) in enumerate(series):
        events.scatter(elapsed[active], np.full(np.count_nonzero(active), level),
                       marker="|", s=15, color=color)
    events.set(yticks=range(len(series)), yticklabels=[label for label, _, _ in series],
               ylim=(-0.5, len(series) - 0.5), xlabel="Elapsed sequence time (s)")
    events.grid(axis="y", alpha=0.25)
    events.set_axisbelow(True)
    return figure


def trajectory_series(estimate, indices, segments, reference, max_gt_gap_s):
    if reference is not None:
        matched, xyz, _ = interpolate_groundtruth(reference, estimate[:, 0], max_gt_gap_s)
        corresponding = indices[matched]
        if len(corresponding):
            main = main_segment(segments[corresponding])
            if np.count_nonzero(main) >= 3:
                selected = corresponding[main]
                xyz = xyz[main]
                aligned = align_positions(xyz, estimate[matched, 1:4][main])
                return selected, aligned, xyz, f"Segment {segments[selected[0]]} · aligned to ground truth"

    if len(indices):
        main = main_segment(segments[indices])
        selected = indices[main]
        reason = "ground truth unavailable" if reference is None else "fewer than 3 matched poses"
        return selected, estimate[main, 1:4], None, f"Segment {segments[selected[0]]} · local coordinates ({reason})"
    return indices, estimate[:, 1:4], None, "No valid poses"


def trajectory_figure(plt, title, elapsed, indices, estimate, reference, description, mode):
    figure = plt.figure(figsize=(11, 8), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(3, 1.3))
    views = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]))
    error = figure.add_subplot(grid[1, :])
    figure.suptitle(f"{title}\n{description}", fontsize=13)
    # NaNs keep lines from connecting frames separated by tracking gaps.
    estimate_path = np.full((len(elapsed), 3), np.nan)
    estimate_path[indices] = estimate
    reference_path = np.full_like(estimate_path, np.nan)
    if reference is not None:
        reference_path[indices] = reference
    for axis, plane in zip(views, (1, 2)):
        coordinates = ("X", "Y", "Z")
        if len(indices):
            if reference is not None:
                axis.plot(reference_path[:, 0], reference_path[:, plane],
                          color="#64748b", linewidth=1.6, label="Ground truth")
            axis.plot(estimate_path[:, 0], estimate_path[:, plane],
                      color=COLORS[mode], marker=".", markersize=2, linewidth=1.2, label="Estimate")
            axis.legend(loc="best")
        axis.set(xlabel="X (m)", ylabel=f"{coordinates[plane]} (m)")
        axis.set_aspect("equal", adjustable="datalim")
        axis.grid(alpha=0.25)
    if reference is not None:
        distance = np.full(len(elapsed), np.nan)
        distance[indices] = np.linalg.norm(estimate - reference, axis=1)
        error.plot(elapsed, distance, color=COLORS[mode], marker=".", markersize=2)
        error.set(xlabel="Elapsed sequence time (s)", ylabel="Position error (m)", ylim=(0, None))
        error.grid(axis="y", alpha=0.25)
    else:
        error.set_axis_off()
    return figure


def save_figure(plt, figure, path):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            temporary = Path(staging) / path.name
            figure.savefig(temporary, dpi=160)
            temporary.replace(path)
    finally:
        plt.close(figure)


def plot_results(runs, output, data, names, file_format, summary_only, window_seconds):
    try:
        import matplotlib
    except ModuleNotFoundError as error:
        if error.name != "matplotlib":
            raise
        raise RuntimeError("Matplotlib is required for plot. Install requirements.txt in your environment.") from error

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summaries = {name: {} for name in names}
    for row in summary_rows(runs, names):
        summaries[row["sequence"]][row["variant"], row["metric"]] = row
    if not any(summaries.values()):
        raise ValueError(f"No completed DynVO runs for the selected sequences in {runs}")
    window_scores = {name: {} for name in names}
    for row in window_ate_rows(runs, data, names, window_seconds, skip_missing=True):
        window_scores[row["sequence"]][row["variant"]] = row

    style = {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
    with plt.rc_context(style):
        scorecard = scorecard_figure(plt, summaries, window_scores, window_seconds)
        if scorecard is not None:
            path = output / f"scorecard.{file_format}"
            save_figure(plt, scorecard, path)
            logger.info("Saved %s", path)

        for name, rows in summaries.items():
            if not rows:
                continue
            runs_by_mode = {mode: completed_runs(runs, name, mode) for mode in VARIANTS
                            if (mode, "frames") in rows}
            overview = output / name / f"comparison.{file_format}"
            figure = comparison_figure(plt, name, rows, window_scores[name], window_seconds)
            save_figure(plt, figure, overview)
            logger.info("Saved %s", overview)
            results = {mode: [json.loads((run / "metrics.json").read_text()) for run in group]
                       for mode, group in runs_by_mode.items()}
            tradeoffs = output / name / f"tradeoffs.{file_format}"
            save_figure(plt, tradeoff_figure(plt, name, results), tradeoffs)
            logger.info("Saved %s", tradeoffs)
            if summary_only:
                continue

            reference_path = sequence_dir(data, name) / "groundtruth.txt"
            reference = trajectory(reference_path, reference=True) if reference_path.is_file() else None
            reference_hash = digest(reference_path) if reference is not None else None
            frame_logs = {mode: [] for mode in runs_by_mode}
            for mode, group in runs_by_mode.items():
                for run in group:
                    logger.info("%s/%s/%s: plotting trajectory and tracking", name, mode, run.name)
                    info = json.loads((run / "provenance.json").read_text())
                    if reference_hash is not None and reference_hash != info["groundtruth_sha256"]:
                        raise ValueError(f"Ground truth differs from the evaluation input for {run}")
                    frames = read_frames(run)
                    frame_logs[mode].append(frames)
                    timestamps = np.array([float(frame["timestamp"]) for frame in frames])
                    elapsed = timestamps - timestamps[0]
                    valid = np.flatnonzero([frame["valid_pose"] == "1" for frame in frames])
                    segments = np.array([int(frame["segment"]) for frame in frames])
                    estimate = estimated_trajectory(run, timestamps, valid)
                    max_gt_gap = info["config"]["evaluation"]["max_gt_gap_s"]
                    indices, positions, xyz, description = trajectory_series(
                        estimate, valid, segments, reference, max_gt_gap,
                    )
                    title = f"{name} · {mode} · {run.name}"
                    destination = output / name / mode / run.name
                    plots = trajectory_figure(plt, title, elapsed, indices, positions, xyz, description, mode)
                    save_figure(plt, plots, destination / f"trajectory.{file_format}")
                    plots = diagnostics_figure(plt, title, elapsed, frames, mode)
                    save_figure(plt, plots, destination / f"tracking.{file_format}")
            tracking = output / name / f"tracking-comparison.{file_format}"
            save_figure(plt, tracking_comparison_figure(plt, name, frame_logs), tracking)
            logger.info("Saved %s", tracking)
    print(f"Figures saved under {output}")
