"""Command line for the DynVO experiment."""

import argparse
import json
import logging
import math
import subprocess
import sys
from pathlib import Path

from .data import DEFAULT_CAMERA, SEQUENCES, prepare, sequence_dir
from .experiment import VARIANTS, create_masks, run_experiments, summarize
from .native import build


def path(value):
    return Path(value).expanduser().resolve()


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def add_sequence_option(parser):
    parser.add_argument("--sequence", choices=SEQUENCES, action="append",
                        help="select a specific sequence (repeatable, defaults to all four)")


def add_verbose_option(parser):
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True,
                        help="show progress and detailed output (enabled by default)")


def add_window_option(parser):
    def duration(value):
        seconds = float(value)
        if not math.isfinite(seconds) or seconds <= 0:
            raise argparse.ArgumentTypeError("expected a positive, finite duration")
        return seconds

    parser.add_argument("--window-seconds", type=duration, default=2.0,
                        help="duration of each shared ATE window in seconds (default: 2)")


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m dynvo", description=__doc__)
    parser.add_argument("--config", type=path, default="experiment.json")
    parser.add_argument("--data", type=path, default="data/tum")
    parser.add_argument("--orb", type=path, default="third_party/ORB_SLAM3",
                        help="ORB-SLAM3 checkout for the legacy build command")
    commands = parser.add_subparsers(dest="command", required=True)

    datasets = commands.add_parser("prepare", help="extract and associate TUM sequences")
    add_sequence_option(datasets)
    add_verbose_option(datasets)
    datasets.add_argument("--archives", type=path, default="data/archives")
    datasets.add_argument("--download", action="store_true")

    native = commands.add_parser("build", help="build the legacy ORB-SLAM3 integration")
    add_verbose_option(native)
    native.add_argument("--pangolin", type=path, default="third_party/Pangolin")
    native.add_argument("--jobs", type=positive, default=2)
    native.add_argument("--install-only", action="store_true", help="apply source hooks without building")

    masks = commands.add_parser("masks", help="generate and time one variant's keep masks")
    add_sequence_option(masks)
    add_verbose_option(masks)
    masks.add_argument("variant", choices=VARIANTS[1:])
    masks.add_argument("--camera", type=path)
    masks.add_argument("--masks-dir", type=path, default="masks")
    masks.add_argument("--checkpoint", type=path, help="local SegFormer safetensors checkpoint")
    masks.add_argument("--device", default="auto", help="auto, cpu, cuda, or a specific CUDA device")

    run = commands.add_parser("run", help="track and score selected sequences and variants")
    add_sequence_option(run)
    add_verbose_option(run)
    run.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    run.add_argument("--camera", type=path)
    run.add_argument("--masks-dir", type=path, default="masks")
    run.add_argument("--runs-dir", type=path, default="runs/experiment")
    run.add_argument("--repeats", type=positive, default=1,
                     help="runs per sequence and variant (default: 1)")

    report = commands.add_parser("summarize", help="print per-sequence means and sample deviations as CSV")
    add_sequence_option(report)
    report.add_argument("--runs-dir", type=path, default="runs/experiment")

    window_ate = commands.add_parser("window-ate", help="compare ATE on shared-duration windows")
    add_sequence_option(window_ate)
    add_window_option(window_ate)
    window_ate.add_argument("--runs-dir", type=path, default="runs/experiment")

    plot = commands.add_parser("plot", help="save figures from completed runs")
    add_sequence_option(plot)
    add_verbose_option(plot)
    add_window_option(plot)
    plot.add_argument("--runs-dir", type=path, default="runs/experiment")
    plot.add_argument("--output-dir", type=path, help="figure directory (default: plots inside the runs directory)")
    plot.add_argument("--format", choices=("png", "pdf", "svg"), default="png")
    plot.add_argument("--summary-only", action="store_true", help="skip the per-run figures")
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(format="%(message)s")
    logging.getLogger("dynvo").setLevel(logging.INFO if getattr(args, "verbose", False) else logging.WARNING)
    if args.command == "build":
        build(args.orb, args.pangolin, args.jobs, args.install_only, verbose=args.verbose)
        return
    names = tuple(dict.fromkeys(args.sequence)) if args.sequence else SEQUENCES
    if args.command == "prepare":
        for name in names:
            prepare(args.data, args.archives, name, args.download, verbose=args.verbose)
        return
    if args.command == "summarize":
        summarize(args.runs_dir, names)
        return
    if args.command == "window-ate":
        from .window_ate import summarize_window_ate

        summarize_window_ate(args.runs_dir, args.data, names, args.window_seconds)
        return
    if args.command == "plot":
        from .plotting import plot_results

        plot_results(args.runs_dir, args.output_dir or args.runs_dir / "plots", args.data,
                     names, args.format, args.summary_only, args.window_seconds)
        return

    config = json.loads(args.config.read_text())
    if args.command == "masks":
        camera = args.camera or DEFAULT_CAMERA
        for name in names:
            create_masks(sequence_dir(args.data, name), name, args.variant, args.masks_dir,
                         camera, config, args.checkpoint, args.device)
    else:
        run_experiments(args, config, names)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"DynVO: {error}", file=sys.stderr)
        sys.exit(1)
