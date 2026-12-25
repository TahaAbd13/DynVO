"""Prepare cached masks, run odometry, and aggregate repeated runs."""

import csv
import hashlib
import json
import logging
import math
import platform
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .data import DEFAULT_CAMERA, camera_settings, read_pairs, sequence_dir

VARIANTS = ("baseline", "flow", "semantic")
MASK_COLUMNS = ("timestamp", "mask", "generation_ms", "status")
logger = logging.getLogger(__name__)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(path, contents):
    path.write_text(json.dumps(contents, indent=2, sort_keys=True, allow_nan=False) + "\n")


def identity(mode, sequence, camera, config):
    return {
        "variant": mode,
        "options": config[mode],
        "seed": config["seed"],
        "associations_sha256": digest(sequence / "associations.txt"),
        "camera_sha256": digest(camera),
        "filter_sha256": digest(Path(__file__).with_name("filters.py")),
    }


def create_masks(sequence, name, mode, output, camera, config, checkpoint, device):
    import cv2
    import numpy as np

    from .filters import OpticalFlow, Semantic

    output.mkdir(parents=True, exist_ok=True)
    destination = output / mode / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Mask cache already exists at {destination}. Use a new --masks-dir for different settings.")
    pairs = read_pairs(sequence)
    calibration = camera_settings(camera)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(config["seed"])
    if mode == "flow":
        predictor = OpticalFlow(calibration, config[mode])
        execution_device = "cpu"
        weights = None
    else:
        logger.info("%s/%s: loading SegFormer", mode, name)
        predictor = Semantic(config[mode], checkpoint, device)
        execution_device = str(predictor.device)
        if predictor.device.type == "cuda":
            execution_device = predictor.torch.cuda.get_device_name(predictor.device)
        weights = ({filename: digest(checkpoint / filename)
                    for filename in ("config.json", "preprocessor_config.json", "model.safetensors")}
                   if checkpoint else None)

    width, height = (int(calibration[f"Camera.{key}"]) for key in ("width", "height"))
    logger.info("%s/%s: generating %d masks on %s", mode, name, len(pairs), execution_device)
    with TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging)
        with (temporary / "masks.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(MASK_COLUMNS)
            for i, pair in enumerate(pairs):
                rgb = cv2.imread(str(sequence / pair.rgb), cv2.IMREAD_COLOR)
                depth = (cv2.imread(str(sequence / pair.depth), cv2.IMREAD_UNCHANGED) if mode == "flow" else None)
                if (rgb is None or rgb.shape[:2] != (height, width)
                        or (mode == "flow" and (depth is None or depth.shape != (height, width)
                                                or depth.dtype != np.uint16))):
                    raise ValueError(f"Invalid native-resolution TUM images on frame {pair.timestamp}")
                start = perf_counter()
                mask, status = predictor(rgb, depth, pair.timestamp)
                elapsed_ms = (perf_counter() - start) * 1000
                filename = f"{i:06d}.png"
                if (mask.shape != (height, width) or mask.dtype != np.uint8
                        or not cv2.imwrite(str(temporary / filename), mask)):
                    raise ValueError(f"Could not write keep mask {filename}")
                writer.writerow((f"{pair.timestamp:.6f}", filename, f"{elapsed_ms:.6f}", status))
                if (i + 1) % 100 == 0:
                    logger.info("%s/%s: %d/%d masks generated", mode, name, i + 1, len(pairs))
        json_file(temporary / "metadata.json", {
            "identity": identity(mode, sequence, camera, config),
            "device": execution_device,
            "opencv": cv2.__version__,
            "torch": str(predictor.torch.__version__) if mode == "semantic" else None,
            "torch_threads": predictor.torch.get_num_threads() if mode == "semantic" else None,
            "model_local_files": weights,
            "mask_index_sha256": digest(temporary / "masks.csv"),
        })
        temporary.rename(destination)
    print(f"{mode}/{name}: {len(pairs)} masks in {destination}")


def mask_rows(cache, sequence, camera, config, mode, pairs):
    if mode == "baseline":
        return [("", "0", "ok")] * len(pairs), None
    metadata = json.loads((cache / "metadata.json").read_text())
    if metadata["identity"] != identity(mode, sequence, camera, config):
        raise ValueError(f"{cache} was generated with different inputs or settings. Generate a fresh cache.")
    index = cache / "masks.csv"
    if metadata["mask_index_sha256"] != digest(index):
        raise ValueError(f"Mask index changed since generation: {index}")
    with index.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(pairs):
        raise ValueError(f"Mask count differs from the association count in {cache}")
    manifest_rows = []
    for row, pair in zip(rows, pairs):
        image = cache / row["mask"]
        if (abs(float(row["timestamp"]) - pair.timestamp) > 1e-6 or not image.is_file()
                or not math.isfinite(float(row["generation_ms"])) or float(row["generation_ms"]) < 0
                or not row["status"].replace("_", "").isalnum()):
            raise ValueError(f"Invalid mask entry for {pair.timestamp} in {cache}")
        manifest_rows.append((str(image), row["generation_ms"], row["status"]))
    return manifest_rows, metadata


def run_experiments(args, config, names):
    import cv2

    from .metrics import evaluate
    from .odometry import DEFAULT_OPTIONS, run_odometry

    camera = args.camera or DEFAULT_CAMERA
    calibration = camera_settings(camera)
    camera_text = camera.read_bytes()
    config = {**config, "vo": {**DEFAULT_OPTIONS, **config.get("vo", {})}}
    provenance = {
        "config": config,
        "tracker": "opencv-rgbd-vo",
        "tracker_sha256": digest(Path(__file__).with_name("odometry.py")),
        "opencv_version": cv2.__version__,
        "settings_sha256": hashlib.sha256(camera_text).hexdigest(),
        "platform": platform.platform(),
    }

    for name in names:
        sequence = sequence_dir(args.data, name)
        pairs = read_pairs(sequence)
        gt = sequence / "groundtruth.txt"
        inputs = {
            "associations_sha256": digest(sequence / "associations.txt"),
            "groundtruth_sha256": digest(gt),
        }
        for mode in args.variants:
            masks, metadata = mask_rows(args.masks_dir / mode / name, sequence, camera, config, mode, pairs)
            parent = args.runs_dir / mode / name
            parent.mkdir(parents=True, exist_ok=True)
            for number in range(1, args.repeats + 1):
                destination = parent / f"run{number:02d}"
                run_info = {
                    **provenance, **inputs, "sequence": name, "variant": mode, "run": number,
                    "masks": metadata,
                }
                if destination.exists():
                    receipt = destination / "provenance.json"
                    if (receipt.is_file() and (destination / "metrics.json").is_file()
                            and json.loads(receipt.read_text()) == run_info):
                        print(f"Reusing completed run at {destination}")
                        continue
                    raise FileExistsError(f"Conflicting run exists at {destination}. Choose a new --runs-dir.")
                with TemporaryDirectory(dir=parent) as staging:
                    work = Path(staging)
                    settings = work / "TUM3.yaml"
                    settings.write_bytes(camera_text)
                    manifest = work / "input.tsv"
                    with manifest.open("w", newline="") as stream:
                        for pair, mask in zip(pairs, masks):
                            fields = (f"{pair.timestamp:.6f}", str(sequence / pair.rgb), str(sequence / pair.depth), *mask)
                            if any("\t" in field or "\n" in field or "\r" in field for field in fields):
                                raise ValueError("Dataset and cache paths must be free from tabs and line breaks")
                            stream.write("\t".join(fields) + "\n")
                    label = f"{mode}/{name}/{destination.name}"
                    logger.info("%s: tracking %d RGB/depth pairs", label, len(pairs))
                    run_odometry(work, sequence, pairs, masks, calibration, config)
                    logger.info("%s: scoring the trajectory", label)
                    metrics = evaluate(work, gt, config["evaluation"])
                    json_file(work / "metrics.json", metrics)
                    json_file(work / "provenance.json", run_info)
                    work.rename(destination)
                    print(f"{label}: {metrics['valid_poses']}/{metrics['frames']} valid poses in {destination}",
                          flush=True)


def completed_runs(runs, name, mode):
    return [path.parent for path in sorted((runs / mode / name).glob("run*/metrics.json"))]


def comparable_runs(runs, name):
    """Group completed runs after checking their comparison settings."""
    groups = {}
    provenance = None
    for mode in VARIANTS:
        group = []
        for run in completed_runs(runs, name, mode):
            info = json.loads((run / "provenance.json").read_text())
            common = {key: value for key, value in info.items() if key not in {"run", "variant", "masks"}}
            if provenance is not None and common != provenance:
                raise ValueError(f"Runs for {name} use different settings, binaries, or data")
            if group and group[0][1]["masks"] != info["masks"]:
                raise ValueError(f"Runs for {mode}/{name} use different mask caches")
            provenance = common
            group.append((run, info))
        if group:
            groups[mode] = group
    return groups


def summary_rows(runs, names):
    for name in names:
        baseline_rpe = None
        for mode, runs_and_info in comparable_runs(runs, name).items():
            group = [json.loads((run / "metrics.json").read_text()) for run, _ in runs_and_info]
            for metric, value in group[0].items():
                if isinstance(value, dict):
                    continue
                values = [run[metric] for run in group if run[metric] is not None]
                mean = statistics.mean(values) if values else None
                gain = None
                if metric == "rpe_trans_median_m":
                    if mode == "baseline":
                        baseline_rpe = mean
                    elif baseline_rpe and mean is not None:
                        gain = 100 * (baseline_rpe - mean) / baseline_rpe
                yield {
                    "sequence": name, "variant": mode, "runs": len(group), "scored_runs": len(values),
                    "metric": metric, "mean": mean,
                    "stddev": statistics.stdev(values) if len(values) > 1 else None,
                    "rpe_reduction_vs_baseline_pct": gain,
                }


def summarize(runs, names):
    columns = ("sequence", "variant", "runs", "scored_runs", "metric", "mean", "stddev",
               "rpe_reduction_vs_baseline_pct")
    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    writer.writerows(summary_rows(runs, names))
