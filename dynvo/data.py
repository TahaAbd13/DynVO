"""TUM archive, association, and calibration handling."""

import logging
import math
import re
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

SEQUENCES = ("sitting_xyz", "walking_static", "walking_xyz", "walking_halfsphere")
URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg3"
DEFAULT_CAMERA = Path(__file__).with_name("TUM3.yaml")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Pair:
    timestamp: float
    rgb: str
    depth_timestamp: float
    depth: str


def sequence_dir(data: Path, name: str) -> Path:
    return data / f"rgbd_dataset_freiburg3_{name}"


def source_rows(path):
    with path.open() as stream:
        for line in stream:
            row = line.partition("#")[0].split()
            if row:
                yield row


def timestamps(path):
    entries = [(float(t), image) for t, image in source_rows(path)]
    entries.sort()
    if not entries or any(not math.isfinite(t) for t, _ in entries):
        raise ValueError(f"Expected finite timestamps in {path}")
    if any(a[0] == b[0] for a, b in zip(entries, entries[1:])):
        raise ValueError(f"Duplicate timestamps in {path}")
    return entries


def associate(rgb, depth, tolerance=0.02):
    """Greedy one-to-one matching by increasing absolute timestamp difference."""
    from bisect import bisect_left, bisect_right

    depth_times = [time for time, _ in depth]
    candidates = []
    for i, (time, _) in enumerate(rgb):
        first = bisect_left(depth_times, time - tolerance)
        last = bisect_right(depth_times, time + tolerance)
        for j in range(first, last):
            difference = abs(time - depth_times[j])
            if difference < tolerance:
                candidates.append((difference, i, j))
    used_rgb, used_depth = set(), set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i not in used_rgb and j not in used_depth:
            used_rgb.add(i)
            used_depth.add(j)
            pairs.append(Pair(*rgb[i], *depth[j]))
    return sorted(pairs, key=lambda pair: pair.timestamp)


def read_pairs(directory):
    path = directory / "associations.txt"
    pairs = [Pair(float(t), rgb, float(d), depth) for t, rgb, d, depth in source_rows(path)]
    if not pairs:
        raise ValueError(f"No image pairs in {path}")
    for pair in pairs:
        if not math.isfinite(pair.timestamp) or not math.isfinite(pair.depth_timestamp):
            raise ValueError(f"Non-finite timestamp in {path}")
        for image in (pair.rgb, pair.depth):
            relative = Path(image)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid image path in {path}: {image}")
            if not (directory / relative).is_file():
                raise FileNotFoundError(directory / relative)
    if any(b.timestamp <= a.timestamp for a, b in zip(pairs, pairs[1:])):
        raise ValueError(f"RGB timestamps must increase in {path}")
    return pairs


def prepare(data, archives, name, download=False, *, verbose=True):
    directory = sequence_dir(data, name)
    expected = ("rgb.txt", "depth.txt", "groundtruth.txt")
    if not all((directory / entry).is_file() for entry in expected):
        archive = archives / f"{directory.name}.tgz"
        if download:
            archives.mkdir(parents=True, exist_ok=True)
            logger.info("%s: fetching %s", name, archive.name)
            command = ["wget", "-c", "-P", str(archives), f"{URL}/{archive.name}"]
            if not verbose:
                command.insert(1, "--no-verbose")
            subprocess.run(command, check=True)
        if not archive.is_file():
            raise FileNotFoundError(f"{archive} is missing. Run prepare with --download or place the archive there.")
        if directory.exists():
            raise ValueError(f"{directory} contains an incomplete extraction. Move it aside before retrying.")
        data.mkdir(parents=True, exist_ok=True)
        logger.info("%s: extracting %s", name, archive)
        with TemporaryDirectory(dir=data) as staging:
            try:
                with tarfile.open(archive, "r:gz") as stream:
                    stream.extractall(staging, filter="data")
            except (tarfile.TarError, EOFError) as error:
                raise ValueError(f"Cannot extract {archive}. Verify the archive or resume its download.") from error
            extracted = Path(staging) / directory.name
            if not all((extracted / entry).is_file() for entry in expected):
                raise ValueError(f"{archive} is missing required TUM index files")
            extracted.rename(directory)
    logger.info("%s: pairing RGB and depth timestamps in %s", name, directory)
    pairs = associate(timestamps(directory / "rgb.txt"), timestamps(directory / "depth.txt"))
    path = directory / "associations.txt"
    if not pairs:
        raise ValueError(f"Found no RGB/depth pairs in {directory}")
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            for pair in pairs:
                stream.write(f"{pair.timestamp:.6f} {pair.rgb} {pair.depth_timestamp:.6f} {pair.depth}\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{name}: {len(pairs)} pairs")


def camera_settings(path):
    """Read the scalar Freiburg 3 keys shared by ORB-SLAM3 and optical flow."""
    keys = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"([\w.]+)\s*:\s*([-+\d.eE]+)\s*(?:#.*)?", line.strip())
        if match:
            keys[match[1]] = float(match[2])
    required = ("Camera1.fx", "Camera1.fy", "Camera1.cx", "Camera1.cy",
                "Camera.width", "Camera.height", "RGBD.DepthMapFactor")
    if any(key not in keys for key in required):
        raise ValueError(f"Expected Freiburg 3 calibration fields in {path}")
    if keys["Camera1.fx"] <= 0 or keys["Camera1.fy"] <= 0 or keys["RGBD.DepthMapFactor"] <= 0:
        raise ValueError("Focal lengths and depth scale must be positive")
    new_width = keys.get("Camera.newWidth", keys["Camera.width"])
    new_height = keys.get("Camera.newHeight", keys["Camera.height"])
    if (new_width, new_height) != (keys["Camera.width"], keys["Camera.height"]):
        raise ValueError("Use the native Freiburg 3 image size for all configurations")
    return keys


