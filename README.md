# DynVO

DynVO compares three RGB-D visual odometry variants on the TUM Freiburg 3 benchmark. The runner estimates motion between frames from ORB matches, depth, and PnP–RANSAC. The baseline uses all extracted keypoints, while the flow and semantic variants apply cached keep masks to the same features. Odometry retains a single reference frame and its pose.

The evaluation uses the same settings on all four sequences, `sitting_xyz`, `walking_static`, `walking_xyz`, and `walking_halfsphere`.

## Results

The scorecard compares both filters with the unfiltered baseline across four TUM Freiburg 3 sequences, with one run per method and sequence. Positive values indicate lower error, higher pose coverage, or shorter frame time, depending on the panel.

![DynVO scorecard showing changes in translational RPE, valid-pose coverage, shared two-second ATE, and frame time relative to the baseline](assets/results-scorecard.png)

- **Optical flow** reduced median translational relative pose error (RPE) by 0.5–7.0% across the four sequences. The largest reduction was on `walking_xyz`.
- **Semantic filtering** reduced absolute trajectory error (ATE) on shared two-second windows by 19.0% on `walking_static` and 52.1% on `walking_xyz`. It lowered pose coverage on three sequences.
- **Processing time** increased for both filters on all four sequences.

## Download and prepare project materials

Run the commands from the project root. The current RGB-D runner uses the Python dependencies and the bundled Freiburg 3 calibration. The legacy build prepares `third_party/`. [Legacy build instructions](#optional-legacy-orb-slam3-build)

### 1. Set up Python

Use Python 3.12 or 3.13. The example selects 3.13. Use `python3.12` if that is your installed version, or reuse an existing virtual environment with either version.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. Download and prepare the TUM sequences

On Ubuntu, install `wget` with `sudo apt install wget` if you need the downloader. The command below prepares all four sequences. It downloads or resumes archives in `data/archives/`, extracts them under `data/tum/`, and writes each `associations.txt` using a 20 ms RGB/depth matching tolerance. Omit `--download` to work from local archives or extracted sequences. Add `--sequence sitting_xyz` to prepare just the smoke-test sequence. [TUM benchmark downloads](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)

```bash
.venv/bin/python -m dynvo prepare --download
```

### 3. Set up SegFormer for the semantic variant

For CPU inference, install the pinned CPU build of PyTorch first. If your virtual environment already has CUDA-enabled PyTorch 2.9.1, start with the second command. [PyTorch installation](https://pytorch.org/get-started/locally/)

```bash
.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-semantic.txt
```

`masks semantic` fetches the pinned checkpoint on first use. To download the three required files ahead of time, run the command below after installing the semantic requirements. Then pass `--checkpoint models/segformer-b0-ade20k` to `masks semantic`. [SegFormer checkpoint](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd)

```bash
.venv/bin/hf download nvidia/segformer-b0-finetuned-ade-512-512 \
  config.json preprocessor_config.json model.safetensors \
  --revision 489d5cd --local-dir models/segformer-b0-ade20k
```

### 4. Generate the mask caches

The full comparison uses flow and semantic masks for all four sequences. `--device auto` uses CUDA when PyTorch detects it and CPU otherwise. Use `--device cpu` to select CPU explicitly.

```bash
.venv/bin/python -m dynvo masks flow
.venv/bin/python -m dynvo masks semantic --device auto
```

The mask commands save their outputs under `masks/`. Reuse existing caches that match your inputs and settings. When generating new caches in a different `--masks-dir`, pass that directory to both mask commands and to `run`.

### Optional legacy ORB-SLAM3 build

On Ubuntu, install the native build dependencies and use GCC 13, the compiler used by the existing legacy build.

```bash
sudo apt update
sudo apt install git build-essential gcc-13 g++-13 cmake pkg-config \
  libopencv-dev libeigen3-dev libegl-dev libopengl-dev libepoxy-dev libx11-dev
CC=gcc-13 CXX=g++-13 .venv/bin/python -m dynvo build --jobs 2
```

`build` fetches missing ORB-SLAM3 and Pangolin source trees into `third_party/`. It applies the DynVO source hooks, builds `third_party/ORB_SLAM3/build/bin/dynvo_rgbd`, and extracts the bundled ORB vocabulary. The default `run` command uses the Python runner.

## Run the evaluation

### Quick baseline check

After preparing the data, run the baseline on one sequence. This uses only the Python requirements and the selected TUM sequence.

```bash
.venv/bin/python -m dynvo run --sequence sitting_xyz --variants baseline \
  --runs-dir runs/vo-smoke
```

The smoke test writes `CameraTrajectory.txt`, `frames.csv`, `metrics.json`, `provenance.json`, and `vo.log` under `runs/vo-smoke/baseline/sitting_xyz/run01/`. The project computes the metrics directly from the pose and frame logs.

### Compare all variants

After preparing the sequences and both mask caches, run the comparison and summarize the results.

```bash
.venv/bin/python -m dynvo run
.venv/bin/python -m dynvo summarize > runs/evaluation.csv
```

Use the same [experiment.json](experiment.json) for mask generation and evaluation. Full runs default to `runs/experiment/`. Repeating the same run command reuses completed runs with matching provenance.

The default evaluates each of three variants once on each of four sequences, for 12 runs. Add `--repeats N` to request more runs. The summary includes the mean across saved runs, sample standard deviation when at least two runs are scored, scored run count, and percentage change versus baseline for median translational RPE. Read the RPE results alongside pose coverage, tracking losses, and restarts.

Run `.venv/bin/python -m dynvo window-ate` to compare ATE on shared 2-second windows from saved trajectories. The report includes median error and the number of windows each variant completed.

Generate figures from saved runs with `.venv/bin/python -m dynvo plot`. The full comparison writes to `runs/experiment/plots/`. To plot the smoke test, use `.venv/bin/python -m dynvo plot --runs-dir runs/vo-smoke`.

The earlier ORB-SLAM3 runs in `runs/smoke/` can still be summarized and plotted separately. Use a fresh `--runs-dir` if you previously ran ORB-SLAM3 in the directory where you want to save odometry results.

TUM RGB-D data is licensed under CC BY 4.0 unless stated otherwise. Cite Sturm et al., *A Benchmark for the Evaluation of RGB-D SLAM Systems*, IROS 2012, when using the data. The Freiburg 3 calibration file comes from ORB-SLAM3. The legacy native integration files link against ORB-SLAM3, which is GPLv3. [TUM benchmark and attribution](https://cvg.cit.tum.de/data/datasets/rgbd-dataset#license) · [ORB-SLAM3 license](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/LICENSE)
