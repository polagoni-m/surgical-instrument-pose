# surgical-instrument-pose

![Keypoint predictions on held-out SurgPose test sequence 30](docs/media/demo.gif)

*The repo's `fpn_limbs` keypoint model on held-out SurgPose test sequence 30, left view (benchtop ex-vivo tissue, dVRK; every 8th frame, first part of the sequence): green = labelled keypoints, red = predicted 10-keypoint skeleton. Images: SurgPose dataset, Wu et al., ICRA 2025, CC BY 4.0.*

2D keypoint estimation for articulated robotic surgical instruments on the public
**SurgPose** dataset. The repo has a PyTorch model designed for the task (multi-scale
heatmap head plus an auxiliary limb-orientation field and sub-pixel decoding),
baselines and an ablation, ONNX export with parity checks, and a **C++17 ONNX
Runtime inference library and CLI** with a latency benchmark (CPU and CUDA execution
providers, FP32/FP16/INT8).

> Research and portfolio project. It uses a public benchtop dataset (ex-vivo tissue,
> dVRK robot), it is small-data, and it makes no claim about use on patients.

![PCK curves](results/plots/pck_curves.png)

## Problem

For each endoscope frame (1400x986), predict 10 named keypoints: 5 per instrument
(PSM1 and PSM3), following the SurgPose marker layout:

```
shaft --> wrist --> jaw_base --> tip_a
                             \-> tip_b
```

This is not a human-pose problem with new labels. The parts are thin metal
structures a few pixels wide after downscaling, the two jaw tips are near-symmetric,
the shaft marker sits on a featureless cylinder, and specular tissue looks like metal.

## Dataset and licence

| | |
|---|---|
| Dataset | SurgPose: a Dataset for Articulated Robotic Surgical Tool Pose Estimation and Tracking (Wu et al., ICRA 2025) |
| Source | Zenodo record [15278516](https://zenodo.org/records/15278516), DOI 10.5281/zenodo.15278516 |
| Access | Open download, no account or registration |
| Licence | **CC BY 4.0** (attribution required; see the citation below) |
| Labels | UV-fluorescent paint markers recorded in a replayed trajectory and segmented with SAM 2; marker centres are the keypoints |
| Used here | 25 of the 34 sequences, both stereo views, every 8th frame (126 frames per view per sequence) |
| Integrity | `data_manifest/surgpose_sha256.txt` (SHA-256 of every zip used); Zenodo file list with sizes and MD5s in `data_manifest/zenodo_files.json` |

No dataset files are committed. `scripts/download_surgpose.sh` fetches the zips and
checks them against the SHA-256 list. Nine sequences (1, 2, 3, 6, 8, 11, 12, 17, 21)
are missing because Zenodo returned HTTP 403 (rate limiting) on repeated attempts
during this work. The split file records that, and the download script fetches one
file at a time to avoid the problem.

**Split (by sequence, no leakage).** Both stereo views of a sequence always stay in
the same split. The authors' protocol trains on 0-19 and holds out 20-33. Here:

| split | sequences | frames (both views) | use |
|---|---|---|---|
| train | 0, 4, 5, 7, 9, 10, 13, 14, 15, 16, 18, 19 | 3024 | training |
| val | 20, 22, 23 | 756 | checkpoint selection, INT8 calibration |
| test | 24-33 | 2520 | reported once per model |

## Model design

All models use the same ImageNet-pretrained ResNet-18 backbone, 448x320 input, and
stride-4 outputs, so the differences come from the head, the losses and the decoding.

| id | model | idea |
|---|---|---|
| B0 | `regress` | global pool + FC, L1 on normalised coordinates |
| B1 | `deconv` | SimpleBaseline: C5 (stride 32) -> 3 transposed convs -> heatmaps |
| | `deconv_limbs` | B1 + limb field |
| | `fpn` | top-down fusion of C2..C5 (FPN-style) -> heatmaps |
| **ours** | `fpn_limbs` | FPN fusion + heatmaps + **auxiliary limb-orientation field** |

* **Multi-scale fusion.** Jaw tips are 2-4 px wide at 448x320. The FPN neck brings
  the stride-4 C2 features into the head instead of rebuilding them from stride 32.
* **Limb-orientation field (training only).** For each of the 8 skeleton edges, two
  extra output channels regress the unit vector along the edge on pixels within 1.5
  cells of the segment, and zero elsewhere (the part-affinity idea from OpenPose).
  It is a shape prior for a thin rigid tool. The head is dropped at export, so it
  adds no inference cost.
* **Sub-pixel decoding.** A per-axis parabola fit on the log-heatmap around the
  argmax. That is exact for a Gaussian peak and removes most of the stride-4
  quantisation (up to about 6 frame px). The same code exists in Python
  (`sipose/decode.py`) and C++ (`cpp/src/core.cpp`).
* **Deterministic preprocessing defined in the repo** (`sipose/preprocess.py`):
  bilinear resize with half-pixel centres, round to uint8, ImageNet normalisation. The
  C++ implementation is bit-identical (tested), so training and inference see the
  same tensor.

Training: AdamW, OneCycle (max LR 1e-3), 24 epochs, batch 8, AMP. Augmentation is a
random affine (scale and rotation +/-15 %/deg, translation +/-8 %) applied jointly to
the image and keypoints, plus photometric jitter. There is no horizontal flip,
because flipping swaps arm identity and jaw chirality. In all 7 training runs, each
image kept one fixed random augmentation for the whole run.
Peak GPU memory is about 1.1 GB. Checkpoints are selected on validation mean error.

## Results

All numbers come from the runs in this repo (`results/`, logs in `results/logs/`).
Errors are in pixels of the original **1400x986** frame, over every annotated
keypoint of the **test split** (10 held-out sequences, 2520 frames, 25135 keypoints).
Each model was trained once with seed 0. The checkpoint was chosen on validation,
and the test split was evaluated once.

| Model | decode | mean err (px) | median (px) | PCK@5 | PCK@10 | PCK@20 | PCK@40 |
|---|---|---|---|---|---|---|---|
| B0 direct regression | regression | 26.06 | 21.17 | 7.4 | 21.7 | 47.4 | 80.8 |
| B1 deconv heatmaps (SimpleBaseline-style) | argmax | 16.92 | 11.97 | 13.9 | 40.8 | 73.0 | 92.2 |
| B1 deconv heatmaps | sub-pixel | 16.03 | 10.80 | 18.7 | 46.7 | 74.4 | 92.4 |
| B1 + limb field | sub-pixel | 15.35 | 10.31 | 20.7 | 48.7 | 76.4 | 93.0 |
| FPN fusion, no limb field | sub-pixel | 14.21 | 8.37 | 28.7 | 57.1 | 80.2 | 92.6 |
| **Ours: FPN fusion + limb field** | argmax | 14.98 | 9.49 | 19.7 | 52.7 | 80.2 | 92.6 |
| **Ours: FPN fusion + limb field** | **sub-pixel** | **13.79** | **7.90** | **30.3** | **59.8** | **81.6** | **92.9** |

PCK is the percentage of keypoints within the threshold, in frame pixels.
`results/summary.md` also has the argmax rows for every model.

What the ablation shows (single seed, so read the small gaps with care; see the seed check below):

* **Heatmaps vs regression** is the largest effect: mean error goes from 26.1 to 16.0 px.
* **Multi-scale fusion** (deconv to FPN): PCK@10 goes from 46.7 % to 57.1 %, mean error from 16.0 to 14.2 px.
* **Limb-orientation field:** it lowers the error on both necks (deconv 16.03 to 15.35 px,
  FPN 14.21 to 13.79 px) at zero inference cost, but the FPN gain is about the size of
  the seed-to-seed spread (see the seed check below).
* **Sub-pixel decoding:** with the same weights it lowers mean error by 0.9-1.2 px and
  raises PCK@5 by about 50 % relative (19.7 % to 30.3 % for ours).
* **Tip symmetry:** letting tip_a and tip_b swap changes the error by only 0.01 px
  (13.78 vs 13.79), so jaw-label confusion is not a failure mode here.
* **Where it fails:** the per-keypoint table shows the shaft markers are hardest
  (PSM3 shaft: 28.2 px mean). The marker sits on a featureless black cylinder, so its
  position along the shaft axis is weakly determined by appearance. The PSM3 arm has
  higher mean error than PSM1 at the shaft, wrist, jaw base and tip B (11.92 vs 8.54 px),
  and lower at tip A (9.47 vs 11.65 px). The gap between mean (13.8 px) and median (7.9 px)
  comes from a tail of gross errors (PCK@40 is 92.9 %, so about 7 % of keypoints are
  more than 40 px off).

**Seed check.** The two FPN variants were retrained with a second seed, to see whether
the limb-field gain is larger than run-to-run noise:

| model | seed 0 mean (px) | seed 1 mean (px) | seed 0 PCK@10 | seed 1 PCK@10 |
|---|---|---|---|---|
| FPN, no limb field | 14.21 | 14.63 | 57.1 | 55.7 |
| FPN + limb field (ours) | 13.79 | 14.33 | 59.8 | 58.6 |

The limb field wins in both paired seeds (by 0.42 and 0.30 px mean error, and +2.7
and +2.9 points PCK@10). However, the seed-to-seed spread of one model (0.4-0.5 px)
is about the same size as that gain. Treat it as a consistent but small
improvement, not a definitive one. The headline numbers above are seed 0.

### Per-keypoint (ours, test split)

| keypoint | n | mean err (px) | PCK@10 | PCK@20 |
|---|---|---|---|---|
| psm1_shaft | 2485 | 16.73 | 46.4 | 67.4 |
| psm1_wrist | 2520 | 9.47 | 66.1 | 91.9 |
| psm1_jaw_base | 2520 | 11.12 | 60.6 | 88.7 |
| psm1_tip_a | 2519 | 11.65 | 73.0 | 89.8 |
| psm1_tip_b | 2520 | 8.54 | 76.0 | 93.3 |
| psm3_shaft | 2497 | 28.23 | 34.2 | 57.4 |
| psm3_wrist | 2520 | 14.68 | 36.2 | 70.1 |
| psm3_jaw_base | 2520 | 16.30 | 65.6 | 75.4 |
| psm3_tip_a | 2520 | 9.47 | 69.7 | 92.9 |
| psm3_tip_b | 2514 | 11.92 | 70.1 | 88.2 |

![per keypoint](results/plots/per_keypoint.png)

![qualitative](results/plots/qualitative.png)

*Test frames (SurgPose, CC BY 4.0), green = ground truth, red = prediction.*

### Export, parity and reduced precision

| check | result |
|---|---|
| PyTorch (CPU) vs ONNX Runtime CPU, 64 test frames | heatmap max abs diff **1.8e-6**; keypoint max shift 3e-5 input px |
| Python vs C++ preprocessing (CI fixture) | max abs diff < 1e-5 (gtest), fused vs reference C++ path **bit-identical** |
| End to end, full-res frames: PyTorch pipeline vs `sipose_cli` (9 frames) | keypoint shift mean **0.0004 px**, max 0.0006 px |

Accuracy of the **C++ path** (`sipose_eval`) on the whole test split, compared with
the PyTorch predictions:

| variant | EP | mean err (px) | PCK@5 | PCK@10 | PCK@20 | shift vs PyTorch: mean / p99 / max (px) |
|---|---|---|---|---|---|---|
| PyTorch FP32 (reference) | - | 13.794 | 30.33 | 59.82 | 81.56 | - |
| ONNX FP32 | CPU | 13.794 | 30.33 | 59.82 | 81.56 | 0.009 / 0.035 / 4.3 |
| ONNX FP32 | CUDA | 13.794 | 30.34 | 59.82 | 81.55 | 0.013 / 0.046 / 11.9 |
| ONNX FP16 | CUDA | 13.794 | 30.32 | 59.82 | 81.56 | 0.037 / 0.150 / 11.9 |
| ONNX INT8 (static QDQ) | CPU | 13.873 | 29.98 | 59.77 | 81.40 | 1.29 / 5.62 / 1341 |

The PyTorch reference predictions were computed on the GPU, where cuDNN may use TF32
for convolutions. The rare multi-pixel maxima for FP32 and FP16 are near-tied heatmap
peaks that flip between neighbouring cells. **FP16 has no measurable accuracy
drift. INT8 adds +0.08 px mean error**, but its maximum shows that quantisation
occasionally moves a peak to a different structure altogether (1341 px is a jump
across the frame). If INT8 were used, the score threshold and a temporal check
would need to guard against that.

## C++ inference service

```
cpp/
  include/sipose/core.hpp     preprocessing + decoding (no ONNX Runtime dependency)
  include/sipose/engine.hpp   ONNX Runtime session wrapper (CPU or CUDA EP)
  apps/sipose_cli.cpp         images -> JSON keypoints
  apps/sipose_bench.cpp       latency benchmark (warmup, p50/p95/p99, stage breakdown)
  apps/sipose_eval.cpp        batch inference for accuracy checks of the C++ path
  tests/                      gtest: preprocessing, decoding, stats, parity with Python
```

```bash
$ build/cpp/sipose_cli --model models/sipose_fpn_limbs.onnx frame.png
[
{"image": "frame.png", "provider": "CPUExecutionProvider", "ms": {...},
 "keypoints": {"psm1_shaft": [x, y, score], ..., "psm3_tip_b": [x, y, score]}}
]
```

## Latency

`sipose_bench`, end to end per call (C++ preprocessing of a **1400x986** PNG-decoded
frame, ONNX Runtime 1.32.0 `Run`, decoding). There were 30 warmup calls, then 100
timed calls (CPU) or 300 (CUDA) per batch size. The host was a laptop: AMD Ryzen 5
8645HS (12 logical CPUs), RTX 4050 Laptop GPU (6 GB), under WSL2 Ubuntu 24.04. Other
jobs share this machine, and CPU load was seen to rise during the last (INT8) runs
(observed, not recorded in the log), so treat those tails with care. Raw JSON:
`results/latency/`; console output: `results/logs/latency.log`.

| model | EP | intra-op threads | batch | p50 (ms) | p95 (ms) | p99 (ms) | frames/s | preprocess p50 | inference p50 |
|---|---|---|---|---|---|---|---|---|---|
| FP32 | CPU | 1 | 1 | 127.6 | 160.4 | 299.9 | 7.1 | 2.1 | 125.5 |
| FP32 | CPU | default | 1 | 48.8 | 78.2 | 105.3 | 19.0 | 3.0 | 45.7 |
| FP32 | CPU | default | 8 | 407.4 | 605.7 | 658.4 | 18.5 | 27.8 | 381.1 |
| INT8 | CPU | default | 1 | **22.7** | 38.0 | 58.2 | 42.5 | 3.1 | 19.0 |
| INT8 | CPU | default | 8 | 151.9 | 270.0 | 336.1 | 49.3 | 30.3 | 113.6 |
| FP32 | CUDA | - | 1 | 6.55 | 11.47 | 14.76 | 139.7 | 2.6 | 3.7 |
| FP32 | CUDA | - | 4 | 23.0 | 26.9 | 30.6 | 171.3 | 10.5 | 11.8 |
| FP32 | CUDA | - | 8 | 43.6 | 50.2 | 52.3 | 181.9 | 19.3 | 23.5 |
| FP16 | CUDA | - | 1 | **5.25** | 7.62 | 11.18 | 178.5 | 2.1 | 3.0 |
| FP16 | CUDA | - | 4 | 17.6 | 22.3 | 31.5 | 218.8 | 9.7 | 7.4 |
| FP16 | CUDA | - | 8 | 40.8 | 45.8 | 49.9 | 199.0 | 22.7 | 17.3 |

Full table, including batch 4 on CPU: `results/summary.md`. Observations:

* On CUDA, **CPU preprocessing is 40-56 % of the end-to-end p50**. The fused
  single-pass preprocessing (bit-identical to the reference) measured 2.62 ms vs
  2.86 ms preprocessing p50 (batch 1, CUDA, `fp32_refpre` row in the summary). These
  were separate invocations and the end-to-end p50 was not lower (6.55 vs 6.33 ms), so
  the gain is small and within run-to-run noise. The bigger
  next steps are GPU-side resize/normalise or preprocessing frames in parallel,
  since frames in a batch are currently preprocessed one after another. That is
  why batch 8 barely beats batch 4 in frames/s.
* FP16 cuts CUDA inference time by 19-37 % with no accuracy change (table above).
* Static INT8 is 2.4x faster than FP32 for CPU inference at batch 1 (19.0 vs
  45.7 ms), at +0.08 px mean error.

## Tests and CI

* `pytest` (synthetic fixtures only, no dataset needed): metric maths, heatmap and
  limb-field targets, sub-pixel decoding, coordinate round trips, preprocessing vs
  OpenCV (<= 1 LSB), dataset and augmentation consistency, split disjointness, model
  shapes, and PyTorch-vs-ONNX Runtime parity.
* `ctest` / gtest: resize and normalisation, fused-vs-reference preprocessing
  (bit-identical), decoding, percentile maths, and **cross-language parity** against
  fixtures written by `scripts/make_cpp_fixture.py` (preprocessed tensor, ONNX Runtime
  heatmaps, decoded keypoints).
* GitHub Actions (`.github/workflows/ci.yml`, `ubuntu-24.04`, CPU only): ruff lint
  and format check, pytest, ONNX Runtime download with a SHA-256 check, a
  random-weight parity fixture, the CMake build, and ctest.
  `scripts/ci_local.sh` runs the same steps; the local log is
  `results/logs/ci_local.log`.

## Reproduce

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

scripts/download_surgpose.sh data/zips                     # SHA-256 checked
python scripts/build_cache.py --zips data/zips --cache data/cache --step 8

for c in regress deconv deconv_limbs fpn fpn_limbs; do
  python scripts/train.py    --config configs/$c.json --cache data/cache --out runs/$c
  python scripts/evaluate.py --ckpt runs/$c/best.pt --cache data/cache --split-name test --out results/$c
done

python scripts/export_onnx.py --ckpt runs/fpn_limbs/best.pt --out models/sipose_fpn_limbs.onnx \
    --cache data/cache --report results/onnx_parity.json
python scripts/quantize.py --onnx models/sipose_fpn_limbs.onnx --cache data/cache   # FP16 + INT8

# C++ (ONNX Runtime 1.32.0 release tarball, CPU or gpu_cuda12 build)
cmake -S cpp -B build/cpp -DONNXRUNTIME_ROOT=$PWD/third_party/onnxruntime-linux-x64-gpu_cuda12-1.32.0
cmake --build build/cpp -j
python scripts/eval_cpp.py --bin build/cpp/sipose_eval --cache data/cache \
    --torch-pred results/fpn_limbs/pred_test.npy --out results/cpp_eval.json \
    --variant fp32_cpu:models/sipose_fpn_limbs.onnx:cpu --variant fp16_cuda:models/sipose_fpn_limbs_fp16.onnx:cuda
scripts/run_latency.sh build/cpp models/sipose_fpn_limbs.onnx models/sipose_fpn_limbs_fp16.onnx frame.png
python scripts/make_report.py
```

The CUDA EP of the ONNX Runtime `gpu_cuda12` release needs a CUDA 12 runtime of
12.5 or newer, cuBLAS 12 and cuDNN 9 on `LD_LIBRARY_PATH`. Here they came from pip
wheels installed into a local folder, with no system changes.

## Limitations

* **Data:** one public benchtop dataset (dVRK, ex-vivo tissue, one camera rig), 12
  training trajectories, two instruments per frame. Results say nothing about other
  procedures, instruments, smoke, blood or camera systems.
* **Labels** come from UV-paint markers and SAM 2 propagation over a replayed
  trajectory, so they carry their own noise. Errors of a few pixels are near that
  floor, and PCK@5 should be read with that in mind.
* **Single frame:** no temporal model or tracking. Each frame is independent.
* **Arm identity** (PSM1 vs PSM3) is learned from appearance and position. Arms
  crossing over would break that assumption.
* **Fixed pixel thresholds** do not adapt to instrument scale or depth.
* **Latency** was measured on one laptop (RTX 4050 Laptop GPU, WSL2) that other
  jobs share, and CPU load rose during the last (INT8) runs. Treat the absolute numbers, and especially p99, as indicative. The
  relative comparisons were measured back to back.
* **Seeds:** each model was trained once (the FPN pair twice). Differences of about
  0.5 px are within seed noise.
* Research and portfolio code only: it is not validated for use on patients and must not
  guide any intervention.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.

## Citation

```
@inproceedings{wu2025surgpose,
  title     = {SurgPose: a Dataset for Articulated Robotic Surgical Tool Pose Estimation and Tracking},
  author    = {Wu, Zijian and Schmidt, Adam and Moore, Randy and Zhou, Haoying and Banks, Alexandre and Kazanzides, Peter and Salcudean, Septimiu E.},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2025}
}
```
Data: SurgPose, Zenodo, DOI 10.5281/zenodo.15278516, licensed CC BY 4.0. This repo
contains no SurgPose videos or label files; `results/plots/qualitative.png` shows a few
downscaled SurgPose test frames with keypoint overlays (adapted, CC BY 4.0, credit as
above). Code licence: MIT (`LICENSE`). Third-party code: `cpp/third_party/stb/stb_image.h`
(public domain / MIT).
