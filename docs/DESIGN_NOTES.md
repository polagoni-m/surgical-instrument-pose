# Design notes

These notes summarise the pipeline, the formulas the code implements, the main design choices and where each
headline number comes from. The full result tables, latency tables and the dataset licence are in the
[README](../README.md).

## What it does

The repository predicts 10 named 2D keypoints (shaft, wrist, jaw base and two jaw tips for each of the PSM1 and
PSM3 instruments) in 1400x986 endoscope frames from the public SurgPose dataset (CC BY 4.0, benchtop recordings
on ex-vivo tissue). A PyTorch model with a ResNet-18 backbone, an FPN-style neck, a heatmap head and a
training-only limb-orientation head is compared with a regression baseline, a deconvolution heatmap baseline and
an ablation. The chosen model is exported to ONNX, checked for parity, reduced to FP16 and INT8, and run through
a C++17 ONNX Runtime library and CLI with a latency benchmark. The images and labels are real recorded data; the
results are offline evaluations on held-out sequences, with no use on patients.

## How it works

```mermaid
flowchart LR
    Z[SurgPose zips<br/>scripts/download_surgpose.sh<br/>SHA-256 checked] --> C[scripts/build_cache.py<br/>every 8th frame, uint8 cache]
    C --> D[sipose/data.py<br/>split by sequence, affine + photometric aug]
    D --> T[sipose/targets.py<br/>Gaussian heatmaps, limb fields]
    T --> TR[scripts/train.py<br/>AdamW, OneCycle, AMP]
    M[sipose/model.py<br/>ResNet-18 + FPN or deconv neck] --> TR
    TR --> EV[scripts/evaluate.py<br/>sipose/decode.py + sipose/metrics.py]
    EV --> R1[results/*/metrics_test.json]
    TR --> EX[scripts/export_onnx.py<br/>heatmap head only]
    EX --> Q[scripts/quantize.py<br/>FP16, static INT8 QDQ]
    EX --> CPP[cpp/src/core.cpp + engine.cpp<br/>sipose_cli / sipose_eval / sipose_bench]
    Q --> CPP
    CPP --> R2[results/cpp_eval_*.json<br/>results/cpp_parity.json<br/>results/latency/*.json]
    R1 --> REP[scripts/make_report.py]
    R2 --> REP
    REP --> S[results/summary.md<br/>results/plots/*.png]
```

Stages:

1. **Data.** [`scripts/download_surgpose.sh`](../scripts/download_surgpose.sh) fetches the zips and checks them
   against [`data_manifest/surgpose_sha256.txt`](../data_manifest/surgpose_sha256.txt);
   [`scripts/build_cache.py`](../scripts/build_cache.py) stores every 8th frame, resized by the shared
   preprocessing; [`configs/split.json`](../configs/split.json) fixes the sequence-level split.
2. **Preprocessing.** [`sipose/preprocess.py`](../sipose/preprocess.py) resizes bilinearly to 448x320 with
   half-pixel centres, rounds to uint8 and applies ImageNet normalisation; [`cpp/src/core.cpp`](../cpp/src/core.cpp)
   implements the same arithmetic.
3. **Dataset and augmentation.** [`sipose/data.py`](../sipose/data.py) applies a joint random affine to image and
   keypoints plus photometric jitter (no horizontal flip); [`sipose/skeleton.py`](../sipose/skeleton.py) names the
   keypoints and the 8 skeleton edges.
4. **Targets.** [`sipose/targets.py`](../sipose/targets.py) builds one Gaussian heatmap per keypoint and a
   two-channel unit-vector field per limb at stride 4.
5. **Model and training.** [`sipose/model.py`](../sipose/model.py) (`PoseNet`, `build_model`) holds the deconv and
   FPN necks and the heatmap and limb heads; [`scripts/train.py`](../scripts/train.py) (`losses`, `main`) trains
   with the configs in [`configs/`](../configs/).
6. **Decoding and metrics.** [`sipose/decode.py`](../sipose/decode.py) takes the argmax, the sub-pixel offset and
   maps cells back to frame pixels; [`sipose/metrics.py`](../sipose/metrics.py) and
   [`sipose/evaluation.py`](../sipose/evaluation.py) compute errors and PCK; [`scripts/evaluate.py`](../scripts/evaluate.py)
   writes the metrics JSON.
7. **Export and precision.** [`scripts/export_onnx.py`](../scripts/export_onnx.py) exports the heatmap output only
   and checks PyTorch vs ONNX Runtime; [`scripts/quantize.py`](../scripts/quantize.py) makes the FP16 model and a
   static INT8 model calibrated on the validation split.
8. **C++ path.** [`cpp/src/core.cpp`](../cpp/src/core.cpp) (preprocessing, decoding),
   [`cpp/src/engine.cpp`](../cpp/src/engine.cpp) (ONNX Runtime session, CPU or CUDA execution provider) and the
   apps [`sipose_cli`](../cpp/apps/sipose_cli.cpp), [`sipose_eval`](../cpp/apps/sipose_eval.cpp) and
   [`sipose_bench`](../cpp/apps/sipose_bench.cpp); [`scripts/eval_cpp.py`](../scripts/eval_cpp.py),
   [`scripts/cpp_parity.py`](../scripts/cpp_parity.py) and [`scripts/run_latency.sh`](../scripts/run_latency.sh)
   drive them. [`scripts/make_report.py`](../scripts/make_report.py) builds `results/summary.md` and the plots.

## Key equations

**Heatmap target** ([`sipose/targets.py`](../sipose/targets.py), `gaussian_heatmaps`). For keypoint $j$ at
heatmap-cell coordinates $(x_j, y_j)$ and cell $(u, v)$, with $\sigma = 2$ cells (config `sigma`):

$$H_j(u, v) = \exp\!\left(-\frac{(u - x_j)^2 + (v - y_j)^2}{2\sigma^2}\right)$$

Missing keypoints get an all-zero map. Input pixel $p$ maps to cell coordinate $(p + 0.5)/s - 0.5$ with stride
$s = 4$ (`input_to_heatmap`), and back with $(c + 0.5)\,s - 0.5$ (`heatmap_to_input` in
[`sipose/decode.py`](../sipose/decode.py)).

**Limb-orientation target** ([`sipose/targets.py`](../sipose/targets.py), `limb_fields`). For a limb from point
$a$ to point $b$ with unit vector $\hat{u} = (b - a)/\lVert b - a \rVert$ and a cell offset $r = (u, v) - a$:

$$L(u, v) = \begin{cases} \hat{u} & \text{if } -w \le r \cdot \hat{u} \le \lVert b - a \rVert + w \ \text{and}\ |r \times \hat{u}| \le w \\ 0 & \text{otherwise} \end{cases}$$

with half-width $w = 1.5$ cells.

**Training loss** ([`scripts/train.py`](../scripts/train.py), `losses`). With $\lambda_s = 1000$ (`hm_scale`
default), limb weight $\lambda_L$ (`limb_weight`, 1.0 in the limb configs) and mask $m$ that is 1 for limbs whose
two endpoints are annotated:

$$\mathcal{L} = \lambda_s \cdot \mathrm{MSE}(\hat{H}, H) + 0.2\,\lambda_s \lambda_L \frac{\sum m\,(\hat{L} - L)^2}{\sum m}$$

The regression baseline instead uses an L1 loss on coordinates normalised by the input size, averaged over
annotated keypoints.

**Sub-pixel decoding** ([`sipose/decode.py`](../sipose/decode.py), `subpixel_offset`; mirrored in
[`cpp/src/core.cpp`](../cpp/src/core.cpp)). Around the integer argmax, with $\ell_{-1}, \ell_0, \ell_{+1}$ the
logs of the heatmap at the left, centre and right cells:

$$\delta_x = \operatorname{clip}\!\left(\frac{1}{2}\,\frac{\ell_{-1} - \ell_{+1}}{\ell_{-1} - 2\ell_0 + \ell_{+1}},\ -\tfrac{1}{2},\ \tfrac{1}{2}\right)$$

and the same along $y$. The log of a Gaussian is a parabola, so for a Gaussian peak this vertex is the exact
centre. Border peaks and non-concave neighbourhoods get zero offset.

**Input normalisation** ([`sipose/preprocess.py`](../sipose/preprocess.py)). After the bilinear resize and
rounding to uint8 value $v$, per channel $c$:

$$x_c = \frac{v/255 - \mu_c}{\sigma_c}, \quad \mu = (0.485, 0.456, 0.406), \ \sigma = (0.229, 0.224, 0.225)$$

**Error and PCK** ([`sipose/metrics.py`](../sipose/metrics.py), `keypoint_errors`, `pck`). In original frame
pixels, over annotated keypoints only:

$$e_k = \lVert \hat{p}_k - p_k \rVert_2, \qquad \mathrm{PCK}@\tau = \frac{1}{N}\sum_{k=1}^{N} [e_k \le \tau]$$

## Design choices

- **Heatmaps over direct regression.** The regression baseline (B0) has 26.06 px mean error against 16.03 px for
  the deconv heatmap model with sub-pixel decoding; spatial outputs keep the location information that global
  pooling discards.
- **FPN-style multi-scale neck over the deconvolution neck.** Jaw tips are only a few pixels wide at 448x320; the
  lateral connections bring the stride-4 C2 features into the head instead of rebuilding them from stride 32
  (`PoseNet._features`).
- **Limb-orientation head only at training time.** It adds a shape prior for thin rigid parts, and
  `export_mode` drops it, so the exported model and the C++ path pay nothing for it. The gain is small and about
  the size of the seed spread, which the README states.
- **Log-parabola sub-pixel refinement over argmax or soft-argmax.** It is closed-form, exact for a Gaussian peak,
  uses three samples per axis, and is easy to reproduce bit-for-bit in C++.
- **Preprocessing defined in the repo rather than a library call.** A fixed resize convention (half-pixel
  centres, round-half-up) lets the C++ preprocessing be tested as bit-identical to the reference, so training and
  inference see the same tensor.
- **No horizontal flip augmentation.** Flipping would swap arm identity (PSM1 vs PSM3) and jaw chirality.
- **Split by sequence, with both stereo views kept together.** It prevents near-duplicate frames from leaking
  between train and test.
- **ONNX Runtime in C++ over a Python service.** It gives one inference path for CPU and CUDA execution
  providers and FP32/FP16/INT8 models, measurable per stage (preprocess, inference, decode).

## Limits and assumptions

- One public benchtop dataset (dVRK, ex-vivo tissue, one camera rig), 12 training sequences, two instruments per
  frame. 9 of the 34 sequences could not be downloaded (HTTP 403) and are recorded as missing.
- Labels come from UV-paint markers propagated with SAM 2, so errors of a few pixels are near the label noise
  floor.
- Each model was trained once with seed 0 (the FPN pair also with seed 1); differences of about 0.5 px are within
  seed noise.
- Single-frame model: no temporal model or tracking; arm identity is learned from appearance and position.
- Fixed pixel thresholds do not adapt to instrument scale or depth.
- Static INT8 occasionally moves a peak to a different structure (maximum shift 1341 px); a score threshold or a
  temporal check would be needed if it were used.
- Latency is from one shared laptop under WSL2; absolute values, and especially p99, are indicative only.
- Research code: not validated for use on patients.

## Where the numbers come from

| Result | Producing script | Output file |
|---|---|---|
| Test mean error 13.79 px, median 7.90 px, PCK@5/10/20/40 30.3/59.8/81.6/92.9 % (ours, sub-pixel) | [`scripts/evaluate.py`](../scripts/evaluate.py) | [`results/fpn_limbs/metrics_test.json`](../results/fpn_limbs/metrics_test.json), [`results/summary.md`](../results/summary.md) |
| Baselines and ablation (B0 26.06 px, B1 16.03 px, B1 + limbs 15.35 px, FPN 14.21 px) | [`scripts/evaluate.py`](../scripts/evaluate.py) | `results/{regress,deconv,deconv_limbs,fpn}/metrics_test.json`, [`results/summary.md`](../results/summary.md) |
| Seed check (14.63 / 14.33 px for seed 1) | [`scripts/train.py`](../scripts/train.py) + [`scripts/evaluate.py`](../scripts/evaluate.py) | [`results/fpn_seed1/metrics_test.json`](../results/fpn_seed1/metrics_test.json), [`results/fpn_limbs_seed1/metrics_test.json`](../results/fpn_limbs_seed1/metrics_test.json) |
| Per-keypoint errors (PSM3 shaft 28.23 px) and tip-swap-invariant 13.78 px | [`scripts/evaluate.py`](../scripts/evaluate.py), [`scripts/make_report.py`](../scripts/make_report.py) | [`results/fpn_limbs/metrics_test.json`](../results/fpn_limbs/metrics_test.json), [`results/summary.md`](../results/summary.md) |
| Training curves | [`scripts/train.py`](../scripts/train.py) | `results/*/train_log.jsonl`, [`results/plots/val_curves.png`](../results/plots/val_curves.png) |
| PyTorch vs ONNX Runtime CPU: heatmap max abs diff 1.8e-6 on 64 frames | [`scripts/export_onnx.py`](../scripts/export_onnx.py) | [`results/onnx_parity.json`](../results/onnx_parity.json) |
| PyTorch vs `sipose_cli` end to end: mean shift 0.0004 px on 9 frames | [`scripts/cpp_parity.py`](../scripts/cpp_parity.py) | [`results/cpp_parity.json`](../results/cpp_parity.json) |
| C++ path accuracy: FP32 13.794 px, INT8 13.873 px, INT8 max shift 1341 px | [`scripts/eval_cpp.py`](../scripts/eval_cpp.py) | [`results/cpp_eval_cpu.json`](../results/cpp_eval_cpu.json), [`results/cpp_eval_cuda.json`](../results/cpp_eval_cuda.json) |
| Latency p50: FP16 CUDA 5.25 ms, INT8 CPU 22.7 ms (batch 1) | [`scripts/run_latency.sh`](../scripts/run_latency.sh) (`sipose_bench`) | [`results/latency/`](../results/latency/), [`results/logs/latency.log`](../results/logs/latency.log), [`results/summary.md`](../results/summary.md) |
| Plots (PCK curves, per keypoint, qualitative) | [`scripts/make_report.py`](../scripts/make_report.py), [`scripts/visualize.py`](../scripts/visualize.py) | [`results/plots/`](../results/plots/) |
