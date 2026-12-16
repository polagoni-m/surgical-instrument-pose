## Test split (held-out sequences)

| Model | decode | mean err (px) | median (px) | PCK@5px | PCK@10px | PCK@20px | PCK@40px |
|---|---|---|---|---|---|---|---|
| B0 direct regression (ResNet-18 + FC) | regression | 26.06 | 21.17 | 7.4 | 21.7 | 47.4 | 80.8 |
| B1 heatmap, deconv head (SimpleBaseline-style) | argmax | 16.92 | 11.97 | 13.9 | 40.8 | 73.0 | 92.2 |
| B1 heatmap, deconv head (SimpleBaseline-style) | sub-pixel | 16.03 | 10.80 | 18.7 | 46.7 | 74.4 | 92.4 |
| B1 + limb orientation field | argmax | 16.32 | 11.59 | 14.5 | 42.4 | 74.6 | 92.7 |
| B1 + limb orientation field | sub-pixel | 15.35 | 10.31 | 20.7 | 48.7 | 76.4 | 93.0 |
| Ours w/o limb field (FPN fusion) | argmax | 15.33 | 9.90 | 18.6 | 50.5 | 79.0 | 92.3 |
| Ours w/o limb field (FPN fusion) | sub-pixel | 14.21 | 8.37 | 28.7 | 57.1 | 80.2 | 92.6 |
| Ours (FPN fusion + limb field) | argmax | 14.98 | 9.49 | 19.7 | 52.7 | 80.2 | 92.6 |
| Ours (FPN fusion + limb field) | sub-pixel | 13.79 | 7.90 | 30.3 | 59.8 | 81.6 | 92.9 |

PCK values are percentages of annotated keypoints within the threshold (1400x986 frame pixels).

## Per-keypoint (ours, test split)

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

Tip-swap-invariant mean error (tips allowed to swap labels): 13.78 px vs 13.79 px strict.

## Seed check (test split, sub-pixel decoding)

| model | seed 0 mean (px) | seed 1 mean (px) | seed 0 PCK@10 | seed 1 PCK@10 |
|---|---|---|---|---|
| FPN, no limb field | 14.21 | 14.63 | 57.1 | 55.7 |
| FPN + limb field (ours) | 13.79 | 14.33 | 59.8 | 58.6 |

## Latency (C++ ONNX Runtime, end-to-end: preprocess + inference + decode)

| model | EP | threads | batch | p50 (ms) | p95 (ms) | p99 (ms) | mean (ms) | frames/s | infer p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| fp16 | CUDA | default | 1 | 5.25 | 7.62 | 11.18 | 5.60 | 178.5 | 2.99 |
| fp16 | CUDA | default | 4 | 17.60 | 22.25 | 31.52 | 18.28 | 218.8 | 7.44 |
| fp16 | CUDA | default | 8 | 40.78 | 45.78 | 49.94 | 40.21 | 199.0 | 17.27 |
| fp32 | CPU | default | 1 | 48.83 | 78.18 | 105.26 | 52.57 | 19.0 | 45.65 |
| fp32 | CPU | default | 4 | 227.30 | 356.19 | 419.31 | 238.95 | 16.7 | 212.75 |
| fp32 | CPU | default | 8 | 407.35 | 605.72 | 658.35 | 432.89 | 18.5 | 381.14 |
| fp32 | CPU | 1 | 1 | 127.59 | 160.36 | 299.86 | 139.99 | 7.1 | 125.53 |
| fp32 | CPU | 1 | 4 | 548.14 | 657.97 | 743.60 | 558.74 | 7.2 | 539.18 |
| fp32 | CUDA | default | 1 | 6.55 | 11.47 | 14.76 | 7.16 | 139.7 | 3.71 |
| fp32 | CUDA | default | 4 | 23.04 | 26.88 | 30.55 | 23.35 | 171.3 | 11.81 |
| fp32 | CUDA | default | 8 | 43.62 | 50.17 | 52.28 | 43.99 | 181.9 | 23.49 |
| fp32_refpre | CUDA | default | 1 | 6.33 | 7.64 | 8.73 | 6.57 | 152.1 | 3.37 |
| int8 | CPU | default | 1 | 22.72 | 37.95 | 58.21 | 23.54 | 42.5 | 19.02 |
| int8 | CPU | default | 4 | 81.54 | 124.55 | 136.51 | 85.11 | 47.0 | 68.64 |
| int8 | CPU | default | 8 | 151.93 | 270.02 | 336.13 | 162.17 | 49.3 | 113.60 |

