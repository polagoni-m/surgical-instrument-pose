#!/usr/bin/env bash
# Latency benchmark of the C++ pipeline. Writes results/latency/*.json and a raw log.
#   scripts/run_latency.sh <build_dir> <model_fp32.onnx> <model_fp16.onnx|-> <frame.png>
# CUDA runs need the CUDA 12 / cuDNN 9 shared libraries on LD_LIBRARY_PATH.
set -uo pipefail
bin="$1/sipose_bench"; m32="$2"; m16="$3"; frame="$4"
out=results/latency; mkdir -p "$out"
W=30; N=300
run() { # label model device threads batches
  echo "== $1 $3 threads=$4 batches=$5"
  "$bin" --model "$2" --image "$frame" --device "$3" --threads "$4" --batches "$5" \
    --warmup $W --iters $N --label "$1" --json "$out/$1_$3_t$4.json" || echo "FAILED: $1 $3"
}
nproc_all=$(nproc)
echo "host: $(nproc) logical CPUs, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
run fp32 "$m32" cpu 1 1,4
run fp32 "$m32" cpu 4 1,4,8
run fp32 "$m32" cpu "$nproc_all" 1,4,8
run fp32 "$m32" cuda 0 1,4,8
if [ "$m16" != "-" ]; then run fp16 "$m16" cuda 0 1,4,8; fi
if [ -n "${M_INT8:-}" ]; then run int8 "$M_INT8" cpu 4 1,4,8; fi
