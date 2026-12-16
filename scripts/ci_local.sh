#!/usr/bin/env bash
# Run the same steps as .github/workflows/ci.yml locally, in a clean CPU-only venv and a
# fresh build directory, with CUDA hidden. Usage: scripts/ci_local.sh [venv_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
venv="${1:-build/ci-venv}"
ORT_VERSION=1.32.0
ORT_SHA256=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
export CUDA_VISIBLE_DEVICES=""
step() { echo; echo "=== $* ($(date -u +%H:%M:%SZ))"; }
step "python deps"
[ -d "$venv" ] || python3 -m venv "$venv"
# shellcheck disable=SC1091
. "$venv/bin/activate"
pip install -q -r requirements-ci.txt
python -c "import torch, onnxruntime; print('torch', torch.__version__, 'onnxruntime', onnxruntime.__version__)"
step "lint"
ruff check .
ruff format --check .
step "pytest"
python -m pytest -q
step "fetch onnxruntime (CPU)"
tmp=build/ci; rm -rf "$tmp"; mkdir -p "$tmp/third_party"
curl -fsSL -o "$tmp/third_party/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
echo "${ORT_SHA256}  $tmp/third_party/ort.tgz" | sha256sum -c -
tar xzf "$tmp/third_party/ort.tgz" -C "$tmp/third_party"
step "parity fixture"
python scripts/make_cpp_fixture.py --out "$tmp/fixture"
step "C++ build"
cmake -S cpp -B "$tmp/cpp" -DONNXRUNTIME_ROOT="$PWD/$tmp/third_party/onnxruntime-linux-x64-${ORT_VERSION}" -DSIPOSE_FIXTURE_DIR="$PWD/$tmp/fixture" > "$tmp/cmake.log"
cmake --build "$tmp/cpp" -j2 2>&1 | grep -E "warning|error|Built target" || true
step "ctest"
ctest --test-dir "$tmp/cpp" --output-on-failure
step "CI OK"
