#!/usr/bin/env bash
# Build OpenVINO 2022.3.2 -- the last release with the MYRIAD (Neural Compute
# Stick 2) plugin -- from source, patch it, and register its Python bindings in
# the project venv. Intel never shipped MYRIAD for Apple Silicon; this builds it.
#
#   PYTHON=.venv/bin/python scripts/myriad/build_openvino.sh
#
# Needs: cmake, ninja, pkg-config, libusb  (brew install cmake ninja pkg-config libusb)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/third_party/openvino"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
PY_VER="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"

if [ ! -d "$SRC/.git" ]; then
  git clone --depth 1 --branch 2022.3.2 https://github.com/openvinotoolkit/openvino.git "$SRC"
  git -C "$SRC" submodule update --init --depth 1 --recursive
fi

for patch in "$ROOT"/patches/*.patch; do
  if git -C "$SRC" apply --reverse --check "$patch" 2>/dev/null; then
    echo "already applied: $(basename "$patch")"
  else
    git -C "$SRC" apply "$patch"
    echo "applied: $(basename "$patch")"
  fi
done

platform_flags=()
if [ "$(uname)" = "Darwin" ]; then
  platform_flags+=(-DCMAKE_OSX_ARCHITECTURES="$(uname -m)" -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0)
fi

# CMAKE_POLICY_VERSION_MINIMUM: 2022-era submodules declare cmake_minimum_required
# below 3.5, which CMake 4 refuses. THREADING=SEQ: no TBB needed; the host side
# only compiles the graph and shuttles tensors.
cmake -S "$SRC" -B "$SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 "${platform_flags[@]}" \
  -DTHREADING=SEQ \
  -DENABLE_INTEL_MYRIAD=ON -DENABLE_INTEL_MYRIAD_COMMON=ON \
  -DENABLE_INTEL_CPU=OFF -DENABLE_INTEL_GPU=OFF -DENABLE_INTEL_GNA=OFF \
  -DENABLE_AUTO=OFF -DENABLE_AUTO_BATCH=OFF -DENABLE_HETERO=OFF -DENABLE_TEMPLATE=OFF \
  -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_TF_FRONTEND=OFF \
  -DENABLE_GAPI_PREPROCESSING=OFF -DENABLE_SAMPLES=OFF -DENABLE_TESTS=OFF \
  -DENABLE_PYTHON=ON -DPYTHON_EXECUTABLE="$PYTHON" -DENABLE_WHEEL=OFF \
  -DENABLE_CPPLINT=OFF -DENABLE_CLANG_FORMAT=OFF -DENABLE_NCC_STYLE=OFF \
  -DCMAKE_COMPILE_WARNING_AS_ERROR=OFF
cmake --build "$SRC/build"

BIN="$SRC/bin/$(uname -m | sed 's/x86_64/intel64/')/Release"
SITE="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "$BIN/python_api/python$PY_VER" > "$SITE/openvino-myriad.pth"
"$PYTHON" -c 'import openvino.runtime as ov; print("OpenVINO", ov.get_version(), "devices:", ov.Core().available_devices)'
