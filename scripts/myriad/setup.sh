#!/usr/bin/env bash
# One-shot setup for the stick on a fresh checkout: a Python 3.10 venv with the
# stick's pins, then the OpenVINO 2022.3 build with its MYRIAD plugin.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e ".[myriad,dev]"
PYTHON="$ROOT/.venv/bin/python" scripts/myriad/build_openvino.sh
