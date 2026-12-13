#!/usr/bin/env bash
# One-shot setup on a fresh checkout: venv, Python deps, then the OpenVINO build.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e ".[build,dev]"
PYTHON="$ROOT/.venv/bin/python" scripts/build_openvino.sh
