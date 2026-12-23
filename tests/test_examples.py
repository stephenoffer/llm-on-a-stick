"""The examples run the way a reader runs them, and do what their docstrings say."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from stickllm import backends

EXAMPLES = Path(__file__).parent.parent / "examples"


def run(tmp_path, *argv, cwd=EXAMPLES):
    env = dict(os.environ, STICKLLM_CACHE=str(tmp_path))  # compile and quantize afresh, away from the user's cache
    result = subprocess.run([sys.executable, *argv], cwd=cwd, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def test_chat(tmp_path):
    out = run(tmp_path, "chat.py")
    assert out.count("\n> ") == 2
    assert len(out.split("> And what is a neural processing unit?")[1].strip()) > 20  # the second turn got a reply


def test_decode_loop(tmp_path):
    out = run(tmp_path, "decode_loop.py", "smollm2-135m", "cpu")
    assert re.search(r"\d+ prompt tokens and [1-9]\d* reply tokens on the Host CPU", out)


def test_compare_devices(tmp_path):
    out = run(tmp_path, "compare_devices.py")
    ready = [name for name, backend in backends.backends().items() if not backend.unavailable()]
    assert all(re.search(rf"^{re.escape(name)} +[\d.]+ tokens/s", out, re.M) for name in ready), out
    assert "the reference's reply: " in out


@pytest.mark.skipif(bool(backends.backends()["openvino-cpu"].unavailable()), reason="needs OpenVINO's CPU plugin")
def test_speculative_decoding(tmp_path):
    out = run(tmp_path, "speculative_decoding.py")
    passes = dict(re.findall(r"guesses (\w+) +(\d+) passes", out))
    assert set(passes) == {"off", "lookup", "model"}, out
    assert int(passes["model"]) < int(passes["off"])
    assert "all three replies are the same" in out


def test_backend_plugin(tmp_path):
    run(tmp_path, "-m", "pytest", "-q", "-p", "no:cacheprovider", cwd=EXAMPLES / "backend-plugin")
