"""Both device engines compute what the float32 reference computes, for every
family, on whatever OpenVINO device this machine has: the stick (MYRIAD) or
the CPU plugin of a recent OpenVINO. The models are tests/families.py's tiny ones."""

import numpy as np
import pytest

from stickllm import stick, stream
from stickllm.cpu import CpuLlama
from stickllm.graph import ov
from stickllm.weights import load_model

from families import FAMILIES, build
from test_stream import dequantized

DEVICES = [d for d in ("MYRIAD", "CPU") if d in ov.Core().available_devices]
TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71]
CONTEXT, BLOCK = 64, 4
needs_device = pytest.mark.parametrize(
    "device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory, model_dir):
    root = tmp_path_factory.mktemp("families")
    return {family: build(family, root / family, model_dir) and root / family for family in FAMILIES}


@pytest.fixture(autouse=True)
def private_blobs(tmp_path, monkeypatch):
    monkeypatch.setattr(stick, "BLOB_DIR", tmp_path)
    monkeypatch.setattr(stream, "BLOB_DIR", tmp_path)


def cosines(got, want):
    return [float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, want)]


@needs_device
@pytest.mark.parametrize("family", FAMILIES)
def test_streamed_engine(checkpoints, family, device):
    engine = stream.StreamedLlama(checkpoints[family], max_len=CONTEXT, weight_format="int8", block=BLOCK,
                                  device=device, log=lambda _: None)
    _, weights = load_model(checkpoints[family])
    reference = CpuLlama(engine.config, weights, CONTEXT, dequantized(engine))  # with its residual scale
    want = [reference.step(t, p) for p, t in enumerate(TOKENS)]
    got = []
    for start in range(0, len(TOKENS), BLOCK):
        got.extend(engine.run(TOKENS[start:start + BLOCK], start, all_logits=True))
    worst = min(cosines(got, want))
    assert worst > 0.999, f"{family} on {device}: worst cosine {worst:.5f}"


@needs_device
@pytest.mark.parametrize("family", FAMILIES)
def test_resident_engine(checkpoints, family, device):
    engine = stick.StickLlama(checkpoints[family], max_len=CONTEXT, device=device, log=lambda _: None)
    reference = CpuLlama(*load_model(checkpoints[family]), max_len=CONTEXT)
    got, want = zip(*[(engine.step(t, p), reference.step(t, p)) for p, t in enumerate(TOKENS)])
    worst = min(cosines(got, want))
    assert worst > 0.999, f"{family} on {device}: worst cosine {worst:.5f}"
