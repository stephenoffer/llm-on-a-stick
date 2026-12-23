"""Both device engines compute what the float32 reference computes, for every
family, on whatever OpenVINO device this machine has: the stick (MYRIAD) or
the CPU plugin of a recent OpenVINO. The models are check.py's tiny ones."""

import numpy as np
import pytest

pytest.importorskip("openvino")

from stickllm import backends  # noqa: E402
from stickllm.backends.openvino import resident, streamed  # noqa: E402
from stickllm.backends.openvino.graph import ov  # noqa: E402
from stickllm.check import FAMILIES  # noqa: E402
from stickllm.reference import ReferenceEngine  # noqa: E402
from stickllm.weights import load_model  # noqa: E402

from test_stream import dequantized  # noqa: E402

DEVICES = [d for d in ("MYRIAD", "CPU") if d in ov.Core().available_devices]
TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71]
CONTEXT, BLOCK = 64, 4
needs_device = pytest.mark.parametrize(
    "device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "CACHE_DIR", tmp_path)


def cosines(got, want):
    return [float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, want)]


@needs_device
@pytest.mark.parametrize("family", FAMILIES)
def test_streamed_engine(checkpoints, family, device):
    engine = streamed.StreamedEngine(checkpoints[family], max_len=CONTEXT, weight_format="int8", block=BLOCK,
                                  device=device, log=lambda _: None)
    _, weights = load_model(checkpoints[family])
    reference = ReferenceEngine(engine.config, weights, CONTEXT, dequantized(engine))  # with its residual scale
    want = [reference.step(t, p) for p, t in enumerate(TOKENS)]
    got = []
    for start in range(0, len(TOKENS), BLOCK):
        got.extend(engine.run(TOKENS[start:start + BLOCK], start, all_logits=True))
    worst = min(cosines(got, want))
    assert worst > 0.999, f"{family} on {device}: worst cosine {worst:.5f}"


@needs_device
@pytest.mark.parametrize("family", FAMILIES)
def test_resident_engine(checkpoints, family, device):
    engine = resident.ResidentEngine(checkpoints[family], max_len=CONTEXT, device=device, log=lambda _: None)
    reference = ReferenceEngine(*load_model(checkpoints[family]), max_len=CONTEXT)
    got, want = zip(*[(engine.step(t, p), reference.step(t, p)) for p, t in enumerate(TOKENS)])
    worst = min(cosines(got, want))
    assert worst > 0.999, f"{family} on {device}: worst cosine {worst:.5f}"
