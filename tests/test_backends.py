"""Every backend that can run here computes what the float32 reference computes.

This is the test a new backend has to pass, with no changes to it: the backend
is loaded through Backend.load, as the terminal chat and the demo load it, on
tests/families.py's tiny checkpoint of every supported family. To run it for
one backend only:

    pytest tests/test_backends.py -k mychip
"""

import importlib.metadata

import numpy as np
import pytest

from stickllm import backends
from stickllm.reference import ReferenceEngine
from stickllm.weights import load_model

from families import FAMILIES

READY = [name for name, backend in backends.backends().items() if not backend.unavailable()]
TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71]
REWIND, OTHER = 6, [77, 1203, 9, 4410]  # run positions 6-9 again with other tokens, as a rejected guess does
CONTEXT, BLOCK = 64, 4
# FP16 arithmetic costs about 1e-3 relative error per op, which leaves the logits'
# direction intact; a real mistake (a wrong mask, rotation or cache slot) costs far more.
COSINE_FLOOR = 0.999


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "CACHE_DIR", tmp_path)


def feed(engine, tokens, start):
    """Logits after each of `tokens`, run in the largest blocks the engine takes."""
    out = []
    for i in range(0, len(tokens), engine.block):
        chunk = tokens[i:i + engine.block]
        if engine.block > 1:
            out.extend(engine.run(chunk, start + i, all_logits=True))
        else:
            out.append(engine.step(chunk[0], start + i))
    return out


def reference_for(engine, model_dir):
    """The float32 reference, multiplying by the weights the engine really uses."""
    if hasattr(engine, "effective_linears"):
        _, weights = load_model(model_dir)
        return ReferenceEngine(engine.config, weights, CONTEXT, engine.effective_linears())  # its residual scale too
    return ReferenceEngine(*load_model(model_dir), max_len=CONTEXT)


@pytest.mark.parametrize("name", READY)
@pytest.mark.parametrize("family", FAMILIES)
def test_logits_track_the_reference(checkpoints, family, name):
    backend = backends.backends()[name]
    engine = backend.load(checkpoints[family], context=CONTEXT, weights="int8", block=BLOCK, profile=True,
                          log=lambda _: None)
    assert engine.max_len == CONTEXT and engine.block >= 1
    reference = reference_for(engine, checkpoints[family])

    got = feed(engine, TOKENS, 0)
    want = [reference.step(token, position) for position, token in enumerate(TOKENS)]
    # Overwriting cache slots: chat.Conversation does it to reuse a prefix and to drop rejected guesses.
    got += feed(engine, OTHER, REWIND)
    want += [reference.step(token, REWIND + i) for i, token in enumerate(OTHER)]

    for logits in got:
        assert logits.dtype == np.float32 and logits.shape == (engine.config.vocab,)
    cosines = [float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, want)]
    assert min(cosines) > COSINE_FLOOR, f"{family} on {name}: worst cosine {min(cosines):.5f} at {np.argmin(cosines)}"

    info = engine.describe()
    assert info["mode"] in backends.MODES and info["mode"] == backend.mode(0.001)  # tiny: what the picker promises
    assert isinstance(info["weights"], str)
    assert set(engine.last_pass.get("stages", {})) <= set(backends.STAGES)
    assert set(backend.stage_labels) <= set(backends.STAGES) | {"host"}
    if backend.sensor:
        assert isinstance(engine.temperature(), float)
    else:
        assert engine.temperature() is None


def test_auto_prefers_an_accelerator():
    ready = [b for b in backends.backends().values() if not b.unavailable()]
    want = next((b for b in ready if b.accelerator), backends.backends()["cpu"])
    assert backends.get("auto") is want
    assert backends.get("cpu").name == "cpu"


def test_unknown_or_unavailable_devices_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="unknown device"):
        backends.get("abacus")
    monkeypatch.setattr(backends.backends()["cpu"], "unavailable", lambda: "unplugged")
    with pytest.raises(ValueError, match="unplugged"):
        backends.get("cpu")


def test_plugins_load_from_entry_points(monkeypatch):
    points = [importlib.metadata.EntryPoint("toy", "stickllm.backends.cpu:Cpu", backends.ENTRY_POINTS),
              importlib.metadata.EntryPoint("broken", "no_such_package.backend:Chip", backends.ENTRY_POINTS)]
    monkeypatch.setattr(backends, "entry_points", lambda group: [p for p in points if p.group == group])
    backends.backends.cache_clear()
    try:
        found = backends.backends()
        assert list(found)[:len(backends.BUILTIN)] == list(backends.BUILTIN)
        assert found["toy"].unavailable() is None
        assert "ModuleNotFoundError" in found["broken"].unavailable()  # listed, not fatal
    finally:
        backends.backends.cache_clear()
