"""Every backend that can run here passes check.check_backend: it computes what
the float32 reference computes and keeps the contract, on a tiny checkpoint of
every supported family. `stickllm --check --device NAME` runs the same check, so
a backend in another package passes exactly this. For one backend only:

    pytest tests/test_backends.py -k mychip
"""

import importlib.metadata

import numpy as np
import pytest

from stickllm import backends, check
from stickllm.__main__ import main
from stickllm.backends.cpu import Cpu
from stickllm.reference import ReferenceEngine
from stickllm.weights import load_model

READY = [name for name, backend in backends.backends().items() if not backend.unavailable()]


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(backends, "CACHE_DIR", tmp_path)


@pytest.mark.parametrize("name", READY)
@pytest.mark.parametrize("family", check.FAMILIES)
def test_backend_computes_what_the_reference_does(checkpoints, family, name):
    worst, problems = check.check_backend(backends.backends()[name], checkpoints[family])
    assert not problems, f"{family} on {name}: {problems}"
    assert worst > check.COSINE_FLOOR


class Faulty(ReferenceEngine):
    """The reference with one fault, to show that check_backend catches it."""

    def __init__(self, fault, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fault, self.ran = fault, {}

    def step(self, token, position):
        if self.fault == "stale cache" and position in self.ran:  # ignores the new token at a position it has run
            token = self.ran[position]
        self.ran[position] = token
        logits = super().step(token, position)
        if self.fault == "float64":
            return logits.astype(np.float64)
        if self.fault == "unnamed stage":
            self.last_pass = {"seconds": 0.002, "device_seconds": 0.001, "stages": {"dma": 0.001}}
        return logits

    def temperature(self):
        return 41.0 if self.fault == "temperature without a sensor" else None


@pytest.mark.parametrize("fault, complaint", [
    ("stale cache", "drift from the reference"),
    ("float64", "logits are float64"),
    ("unnamed stage", "'dma'"),
    ("temperature without a sensor", "set sensor"),
])
def test_check_catches_a_faulty_engine(checkpoints, fault, complaint):
    class FaultyCpu(Cpu):
        def load(self, model_dir, context=256, **options):
            return Faulty(fault, *load_model(model_dir), max_len=context)

    worst, problems = check.check_backend(FaultyCpu(), checkpoints["llama"])
    assert len(problems) == 1 and complaint in problems[0], problems


def test_check_command(capsys):
    with pytest.raises(SystemExit) as exit_code:
        main_with("--check", "--device", "cpu", "--family", "llama", "--family", "gemma3")
    assert exit_code.value.code == 0
    out = capsys.readouterr().out
    assert "2 of 2 architectures pass" in out and "llama" in out and "gemma3" in out


def main_with(*argv):
    import sys

    saved, sys.argv = sys.argv, ["stickllm", *argv]
    try:
        main()
    finally:
        sys.argv = saved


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


@pytest.fixture
def plugins(monkeypatch):
    """A working plugin ("toy", the cpu backend again) and one that fails to import."""
    points = [importlib.metadata.EntryPoint("toy", "stickllm.backends.cpu:Cpu", backends.ENTRY_POINTS),
              importlib.metadata.EntryPoint("broken", "no_such_package.backend:Chip", backends.ENTRY_POINTS)]
    monkeypatch.setattr(backends, "entry_points", lambda group: [p for p in points if p.group == group])
    backends.backends.cache_clear()
    yield backends.backends()
    backends.backends.cache_clear()


def test_plugins_load_from_entry_points(plugins):
    assert list(plugins)[:len(backends.BUILTIN)] == list(backends.BUILTIN)
    assert plugins["toy"].unavailable() is None
    assert "ModuleNotFoundError" in plugins["broken"].unavailable()  # listed, not fatal


def test_a_broken_plugin_leaves_the_apps_working(plugins, capsys):
    from types import SimpleNamespace

    from stickllm import demo

    worker = demo.Worker(SimpleNamespace(publish=lambda *_, **__: None))
    worker.rescan()  # what the demo does when it starts
    broken = next(d for d in worker.devices if d["id"] == "broken")
    assert "ModuleNotFoundError" in broken["reason"]
    main_with("--list")
    main_with("--devices")
    assert "ModuleNotFoundError" in capsys.readouterr().out
