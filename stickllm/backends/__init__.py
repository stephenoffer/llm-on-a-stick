"""Backends: the hardware a model runs on.

Everything that doesn't depend on the hardware stays on the host: reading
checkpoints (weights.py), the float32 reference (reference.py), quantization
(quant.py), FP16 range calibration (calibrate.py), chat templates and sampling
(chat.py), speculative decoding (speculate.py), the terminal chat and the demo.
A backend turns a checkpoint into an Engine that runs decode steps on its
hardware, and the rest of stickllm drives every backend the same way.

To add hardware, subclass Backend and Engine (cpu.py is the smallest example,
openvino/ the Neural Compute Stick 2), then either add the class to BUILTIN or
publish it from your own package under the "stickllm.backends" entry point
group. docs/adding-hardware.md walks through it, and `stickllm --check --device
NAME` (check.py) checks any backend against the reference.
"""

import hashlib
import os
from functools import lru_cache
from importlib import import_module
from importlib.metadata import entry_points
from pathlib import Path

# Where backends keep what they compile or quantize. Name entries by a hash of
# the code that made them (see cache_key) so that a code change never reads a stale one.
CACHE_DIR = Path(os.environ.get("STICKLLM_CACHE")
                 or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "stickllm")

# How an engine holds the model: "resident" on the device, "streamed" (quantized
# weights sent a layer at a time, every pass; takes `weights` and `block`), or
# "host" (runs on this computer's CPU).
MODES = ("resident", "streamed", "host")


class Engine:
    """A model loaded on a backend, ready to run decode steps.

    The engine owns the KV cache. Slot p holds the token last run at position p,
    so running a position again overwrites it: that is how chat.Conversation
    reuses a cached prefix and drops rejected guesses.

    Subclasses set `config` (a weights.ModelConfig) and `max_len` (the number of
    cache slots), and implement step(). An engine that runs several tokens in one
    pass sets `block` above 1 and implements run(); prompts then go in blocks,
    and speculative decoding checks guesses in the spare slots.

    An engine that changes the weights (quantizes them, say) also implements
    effective_linears(): the float32 matrices it really multiplies by, named as
    weights.linear_weights names them, with lm_head. check.py then checks its
    arithmetic against the reference running those same weights, apart from
    what the change itself costs.
    """

    block = 1
    # Set by callers; an engine that runs layer by layer calls it as each finishes.
    on_layer = None  # on_layer(index, seconds)
    # Replaced (never mutated) after each pass. Optional keys: seconds, tokens,
    # link_bytes (sent over Backend.link), device_seconds (time the device was
    # busy, None if not measured), stages ({Backend.stage_labels key: seconds},
    # adding up to device_seconds) and layer_seconds (per layer).
    last_pass = {}

    def step(self, token, position):
        """Run one token at `position`; return float32 logits [vocab]."""
        raise NotImplementedError

    def run(self, tokens, start, all_logits=False):
        """Run up to `block` tokens at positions start, start+1, ...; return the
        float32 logits after the last one, or with `all_logits` after each [n, vocab]."""
        if len(tokens) != 1 or all_logits:
            raise NotImplementedError(f"{type(self).__name__} runs one token per pass")
        return self.step(tokens[0], start)

    def describe(self):
        """What the terminal chat and the demo show about the loaded model:
        mode (one of MODES), weights (e.g. "int4"), device_name, load_seconds,
        link_bytes and weight_bytes per pass, notes (lines of detail), and
        optionally layer_map: {"columns": [...], "rows": [[stage, ...] per
        layer], "legend": {stage: label}}, which unit runs each matmul, with
        stages named as in Backend.stage_labels."""
        return {}

    def temperature(self):
        """The device's temperature in degrees Celsius, if it has a sensor (Backend.sensor)."""
        return None


class Backend:
    """One kind of hardware. Subclasses set the attributes below and implement
    unavailable(), mode() and load()."""

    name = ""  # what --device takes, e.g. "myriad"
    label = ""  # e.g. "Intel Neural Compute Stick 2"
    short = ""  # a button's worth, e.g. "Stick"
    accelerator = True  # False if it runs on the host CPU; --device auto picks an accelerator first
    link = None  # the bus a pass's data crosses, e.g. "USB"; None if there is none
    sensor = None  # what Engine.temperature() reads, e.g. "Myriad X die"
    # The stages an engine reports device time in (Engine.last_pass["stages"]), in
    # the order the demo colors them, at most five, each with what it is on this
    # hardware; plus "host", what the rest of a pass is. The names are the backend's own.
    stage_labels = {"host": "host"}

    def unavailable(self):
        """None if this backend can run here; otherwise why not, in a short
        sentence (a runtime that isn't installed, a device that isn't plugged in)."""
        return None

    def mode(self, params):
        """How load() will hold a model of `params` billion parameters: one of MODES."""
        raise NotImplementedError

    def load(self, model_dir, context=256, weights="int4", block=8, profile=False, log=print, qat=False):
        """An Engine for the checkpoint in `model_dir` with `context` cache slots.

        `weights` (a quant.parse_format name) and `block` (tokens per pass) apply
        to streamed engines. With `profile`, engines report per-stage device time
        in last_pass. `log(text)` reports progress. `qat` marks a checkpoint
        trained for 4-bit weights on llama.cpp's Q4_0 grid."""
        raise NotImplementedError


BUILTIN = {  # name: "module:class", in the order pickers list them
    "myriad": "stickllm.backends.openvino:Myriad",
    "openvino-cpu": "stickllm.backends.openvino:OpenVinoCpu",
    "cpu": "stickllm.backends.cpu:Cpu",
}
ENTRY_POINTS = "stickllm.backends"


class _Broken(Backend):
    """Stands in for a plugin that fails to import, so the others still work."""

    def __init__(self, name, error):
        self.name = self.label = self.short = name
        self.error = f"failed to load: {type(error).__name__}: {error}"

    def unavailable(self):
        return self.error

    def mode(self, params):
        return None  # never loaded: it is unavailable


@lru_cache(maxsize=None)
def backends():
    """{name: Backend} for every backend: BUILTIN, then installed plugins."""
    specs = dict(BUILTIN)
    for point in entry_points(group=ENTRY_POINTS):
        specs.setdefault(point.name, point.value)
    found = {}
    for name, spec in specs.items():
        module, _, cls = spec.partition(":")
        try:
            found[name] = getattr(import_module(module), cls)()
        except Exception as error:  # a broken plugin shows up as unavailable instead of stopping stickllm
            found[name] = _Broken(name, error)
    return found


def get(name):
    """The backend called `name`, or "auto": the first available accelerator,
    else the host CPU. Raises ValueError if it is unknown or can't run here."""
    found = backends()
    if name == "auto":
        return next((b for b in found.values() if b.accelerator and not b.unavailable()), found["cpu"])
    if name not in found:
        raise ValueError(f"unknown device {name!r}; choose from auto, {', '.join(found)}")
    reason = found[name].unavailable()
    if reason:
        raise ValueError(f"{found[name].label}: {reason}")
    return found[name]


def cache_key(*parts, modules=(), model_dir=None):
    """A short hash of `parts`, the source of `modules` and the names and sizes of
    the checkpoint files in `model_dir`, for naming CACHE_DIR entries."""
    key = hashlib.sha256()
    for module in modules:
        key.update(Path(module.__file__).read_bytes())
    key.update(repr(parts).encode())
    if model_dir is not None:
        for shard in sorted(Path(model_dir).glob("*.safetensors")):
            key.update(f"{shard.name}:{shard.stat().st_size}".encode())
    return key.hexdigest()[:12]
