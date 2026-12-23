"""A complete stickllm backend in its own package, to copy for your hardware.

It stands in for an FP16 accelerator: the engine keeps FP16 copies of the
weights, the way you would upload them to a device, and runs the float32
reference with them on the host CPU, slower than the `cpu` backend since numpy
converts each matrix back to float32 for every product. For real hardware, replace Fp16Engine's
__init__ and step() with calls into your device's runtime, and unavailable()
with a check that the device is there. pyproject.toml registers the backend,
so once this package is installed `stickllm --device numpy-fp16` runs it.
"""

import time

import numpy as np

from stickllm.backends import Backend
from stickllm.reference import ReferenceEngine
from stickllm.weights import linear_weights, load_model


class Fp16Engine(ReferenceEngine):
    def __init__(self, model_dir, max_len):
        config, weights = load_model(model_dir)
        # Every matmul's weight [out, in], named l0_qkv, l0_o, l0_gate_up, l0_down, ..., lm_head,
        # with the norm gains folded in: what a device would hold.
        self.fp16 = linear_weights(config, weights, np.float16)
        super().__init__(config, weights, max_len, linears=self.fp16)

    def step(self, token, position):
        start = time.perf_counter()
        logits = super().step(token, position)
        seconds = time.perf_counter() - start
        # What the demo charts: time per pass, split into the stages Fp16.stage_labels names.
        self.last_pass = {"seconds": seconds, "tokens": 1, "device_seconds": seconds, "stages": {"compute": seconds}}
        return logits

    def effective_linears(self):
        """The weights this engine really multiplies by, so `stickllm --check` holds its
        arithmetic to the reference with these same weights, apart from what FP16 costs."""
        return {name: matrix.astype(np.float32) for name, matrix in self.fp16.items()}

    def describe(self):
        return {"mode": "host", "weights": "FP16", "weight_bytes": sum(m.nbytes for m in self.fp16.values())}


class Fp16(Backend):
    name = "numpy-fp16"  # what --device takes
    label = "Host CPU with FP16 weights (example plugin)"
    short = "FP16 example"
    accelerator = False  # True for a device: --device auto then picks it over the host CPU
    stage_labels = {"compute": "the decode step", "host": "the rest of the pass"}

    def unavailable(self):
        return None  # for a device: None when its runtime imports and finds it, else a short reason

    def mode(self, params):
        return "host"  # for a device: "resident" if the model fits in its memory

    def load(self, model_dir, context=256, weights="int4", block=8, profile=False, log=print, qat=False):
        log("keeping FP16 copies of the weights")
        return Fp16Engine(model_dir, context)
