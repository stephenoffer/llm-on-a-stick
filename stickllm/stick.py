"""Run the decode-step graph on an Intel Neural Compute Stick 2."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from . import calibrate, cpu, graph, weights as weights_module
from .graph import BLOB_DIR, F16, MASK_VALUE, build_decode_graph, device_options, export_blob, ov, stage_seconds
from .weights import linear_weights, load_model, rope_cos_sin, rope_inv_freq


def _blob_path(model_dir, config, max_len, device):
    """Compiled blobs are keyed on the code that shapes them, the model and the cache size."""
    key = hashlib.sha256()
    for module in (graph, calibrate, cpu, weights_module):
        key.update(Path(module.__file__).read_bytes())
    key.update(repr((config, max_len)).encode())
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        key.update(f"{shard.name}:{shard.stat().st_size}".encode())
    return BLOB_DIR / f"decode-{device.lower()}-ctx{max_len}-{key.hexdigest()[:12]}.blob"


class StickLlama:
    """One decode step at a time on the Myriad X; the KV cache lives on the host.

    The cache, embedding and RoPE rows are bound to the infer request as shared
    memory once, so a step writes a few rows in place and calls infer().
    """

    def __init__(self, model_dir, max_len=256, device="MYRIAD", log=print, profile=False):
        """`device` is "MYRIAD" (the stick) or another OpenVINO device used to check
        the graph. With `profile`, last_pass also holds the device's time per stage."""
        self.config, weights = load_model(model_dir)
        c = self.config
        self.max_len = max_len
        self.device = device
        self.profile = profile
        self.core = ov.Core()
        self.last_pass = {}

        blob = _blob_path(model_dir, c, max_len, device)
        notes = blob.with_suffix(".json")  # what calibration decided, for display
        start = time.perf_counter()
        if blob.exists() and notes.exists():
            log(f"loading compiled blob {blob.name}")
            compiled = self.core.import_model(blob.read_bytes(), device, device_options(device, profile))
            decided = json.loads(notes.read_text())
        else:
            linears = linear_weights(c, weights)
            log("calibrating FP16 ranges on the CPU reference")
            tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
            ranges = calibrate.output_ranges(c, weights, tokenizer, max_len)
            off_hw = calibrate.hw_blacklist(linears, ranges)
            log(f"running {len(off_hw)} of {len(linears)} matmuls on SHAVE cores: {', '.join(off_hw) or 'none'}")
            log(f"compiling for {device} (first run only, cached to {blob.name})")
            extra = {"MYRIAD_HW_BLACK_LIST": ",".join(off_hw)} if off_hw else {}
            options = device_options(device, profile, **extra)
            compiled = self.core.compile_model(build_decode_graph(c, linears, max_len), device, options)
            blob.parent.mkdir(exist_ok=True)
            blob.write_bytes(export_blob(compiled))
            decided = {"shave_matmuls": off_hw, "matmuls": len(linears)}
            notes.write_text(json.dumps(decided))
        self.shave_matmuls, self.total_matmuls = decided["shave_matmuls"], decided["matmuls"]
        self.load_seconds = time.perf_counter() - start
        self.request = compiled.create_infer_request()

        self.embed = weights["model.embed_tokens.weight"].astype(F16)
        rows = c.heads + 2 * c.kv_heads
        self.cos = np.ones((rows, c.head_dim), F16)  # V rows stay cos=1, sin=0
        self.sin = np.zeros((rows, c.head_dim), F16)
        self.x = np.zeros((1, c.hidden), F16)
        self.mask = np.zeros((1, 1, max_len + 1), F16)
        cache_shape = (c.layers, c.kv_heads, max_len, c.head_dim)
        self.k_cache = np.zeros(cache_shape, F16)
        self.v_cache = np.zeros(cache_shape, F16)

        bind = {"x": self.x, "cos": self.cos, "sin": self.sin, "mask": self.mask}
        for i in range(c.layers):
            bind[f"past_k_{i}"] = self.k_cache[i]
            bind[f"past_v_{i}"] = self.v_cache[i]
        for name, array in bind.items():
            self.request.set_tensor(name, ov.Tensor(array, shared_memory=True))
        output_bytes = (c.vocab + 2 * c.layers * c.kv_heads * c.head_dim) * np.dtype(F16).itemsize
        self.usb_bytes_per_step = sum(a.nbytes for a in bind.values()) + output_bytes
        inv_freq = rope_inv_freq(c)
        self._rope = [rope_cos_sin(p, inv_freq) for p in range(max_len)]

    def step(self, token, position):
        """Run one token at `position` and return float32 logits over the vocab."""
        c = self.config
        if position >= self.max_len:
            raise ValueError(f"position {position} is past max_len {self.max_len}")
        rotated = c.heads + c.kv_heads
        cos, sin = self._rope[position]
        self.cos[:rotated] = cos
        self.sin[:rotated] = sin
        self.x[0] = self.embed[token]
        self.mask[0, 0, :position] = 0
        self.mask[0, 0, position : self.max_len] = MASK_VALUE

        start = time.perf_counter()
        self.request.infer()
        stages = {}
        self.last_pass = {
            "seconds": time.perf_counter() - start, "tokens": 1, "usb_bytes": self.usb_bytes_per_step,
            "device_seconds": stage_seconds(self.request, stages) if self.profile else None, "stages": stages,
        }

        kv = self.request.get_tensor("kv").data.reshape(c.layers, 2, c.kv_heads, c.head_dim)
        self.k_cache[:, :, position] = kv[:, 0]
        self.v_cache[:, :, position] = kv[:, 1]
        return self.request.get_tensor("logits").data[0].astype(np.float32)

    def temperature(self):
        """Die temperature of the Myriad X in degrees Celsius (None off the stick)."""
        return float(self.core.get_property(self.device, "DEVICE_THERMAL")) if self.device == "MYRIAD" else None
