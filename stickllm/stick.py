"""Run a whole model's decode step on an Intel Neural Compute Stick 2, weights resident."""

import hashlib
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import calibrate, chat, cpu, graph, weights as weights_module
from .graph import BLOB_DIR, F16, MASK_VALUE, build_decode_graph, device_options, export_blob, ov, stage_seconds
from .weights import layer_vectors, linear_weights, load_model, rope_cos_sin, rope_tables


def _blob_path(model_dir, config, max_len, device):
    """Compiled blobs are keyed on the code that shapes them, the model and the cache size."""
    key = hashlib.sha256()
    for module in (graph, calibrate, chat, cpu, weights_module):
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
        c.check_context(max_len)
        self.max_len = max_len
        self.device = device
        self.profile = profile
        self.core = ov.Core()
        self.last_pass = {}

        blob = _blob_path(model_dir, c, max_len, device)
        notes = blob.with_suffix(".json")  # what calibration decided, for display
        start = time.perf_counter()
        if notes.exists():  # calibrated before
            decided = json.loads(notes.read_text())
            c = self.config = replace(c, residual_scale=decided["residual_scale"])
        if notes.exists() and blob.exists() and not profile:  # an imported blob reports no per-stage times
            log("loading the compiled model from the cache")
            compiled = self.core.import_model(blob.read_bytes(), device, device_options(device, profile))
        else:
            linears = linear_weights(c, weights)  # folds in a stored residual scale
            if not notes.exists():
                log("calibrating FP16 ranges on the CPU reference")
                tokenizer, template = chat.load_chat(model_dir)
                ranges = calibrate.output_ranges(c, weights, tokenizer, template, max_len)
                c = self.config = calibrate.apply_residual_scale(c, ranges, linears)
                if c.residual_scale != 1:
                    log(f"carrying the residual stream divided by {c.residual_scale:g} to keep it inside FP16")
                off_hw = calibrate.hw_blacklist(linears, ranges)
                log(f"running {len(off_hw)} of {len(linears)} matmuls on SHAVE cores: {', '.join(off_hw) or 'none'}")
                decided = {"shave_matmuls": off_hw, "matmuls": len(linears), "residual_scale": c.residual_scale}
            log(f"compiling the model for {device}")
            off_hw = decided["shave_matmuls"]
            extra = {"MYRIAD_HW_BLACK_LIST": ",".join(off_hw)} if off_hw else {}
            model = build_decode_graph(c, linears, layer_vectors(c, weights), max_len)
            compiled = self.core.compile_model(model, device, device_options(device, profile, **extra))
            blob.parent.mkdir(exist_ok=True)
            if not blob.exists():
                blob.write_bytes(export_blob(compiled))
            if not notes.exists():
                notes.write_text(json.dumps(decided))
        self.shave_matmuls, self.total_matmuls = decided["shave_matmuls"], decided["matmuls"]
        self.load_seconds = time.perf_counter() - start
        self.request = compiled.create_infer_request()

        self.embed = (weights["embed_tokens.weight"] / np.float32(c.residual_scale)).astype(F16)
        self.tables = rope_tables(c)
        self.rope = np.zeros((len(self.tables), 2, 1, c.heads + c.kv_heads, c.head_dim), F16)  # cos, sin per table
        self.x = np.zeros((1, c.hidden), F16)
        self.mask = np.zeros((1, 1, max_len + 1), F16)
        cache_shape = (c.layers, c.kv_heads, max_len, c.head_dim)
        self.k_cache = np.zeros(cache_shape, F16)
        self.v_cache = np.zeros(cache_shape, F16)

        bind = {"x": self.x, "mask": self.mask}
        for t, suffix in enumerate(("", "_local")[: len(self.tables)]):
            bind["cos" + suffix], bind["sin" + suffix] = self.rope[t, 0], self.rope[t, 1]
        for i in range(c.layers):
            bind[f"past_k_{i}"] = self.k_cache[i]
            bind[f"past_v_{i}"] = self.v_cache[i]
        for name, array in bind.items():
            self.request.set_tensor(name, ov.Tensor(array, shared_memory=True))
        output_bytes = (c.vocab + 2 * c.layers * c.kv_heads * c.head_dim) * np.dtype(F16).itemsize
        self.usb_bytes_per_step = sum(a.nbytes for a in bind.values()) + output_bytes
        self._rope = [[rope_cos_sin(p, table, c.head_dim) for table in self.tables] for p in range(max_len)]

    def step(self, token, position):
        """Run one token at `position` and return float32 logits over the vocab."""
        c = self.config
        if position >= self.max_len:
            raise ValueError(f"position {position} is past max_len {self.max_len}")
        for t, (cos, sin) in enumerate(self._rope[position]):
            self.rope[t, 0], self.rope[t, 1] = cos, sin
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
