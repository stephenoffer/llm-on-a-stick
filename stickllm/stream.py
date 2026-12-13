"""Llama models too big for the stick: quantized weights, streamed a layer at a time.

The Myriad X has 512 MB of DRAM; Llama 3.2 1B's transformer alone is 2 GB in
FP16. Every layer has the same shapes, so one compiled layer graph serves all of
them: each call uploads that layer's packed weights and its slice of the KV
cache, and the SHAVE cores unpack the weights and multiply. The embedding lookup
and the final vocab projection run on the host, whose RAM holds them anyway.

A call carries a block of up to `block` tokens. The upload costs the same for
one token as for a block, so prompts run a block of tokens per upload.

Formats (see quant.py for how codes are chosen):
  int8   per output channel. The device rebuilds W = (codes - 128) * scale in
         FP16 and multiplies. Scaling after the matmul instead would save a pass
         but overflows: the unscaled row sums reach 128 * sum|x|.
  int4   per group of input channels, two codes per byte, unpacked exactly in
         FP16. Each group's partial product x/8 @ q (bounded by sum|x| over the
         group, since |q| <= 8) is multiplied by its scale (stored times 8),
         and the groups are summed; W itself is never materialized.

The Myriad flushes FP16 subnormals (below 2**-14) to zero, inputs and products
alike. Left alone that zeroes whole rows: the query rows carry the 1/sqrt(d)
attention scale, so their int8 scales go down to 3e-5. Each matmul's scales are
therefore stored times 2**k and its output multiplied by 2**-k (exact), with k
the largest that keeps the matmul's output range, measured on the CPU reference
with 4x headroom, inside FP16. Larger values also keep the products clear of
the flush.
"""

import hashlib
import time
from pathlib import Path

import numpy as np

from tokenizers import Tokenizer

from . import calibrate, cpu, graph, quant, weights as weights_module
from .graph import (BLOB_DIR, F16, MASK_VALUE, _i64, _rms_norm, _rotate_half_matrix, device_options, export_blob,
                    op, ov, stage_seconds)
from .quant import dequantize, pack_int4, parse_format, quantize, unpack_int4
from .weights import linear_weights, load_model, rope_cos_sin, rope_inv_freq

MATMULS = ("qkv", "o", "gate_up", "down")


def matmul_shapes(config):
    """[out, in] of each matmul in a layer."""
    c = config
    rows = c.heads + 2 * c.kv_heads
    return {"qkv": (rows * c.head_dim, c.hidden), "o": (c.hidden, c.heads * c.head_dim),
            "gate_up": (2 * c.ffn, c.hidden), "down": (c.hidden, c.ffn)}


def pack_matmul(weight, bits, group, shift=0):
    """The device inputs for weight [out, in]: (codes uint8, scales FP16, unscale FP16 [1]).

    int8: codes [out, in] biased by 128, scales [out, 1].
    int4: codes [in / 2, out] as quant.pack_int4, scales [in / group, out] times 8.
    Scales are stored times 2**shift; the device multiplies the output by unscale = 2**-shift.
    """
    q, scale = quantize(weight, bits, group)
    scale = scale * 2.0 ** shift
    unscale = np.array([2.0 ** -shift], F16)
    if bits == 8:
        return (q.astype(np.int16) + 128).astype(np.uint8), scale.astype(F16), unscale
    return pack_int4(q), np.ascontiguousarray(scale.T * 8, dtype=F16), unscale


def unpack_matmul(codes, scales, unscale, bits):
    """float32 [out, in]: the weight pack_matmul's output stands for."""
    if bits == 8:
        weight = dequantize(codes.astype(np.int16) - 128, scales.astype(np.float32))
    else:
        weight = dequantize(unpack_int4(codes), scales.T.astype(np.float32) / 8)
    return weight * np.float32(unscale[0])


def _scalar(value):
    return op.constant(np.array([value], F16))


def _axis(n):
    return op.constant(np.int64(n))


def _qlinear(x, tokens, shape, bits, group, name, params):
    """x [tokens, in] @ W^T, with W arriving quantized as inputs {name}_codes,
    {name}_scales and {name}_unscale (see pack_matmul)."""
    out, inp = shape
    unscale = op.parameter([1], F16, name=f"{name}_unscale")
    if bits == 8:
        codes = op.parameter([out, inp], np.uint8, name=f"{name}_codes")
        scales = op.parameter([out, 1], F16, name=f"{name}_scales")
        params += [codes, scales, unscale]
        w = op.multiply(op.add(op.convert(codes, "f16"), _scalar(-128.0)), scales)
        return op.multiply(op.matmul(x, w, False, True), unscale)

    groups = inp // group // 2  # per half
    codes = op.parameter([inp // 2, out], np.uint8, name=f"{name}_codes")
    scales = op.parameter([2 * groups, out], F16, name=f"{name}_scales")
    params += [codes, scales, unscale]
    v = op.convert(codes, "f16")
    high = op.floor(op.add(op.multiply(v, _scalar(1 / 16)), _scalar(-8.0)))
    low = op.add(v, op.add(op.multiply(high, _scalar(-16.0)), _scalar(-136.0)))
    x = op.multiply(x, _scalar(1 / 8))  # keeps every partial sum below sum|x|; the scales carry the 8
    xg = op.transpose(op.reshape(x, _i64(tokens, 2 * groups, group), False), _i64(1, 0, 2))
    x_low, x_high = op.split(xg, _axis(0), 2).outputs()  # [groups, tokens, group] each
    s_low, s_high = op.split(op.reshape(scales, _i64(2 * groups, 1, out), False), _axis(0), 2).outputs()
    part_low = op.matmul(x_low, op.reshape(low, _i64(groups, group, out), False), False, False)
    part_high = op.matmul(x_high, op.reshape(high, _i64(groups, group, out), False), False, False)
    total = op.add(op.multiply(part_low, s_low), op.multiply(part_high, s_high))  # [groups, tokens, out]
    return op.multiply(op.reduce_sum(total, _i64(0), False), unscale)


def build_layer_graph(config, bits, group, block, max_len):
    """One transformer layer over a block of `block` tokens, weights as inputs.

    Inputs:  h [block, hidden]; cos, sin [block, heads + 2*kv_heads, head_dim];
             mask [1, block * heads/kv_heads, max_len + block], rows ordered
             (token, head within its KV group); past_k, past_v [kv_heads, max_len,
             head_dim]; {matmul}_codes, _scales and _unscale for qkv, o, gate_up, down.
    Outputs: h_out [block, hidden]; kv [2, kv_heads, block, head_dim].
    """
    c, S, T = config, block, max_len
    hidden, d, kvh, heads = c.hidden, c.head_dim, c.kv_heads, c.heads
    rep, rows = heads // kvh, heads + 2 * kvh
    shapes = matmul_shapes(c)

    h = op.parameter([S, hidden], F16, name="h")
    cos = op.parameter([S, rows, d], F16, name="cos")
    sin = op.parameter([S, rows, d], F16, name="sin")
    mask = op.parameter([1, S * rep, T + S], F16, name="mask")
    past_k = op.parameter([kvh, T, d], F16, name="past_k")
    past_v = op.parameter([kvh, T, d], F16, name="past_v")
    params = [h, cos, sin, mask, past_k, past_v]

    def linear(x, name):
        return _qlinear(x, S, shapes[name], bits, group, name, params)

    qkv = op.reshape(linear(_rms_norm(h, hidden, c.eps, rows=S), "qkv"), _i64(S, rows, d), False)
    qkv = op.add(op.multiply(qkv, cos), op.multiply(op.matmul(qkv, graph._const(_rotate_half_matrix(d)), False, False), sin))
    q, k, v = op.variadic_split(qkv, _i64(1), _i64(heads, kvh, kvh)).outputs()
    q = op.reshape(op.transpose(op.reshape(q, _i64(S, kvh, rep, d), False), _i64(1, 0, 2, 3)), _i64(kvh, S * rep, d), False)
    k = op.transpose(k, _i64(1, 0, 2))  # [kvh, S, d]
    v = op.transpose(v, _i64(1, 0, 2))
    scores = op.add(op.matmul(q, op.concat([past_k, k], 1), False, True), mask)
    attn = op.matmul(op.softmax(scores, 2), op.concat([past_v, v], 1), False, False)  # [kvh, S*rep, d]
    attn = op.reshape(op.transpose(op.reshape(attn, _i64(kvh, S, rep, d), False), _i64(1, 0, 2, 3)), _i64(S, heads * d), False)
    h1 = op.add(h, linear(attn, "o"))

    gate, up = op.split(linear(_rms_norm(h1, hidden, c.eps, rows=S), "gate_up"), _axis(1), 2).outputs()
    h2 = op.add(h1, linear(op.multiply(op.multiply(gate, op.sigmoid(gate)), up), "down"))

    kv = op.concat([op.reshape(k, _i64(1, kvh, S, d), False), op.reshape(v, _i64(1, kvh, S, d), False)], 0)
    h2.output(0).get_tensor().set_names({"h_out"})
    kv.output(0).get_tensor().set_names({"kv"})
    return ov.Model([h2, kv], params, "llama_layer_block")


def block_inputs(config, inv_freq, start, block, max_len):
    """cos, sin and mask for a block whose first token sits at `start`."""
    c = config
    rep, rows, rotated = c.heads // c.kv_heads, c.heads + 2 * c.kv_heads, c.heads + c.kv_heads
    cos = np.ones((block, rows, c.head_dim), F16)  # V rows stay cos=1, sin=0
    sin = np.zeros((block, rows, c.head_dim), F16)
    for s in range(block):
        cos[s, :rotated], sin[s, :rotated] = rope_cos_sin(start + s, inv_freq)
    mask = np.full((block, max_len + block), MASK_VALUE, F16)
    mask[:, :start] = 0  # every token sees the cached past
    mask[:, max_len:] = np.where(np.tril(np.ones((block, block), bool)), 0, MASK_VALUE)  # and the block causally
    return cos, sin, np.repeat(mask, rep, axis=0)[None]


def _cache_key(model_dir, config, *extra):
    key = hashlib.sha256()
    for module in (calibrate, cpu, graph, quant, weights_module):
        key.update(Path(module.__file__).read_bytes())
    key.update(Path(__file__).read_bytes())
    key.update(repr((config,) + extra).encode())
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        key.update(f"{shard.name}:{shard.stat().st_size}".encode())
    return key.hexdigest()[:12]


class StreamedLlama:
    """A Llama whose layers run one after another on the stick, weights streamed.

    `step(token, position)` and `run(tokens, start)` match the other engines;
    `run` takes up to `block` tokens per upload of the weights. After each pass,
    last_pass holds its timings: per layer, and with `profile` per device stage.
    `on_layer(index, seconds)`, if set, is called as each layer finishes.
    """

    def __init__(self, model_dir, max_len=256, weight_format="int4", block=8, device="MYRIAD", log=print,
                 profile=False):
        self.config, weights = load_model(model_dir)
        c = self.config
        self.max_len, self.block, self.device, self.weight_format = max_len, block, device, weight_format
        self.profile, self.on_layer, self.last_pass = profile, None, {}
        bits, group = parse_format(weight_format)
        if bits == 8 and group:
            raise ValueError("streamed int8 is per output channel: use 'int8'")
        self.core = ov.Core()
        start = time.perf_counter()

        linears = linear_weights(c, weights, np.float32)
        self.embed = weights["model.embed_tokens.weight"]
        self.lm_head = linears.pop("lm_head")  # float32 on the host

        packed_path = BLOB_DIR / f"weights-{weight_format}-{_cache_key(model_dir, c, bits, group)}.npz"
        if packed_path.exists():
            log(f"loading packed weights {packed_path.name}")
            stored = np.load(packed_path)
            self.layers = [{k: stored[f"{i}.{k}"] for k in self._input_names()} for i in range(c.layers)]
        else:
            log("measuring each matmul's output range on the CPU reference (first run only)")
            tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
            ranges = calibrate.output_ranges(c, weights, tokenizer, max_len, dict(linears, lm_head=self.lm_head))
            log(f"quantizing {c.layers} layers to {weight_format} (first run only)")
            self.layers = []
            for i in range(c.layers):
                layer = {}
                for name in MATMULS:
                    weight = linears.pop(f"l{i}_{name}")
                    shift = calibrate.output_shift(ranges[f"l{i}_{name}"])
                    layer[f"{name}_codes"], layer[f"{name}_scales"], layer[f"{name}_unscale"] = pack_matmul(
                        weight, bits, group or weight.shape[1], shift)
                self.layers.append(layer)
            BLOB_DIR.mkdir(exist_ok=True)
            np.savez(packed_path, **{f"{i}.{k}": a for i, layer in enumerate(self.layers) for k, a in layer.items()})
        del linears, weights

        options = device_options(device, profile)
        blob = BLOB_DIR / f"layer-{device.lower()}-{weight_format}-b{block}-ctx{max_len}-{_cache_key(model_dir, c, bits, group, block, max_len)}.blob"
        if blob.exists():
            log(f"loading compiled layer graph {blob.name}")
            compiled = self.core.import_model(blob.read_bytes(), device, options)
        else:
            log(f"compiling the layer graph for {device} (first run only)")
            compiled = self.core.compile_model(build_layer_graph(c, bits, group, block, max_len), device, options)
            blob.write_bytes(export_blob(compiled))
        self.load_seconds = time.perf_counter() - start
        self.request = compiled.create_infer_request()

        self.inv_freq = rope_inv_freq(c)
        cache_shape = (c.layers, c.kv_heads, max_len, c.head_dim)
        self.k_cache = np.zeros(cache_shape, F16)
        self.v_cache = np.zeros(cache_shape, F16)
        self.h = np.zeros((block, c.hidden), F16)
        rows = c.heads + 2 * c.kv_heads
        self.cos = np.ones((block, rows, c.head_dim), F16)
        self.sin = np.zeros((block, rows, c.head_dim), F16)
        self.mask = np.zeros((1, block * c.heads // c.kv_heads, max_len + block), F16)
        for name in ("h", "cos", "sin", "mask"):
            self.request.set_tensor(name, ov.Tensor(getattr(self, name), shared_memory=True))
        self._tensors = [  # bound per layer without copying
            {k: ov.Tensor(a, shared_memory=True) for k, a in dict(layer, past_k=self.k_cache[i], past_v=self.v_cache[i]).items()}
            for i, layer in enumerate(self.layers)
        ]
        self.weight_bytes_per_pass = sum(a.nbytes for layer in self.layers for a in layer.values())
        per_layer = sum(t.data.nbytes for t in (self.request.get_tensor(n) for n in ("h", "cos", "sin", "mask")))
        per_layer += 2 * self.k_cache[0].nbytes + self.h.nbytes + 2 * c.kv_heads * block * c.head_dim * 2  # + outputs
        self.usb_bytes_per_step = self.weight_bytes_per_pass + c.layers * per_layer

    @staticmethod
    def _input_names():
        return [f"{name}_{part}" for name in MATMULS for part in ("codes", "scales", "unscale")]

    def run(self, tokens, start):
        """Run up to `block` tokens at positions start, start+1, ...; return the
        float32 logits after the last one."""
        c, n = self.config, len(tokens)
        if not 0 < n <= self.block:
            raise ValueError(f"run takes 1 to {self.block} tokens, got {n}")
        if start + n > self.max_len:
            raise ValueError(f"positions up to {start + n - 1} are past max_len {self.max_len}")
        self.cos[:], self.sin[:], self.mask[:] = block_inputs(c, self.inv_freq, start, self.block, self.max_len)
        self.h[:] = 0
        self.h[:n] = self.embed[tokens]
        pass_start, layer_seconds, stages, device_seconds = time.perf_counter(), [], {}, 0.0
        for i, tensors in enumerate(self._tensors):
            layer_start = time.perf_counter()
            for name, tensor in tensors.items():
                self.request.set_tensor(name, tensor)
            self.request.infer()
            if self.profile:
                device_seconds += stage_seconds(self.request, stages)
            layer_seconds.append(time.perf_counter() - layer_start)
            if self.on_layer:
                self.on_layer(i, layer_seconds[-1])
            kv = self.request.get_tensor("kv").data
            self.k_cache[i, :, start:start + n] = kv[0, :, :n]
            self.v_cache[i, :, start:start + n] = kv[1, :, :n]
            self.h[:] = self.request.get_tensor("h_out").data
        last = self.h[n - 1].astype(np.float32)
        logits = self.lm_head @ (last / np.sqrt(np.mean(last * last) + c.eps))
        self.last_pass = {
            "seconds": time.perf_counter() - pass_start, "tokens": n, "usb_bytes": self.usb_bytes_per_step,
            "layer_seconds": layer_seconds, "device_seconds": device_seconds if self.profile else None,
            "stages": stages,
        }
        return logits

    def step(self, token, position):
        return self.run([token], position)

    def temperature(self):
        """Die temperature of the Myriad X in degrees Celsius (None off the stick)."""
        return float(self.core.get_property(self.device, "DEVICE_THERMAL")) if self.device == "MYRIAD" else None
