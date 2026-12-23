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

qkv and gate_up read an RMSNorm's output, whose gain could be folded into their
weights. A spiky gain (Gemma's reach 50) then sets the quantization step for whole
groups, so quant.split_gain decides per matmul how much of the gain to fold; the
rest arrives as {matmul}_in, a per-channel scale on the input (which also carries
int4's 1/8). Quantization-aware trained checkpoints (qat) keep their raw weights
on the Q4_0 grid they were trained for.
"""

import time
from dataclasses import replace

import numpy as np

from ... import backends, calibrate, chat, quant, reference, weights as weights_module
from ...quant import dequantize, pack_int4, parse_format, quantize, split_gain, unpack_int4
from ...weights import (input_gains, layer_linears, layer_table, layer_vectors, linear_weights, load_model,
                        rope_cos_sin, rope_tables)
from .. import Engine, cache_key
from . import graph
from .graph import (F16, MASK_VALUE, MATMULS, _i64, device_options, export_blob, op, ov, stage_seconds,
                    tiled_vectors)

INPUT_SCALED = ("qkv", "gate_up")  # read a norm's output; take {name}_in


def matmul_shapes(config):
    """[out, in] of each matmul in a layer."""
    c = config
    rows = c.heads + 2 * c.kv_heads
    return {"qkv": (rows * c.head_dim, c.hidden), "o": (c.hidden, c.heads * c.head_dim),
            "gate_up": (2 * c.ffn, c.hidden), "down": (c.hidden, c.ffn)}


def pack_matmul(weight, bits, group, shift=0, grid="search"):
    """The device inputs for weight [out, in]: (codes uint8, scales FP16, unscale FP16 [1]).

    int8: codes [out, in] biased by 128, scales [out, 1].
    int4: codes [in / 2, out] as quant.pack_int4, scales [in / group, out] times 8.
    Scales are stored times 2**shift, less if they would overflow FP16; the device
    multiplies the output by unscale = 2**-shift.
    """
    q, scale = quantize(weight, bits, group, grid)
    peak = float(np.abs(scale).max()) * (8 if bits == 4 else 1)
    if peak > 0:
        shift = min(shift, int(np.floor(np.log2(calibrate.FP16_MAX / peak))))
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
    {name}_scales and {name}_unscale (see pack_matmul), and for INPUT_SCALED
    matmuls x first multiplied by the input {name}_in [tokens, in]."""
    out, inp = shape
    unscale = op.parameter([1], F16, name=f"{name}_unscale")
    if name in INPUT_SCALED:
        scale_in = op.parameter([tokens, inp], F16, name=f"{name}_in")
        params.append(scale_in)
        x = op.multiply(x, scale_in)  # carries int4's 1/8 too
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
    if name not in INPUT_SCALED:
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

    Inputs:  h [block, hidden]; cos, sin [block, heads + kv_heads, head_dim] (with
             the query/key gains folded in for models that normalize those heads);
             mask [1, block * heads/kv_heads, max_len + block], rows ordered
             (token, head within its KV group); past_k, past_v [kv_heads, max_len,
             head_dim]; {matmul}_codes, _scales and _unscale for qkv, o, gate_up, down,
             and qkv_in and gate_up_in [block, hidden]; and the layer's vectors, tiled to
             `block` rows: qkv_bias, post_attn, post_mlp.
    Outputs: h_out [block, hidden]; kv [2, kv_heads, block, head_dim].
    """
    c, S, T = config, block, max_len
    hidden, d, kvh = c.hidden, c.head_dim, c.kv_heads
    rep, qk_rows = c.heads // kvh, c.heads + kvh
    shapes = matmul_shapes(c)

    h = op.parameter([S, hidden], F16, name="h")
    cos = op.parameter([S, qk_rows, d], F16, name="cos")
    sin = op.parameter([S, qk_rows, d], F16, name="sin")
    mask = op.parameter([1, S * rep, T + S], F16, name="mask")
    past_k = op.parameter([kvh, T, d], F16, name="past_k")
    past_v = op.parameter([kvh, T, d], F16, name="past_v")
    params = [h, cos, sin, mask, past_k, past_v]

    def linear(x, name):
        return _qlinear(x, S, shapes[name], bits, group, name, params)

    def vector(name):
        if name == "qk_gain":
            return None  # folded into cos and sin
        width = shapes["qkv"][0] if name == "qkv_bias" else hidden
        node = op.parameter([S, width], F16, name=name)
        params.append(node)
        return node

    h_out, k, v = graph.transformer_layer(c, h, S, linear, vector, cos, sin, mask, past_k, past_v)
    kv = op.concat([op.reshape(k, _i64(1, kvh, S, d), False), op.reshape(v, _i64(1, kvh, S, d), False)], 0)
    h_out.output(0).get_tensor().set_names({"h_out"})
    kv.output(0).get_tensor().set_names({"kv"})
    return ov.Model([h_out, kv], params, "layer_block")


def block_rope(config, tables, vectors, start, block):
    """cos, sin [layers, block, heads + kv_heads, head_dim] for a block whose first
    token sits at `start`: each layer's RoPE table (cos 1, sin 0 where it has none),
    times the query/key gains of models that normalize those heads. A gain g
    folds in exactly: rope(g * x) = x * (g * cos) + rotate_half(x) * (g[swapped halves] * sin)."""
    c, d = config, config.head_dim
    qk_rows = c.heads + c.kv_heads
    per_table = {}
    cos = np.empty((c.layers, block, qk_rows, d), np.float32)
    sin = np.empty_like(cos)
    swap = np.arange(d)
    half = c.rope_dim // 2
    swap[:c.rope_dim] = np.concatenate([np.arange(half, c.rope_dim), np.arange(half)])
    for i in range(c.layers):
        table = layer_table(c, tables, i)
        key = id(table)
        if key not in per_table:
            rows = [rope_cos_sin(start + s, table, d) for s in range(block)]
            per_table[key] = (np.stack([r[0] for r in rows])[:, None], np.stack([r[1] for r in rows])[:, None])
        cos[i], sin[i] = per_table[key]
        if c.qk_norm:
            gain = np.concatenate([np.tile(vectors[f"l{i}_q_gain"], (c.heads, 1)),
                                   np.tile(vectors[f"l{i}_k_gain"], (c.kv_heads, 1))])
            cos[i] *= gain
            sin[i] *= gain[:, swap]
    return cos.astype(F16), sin.astype(F16)


def block_mask(config, start, block, max_len):
    """The additive mask for a block whose first token sits at `start`."""
    mask = np.full((block, max_len + block), MASK_VALUE, F16)
    mask[:, :start] = 0  # every token sees the cached past
    mask[:, max_len:] = np.where(np.tril(np.ones((block, block), bool)), 0, MASK_VALUE)  # and the block causally
    return np.repeat(mask, config.heads // config.kv_heads, axis=0)[None]


def _cache_key(model_dir, config, *extra):
    from . import streamed  # this module's code shapes the packed weights too

    modules = (calibrate, chat, reference, graph, quant, weights_module, streamed)
    return cache_key(config, *extra, model_dir=model_dir, modules=modules)


class StreamedEngine(Engine):
    """A model whose layers run one after another on the stick, weights streamed.

    `step(token, position)` and `run(tokens, start)` match the other engines;
    `run` takes up to `block` tokens per upload of the weights. After each pass,
    last_pass holds its timings: per layer, and with `profile` per device stage.
    `on_layer(index, seconds)`, if set, is called as each layer finishes.
    """

    def __init__(self, model_dir, max_len=256, weight_format="int4", block=8, device="MYRIAD", log=print,
                 profile=False, qat=False):
        self.config, weights = load_model(model_dir)
        c = self.config
        c.check_context(max_len)
        self.max_len, self.block, self.device, self.weight_format = max_len, block, device, weight_format
        self.profile, self.on_layer, self.last_pass = profile, None, {}
        bits, group = parse_format(weight_format)
        if bits == 8 and group:
            raise ValueError("streamed int8 is per output channel: use 'int8'")
        qat = qat and bits == 4  # trained for 4 bits; int8 is fine grained enough either way
        grid, splits = ("q4_0", (0.0,)) if qat else ("search", quant.GAIN_SPLITS)
        self.core = ov.Core()
        start = time.perf_counter()

        linears = linear_weights(c, weights, np.float32)
        self.embed = weights["embed_tokens.weight"]
        self.lm_head = linears.pop("lm_head")  # float32 on the host

        packed_path = backends.CACHE_DIR / f"weights-{weight_format}-{_cache_key(model_dir, c, bits, group, qat)}.npz"
        if packed_path.exists():
            log("loading the quantized weights from the cache")
            stored = np.load(packed_path)
            self.layers = [{k: stored[f"{i}.{k}"] for k in self._input_names()} for i in range(c.layers)]
            c = self.config = replace(c, residual_scale=float(stored["residual_scale"]))
        else:
            log("measuring each matmul's output range on the CPU reference (first run only)")
            tokenizer, template = chat.load_chat(model_dir)
            ranges = calibrate.output_ranges(c, weights, tokenizer, template, max_len,
                                             dict(linears, lm_head=self.lm_head))
            c = self.config = calibrate.apply_residual_scale(c, ranges, linears)
            if c.residual_scale != 1:
                log(f"carrying the residual stream divided by {c.residual_scale:g} to keep it inside FP16")
            log(f"quantizing {c.layers} layers to {weight_format}"
                + (" on the Q4_0 grid it was trained for" if qat else "") + " (first run only)")
            self.layers = []
            for i in range(c.layers):
                layer, raw, gains = {}, layer_linears(c, weights, i, fold_gains=False), input_gains(c, weights, i)
                for name in MATMULS:
                    weight = linears.pop(f"l{i}_{name}")
                    if name in INPUT_SCALED:
                        weight, scale_in = split_gain(raw[name], gains[name], ranges[f"l{i}_{name}_in"],
                                                      bits, group or weight.shape[1], grid, splits)
                        layer[f"{name}_in"] = (scale_in / (8 if bits == 4 else 1)).astype(F16)
                    shift = calibrate.output_shift(ranges[f"l{i}_{name}"])
                    layer[f"{name}_codes"], layer[f"{name}_scales"], layer[f"{name}_unscale"] = pack_matmul(
                        weight, bits, group or weight.shape[1], shift, grid)
                self.layers.append(layer)
            backends.CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(packed_path, residual_scale=np.float32(c.residual_scale),
                     **{f"{i}.{k}": a for i, layer in enumerate(self.layers) for k, a in layer.items()})
        self.vectors = layer_vectors(c, weights)  # with the residual scale
        del linears, weights

        options = device_options(device, profile)
        blob = backends.CACHE_DIR / f"layer-{device.lower()}-{weight_format}-b{block}-ctx{max_len}-{_cache_key(model_dir, c, bits, group, block, max_len)}.blob"
        if blob.exists() and not profile:  # an imported blob reports no per-stage times
            log("loading the compiled layer graph from the cache")
            compiled = self.core.import_model(blob.read_bytes(), device, options)
        else:
            log(f"compiling the layer graph for {device}")  # about 2 s
            compiled = self.core.compile_model(build_layer_graph(c, bits, group, block, max_len), device, options)
            if not blob.exists():
                blob.write_bytes(export_blob(compiled))
        self.load_seconds = time.perf_counter() - start
        self.request = compiled.create_infer_request()

        self.tables = rope_tables(c)
        cache_shape = (c.layers, c.kv_heads, max_len, c.head_dim)
        self.k_cache = np.zeros(cache_shape, F16)
        self.v_cache = np.zeros(cache_shape, F16)
        self.h = np.zeros((block, c.hidden), F16)
        self.cos = np.ones((c.layers, block, c.heads + c.kv_heads, c.head_dim), F16)
        self.sin = np.zeros_like(self.cos)
        self.mask = np.zeros((1, block * c.heads // c.kv_heads, max_len + block), F16)
        for name in ("h", "mask"):
            self.request.set_tensor(name, ov.Tensor(getattr(self, name), shared_memory=True))
        # Bound per layer without copying. OpenVINO 2022.3's Tensor keeps no reference to
        # the array it shares, so self._bound keeps every array alive as long as its tensor.
        self._bound, self._tensors = [], []
        for i, layer in enumerate(self.layers):
            bound = dict(layer, past_k=self.k_cache[i], past_v=self.v_cache[i], cos=self.cos[i], sin=self.sin[i])
            bound.update({f"{name}_in": np.tile(layer[f"{name}_in"], (block, 1)) for name in INPUT_SCALED})
            bound.update(tiled_vectors(c, self.vectors, i, block))
            bound.pop("qk_gain", None)  # folded into cos and sin
            self._bound.append(bound)
            self._tensors.append({k: ov.Tensor(a, shared_memory=True) for k, a in bound.items()})
        weight_names = [n for n in self._input_names() if not n.endswith("_in")]
        self.weight_bytes_per_pass = sum(layer[n].nbytes for layer in self.layers for n in weight_names)
        per_layer = sum(a.nbytes for name, a in self._bound[0].items() if name not in weight_names)
        per_layer += self.h.nbytes + self.mask.nbytes + self.h.nbytes + 2 * c.kv_heads * block * c.head_dim * 2  # + outputs
        self.link_bytes_per_pass = self.weight_bytes_per_pass + c.layers * per_layer

    def effective_linears(self):
        """The float32 weights the device multiplies by, with each {matmul}_in folded
        back in, plus lm_head: a ReferenceEngine(self.config, weights, ..., these) computes
        what the stick should, up to FP16 arithmetic."""
        bits, _ = parse_format(self.weight_format)
        linears = {"lm_head": self.lm_head}
        for i, layer in enumerate(self.layers):
            for name in MATMULS:
                weight = unpack_matmul(layer[f"{name}_codes"], layer[f"{name}_scales"], layer[f"{name}_unscale"], bits)
                if name in INPUT_SCALED:
                    weight = weight * (layer[f"{name}_in"].astype(np.float32) * (8 if bits == 4 else 1))
                linears[f"l{i}_{name}"] = weight
        return linears

    @staticmethod
    def _input_names():
        return [f"{name}_{part}" for name in MATMULS for part in ("codes", "scales", "unscale")] + [
            f"{name}_in" for name in INPUT_SCALED]

    def run(self, tokens, start, all_logits=False):
        """Run up to `block` tokens at positions start, start+1, ...; return the
        float32 logits after the last one, or with `all_logits` after each [n, vocab]."""
        c, n = self.config, len(tokens)
        if not 0 < n <= self.block:
            raise ValueError(f"run takes 1 to {self.block} tokens, got {n}")
        if start + n > self.max_len:
            raise ValueError(f"positions up to {start + n - 1} are past max_len {self.max_len}")
        self.cos[:], self.sin[:] = block_rope(c, self.tables, self.vectors, start, self.block)
        self.mask[:] = block_mask(c, start, self.block, self.max_len)
        self.h[:] = 0
        self.h[:n] = self.embed[tokens] / np.float32(c.residual_scale)
        pass_start, layer_seconds, stages, device_seconds = time.perf_counter(), [], {}, 0.0
        for i, tensors in enumerate(self._tensors):
            layer_start = time.perf_counter()
            for name, tensor in tensors.items():
                self.request.set_tensor(name, tensor)
            infer_start = time.perf_counter()
            self.request.infer()
            if self.profile:
                device_seconds += stage_seconds(self.request, stages, time.perf_counter() - infer_start)
            layer_seconds.append(time.perf_counter() - layer_start)
            if self.on_layer:
                self.on_layer(i, layer_seconds[-1])
            kv = self.request.get_tensor("kv").data
            self.k_cache[i, :, start:start + n] = kv[0, :, :n]
            self.v_cache[i, :, start:start + n] = kv[1, :, :n]
            self.h[:] = self.request.get_tensor("h_out").data
        rows = self.h[:n] if all_logits else self.h[n - 1:n]
        rows = rows.astype(np.float32)
        rows = rows / np.sqrt(np.mean(rows * rows, axis=1, keepdims=True) + c.residual_eps)
        logits = reference.softcap(rows @ self.lm_head.T, c.final_softcap)
        logits = logits if all_logits else logits[0]
        self.last_pass = {
            "seconds": time.perf_counter() - pass_start, "tokens": n, "link_bytes": self.link_bytes_per_pass,
            "layer_seconds": layer_seconds, "device_seconds": device_seconds if self.profile else None,
            "stages": stages,
        }
        return logits

    def step(self, token, position):
        return self.run([token], position)

    def temperature(self):
        """Die temperature of the Myriad X in degrees Celsius (None off the stick)."""
        return float(self.core.get_property(self.device, "DEVICE_THERMAL")) if self.device == "MYRIAD" else None

    def describe(self):
        c = self.config
        return {"mode": "streamed", "weights": self.weight_format, "block": self.block, "load_seconds": self.load_seconds,
                "device_name": self.core.get_property(self.device, "FULL_DEVICE_NAME"),
                "link_bytes": self.link_bytes_per_pass, "weight_bytes": self.weight_bytes_per_pass,
                "notes": [f"one layer graph, run {c.layers}x per pass, {self.block} tokens per pass; "
                          f"{self.weight_bytes_per_pass / 1e6:.0f} MB of weights sent per pass"]}
