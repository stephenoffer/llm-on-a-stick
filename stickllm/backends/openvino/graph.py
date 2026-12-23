"""Build static-shape, FP16 OpenVINO graphs of a decoder layer and of a whole
decode step that the Myriad X can run.

The Myriad plugin has no dynamic shapes and no device-resident state, so the
graph takes one token's embedding plus the whole KV cache as inputs and returns
the logits plus that token's new K/V rows; the host owns the cache.

Two things the Myriad X needs that a straight port gets wrong:

* RMSNorm. SmolLM2's first token is an attention sink whose residual stream
  reaches ~26000, so sum(x^2) is ~7e8 and overflows FP16 (max 65504). Dividing
  by max|x| first does not help either: the plugin turns x / m into x * (1/m),
  and 1/26000 is an FP16 subnormal that the VPU flushes to zero. The Myriad's
  MVN kernel accumulates safely, and MVN of [x, -x] (mean exactly zero) is
  x / sqrt(mean(x^2) + eps), which is RMSNorm without the gain.
* The Myriad's hardware matmul engine accumulates in FP16 and the plugin scales
  each layer's weights up by 2**shift, chosen from the weights alone, to keep
  precision. On the attention-sink token a few down projections then overflow
  (25936 * 8 > 65504) and saturate. routing.py finds those layers and the
  engine runs them on the SHAVE vector cores instead (MYRIAD_HW_BLACK_LIST).

Every gain and scale that precedes a matmul is folded into its weights, so a
Llama layer runs MatMul, MVN, Softmax, Sigmoid and a few reshapes, nothing else.
The other families add an elementwise op or two each: biases, gains after
normalized query/key heads and after Gemma's output norms, GELU (written with a
sigmoid) and Gemma 2's tanh soft-caps.
"""

import re

import numpy as np

from ...weights import rope_tables, rotate_half_matrix

try:  # OpenVINO 2022.3, the last release with the Myriad plugin
    import openvino.runtime as ov
    from openvino.runtime import opset8 as op
except ImportError:  # 2025+, used to check graphs on the CPU plugin
    import openvino as ov
    from openvino import opset8 as op

F16 = np.float16
MATMULS = ("qkv", "o", "gate_up", "down")  # each layer's matmuls, named l{i}_{name} in the graphs
MASK_VALUE = -30000.0  # additive mask; finite so FP16 softmax never sees inf - inf

# Recover a stick left booted by a process that died without closing it. Needs
# patches/0001-myriad-honor-force-reset.patch; stock 2022.3 ignores the option.
RESET = {"MYRIAD_ENABLE_FORCE_RESET": "YES"}


def device_options(device, profile=False, **myriad):
    """Load options for `device`.

    The stick gets the force reset plus any `myriad` options; profiling turns on
    its per-stage timers, including the time it spends receiving inputs over USB.
    Any other device is only for checking a graph against the CPU reference, so
    it accumulates in f32 (an FP16 graph otherwise runs FP16 dot products on ARM).
    """
    if device == "MYRIAD":
        options = dict(RESET, **myriad)
        if profile:
            options.update(PERF_COUNT="YES", MYRIAD_ENABLE_RECEIVING_TENSOR_TIME="YES")
    else:
        options = {"INFERENCE_PRECISION_HINT": "f32"}
        if profile:
            options["PERF_COUNT"] = "YES"
    return options


def stage_of(node_type, exec_type):
    """The stage (a key of the backends' stage_labels) of a profiled node. The Myriad
    marks the nodes its neural compute engine runs "HwOp"; the rest run on the SHAVE
    vector cores."""
    if "HwOp" in exec_type:
        return "nce"
    kind = node_type.lower()
    if re.search("gemm|fullyconnected|matmul|conv", kind):
        return "matmul"
    if re.search("floor|power|convert", kind):  # rebuilding FP16 weights from int4 or int8 codes
        return "unpack"
    if re.search("softmax|mvn|normal", kind):
        return "norm"
    return "elementwise"


def stage_seconds(request, into, infer_seconds):
    """Add the last infer's device time per stage (stage_of) to `into`; return the total.

    The Myriad runs its stages one after another, so their times add up to the
    time it was busy. The "<Receive-Tensor>" timers are left out: on a streamed
    Llama 3.2 1B pass they add up to 10 s of a 5.6 s pass, so they overlap and
    are not wall time, while the compute stages (3.5 s) plus the upload at the
    measured 263 MB/s (2.1 s) account for the whole pass.

    The CPU plugin runs nodes on several threads at once: one layer that took
    1.9 ms reported 10.6 ms of node time. A device can't be busy for longer than
    the infer call took (`infer_seconds`), so overlapping times are scaled down
    to fit it, keeping their proportions.
    """
    times = {}
    for info in request.get_profiling_info():
        if info.status != ov.ProfilingInfo.Status.EXECUTED or info.node_type == "<Receive-Tensor>":
            continue
        key = stage_of(info.node_type, info.exec_type)
        times[key] = times.get(key, 0.0) + info.real_time.total_seconds()
    total = sum(times.values())
    fit = min(1.0, infer_seconds / total) if total else 1.0
    for key, seconds in times.items():
        into[key] = into.get(key, 0.0) + seconds * fit
    return total * fit


def export_blob(compiled):
    """A compiled model's blob as bytes (OpenVINO 2025+ returns a BytesIO)."""
    blob = compiled.export_model()
    return blob.getvalue() if hasattr(blob, "getvalue") else blob


def _i64(*values):
    return op.constant(np.array(values, np.int64))


def _const(array):
    return op.constant(np.ascontiguousarray(array, dtype=F16))


def _linear(x, linears, name):
    """x @ linears[name].T as a MatMul named `name`, so plugin options can address it."""
    node = op.matmul(x, op.constant(linears[name]), False, True)
    node.set_friendly_name(name)
    return node


def _rms_norm(x, hidden, eps, rows=1):
    """x / sqrt(mean(x^2) + eps) for each row of x [rows, hidden], without the gain."""
    both = op.reshape(op.concat([x, op.negative(x)], 1), _i64(1, rows, 2 * hidden), False)
    normed = op.mvn(both, _i64(2), True, eps, "inside_sqrt")
    normed = op.reshape(normed, _i64(rows, 2, hidden), False)
    first = op.strided_slice(normed, _i64(0, 0, 0), _i64(rows, 1, hidden), _i64(1, 1, 1), [0, 0, 0], [0, 0, 0])
    return op.reshape(first, _i64(rows, hidden), False)


def _scalar(value):
    return op.constant(np.array([value], F16))


def _activate(gate, kind):
    """gate * sigmoid(gate) (SiLU), or GELU's tanh form written with a sigmoid:
    0.5 * (1 + tanh(z)) == sigmoid(2z). x**3 may overflow FP16 to inf for |x| > 40,
    where the sigmoid saturates to exactly 0 or 1 anyway."""
    if kind == "gelu_tanh":
        cube = op.multiply(op.multiply(gate, gate), gate)
        z = op.multiply(op.add(gate, op.multiply(cube, _scalar(0.044715))), _scalar(2 * np.sqrt(2 / np.pi)))
        return op.multiply(gate, op.sigmoid(z))
    return op.multiply(gate, op.sigmoid(gate))


def _softcap(x, cap):
    return op.multiply(op.tanh(op.multiply(x, _scalar(1 / cap))), _scalar(cap)) if cap else x


def transformer_layer(config, h, tokens, linear, vector, cos, sin, mask, past_k, past_v):
    """One transformer layer over `tokens` rows of h [tokens, hidden].

    linear(x, kind) is x @ W^T for kind in qkv, o, gate_up, down. vector(kind) is
    a per-layer vector, already tiled to the shape it is used at (no broadcasting):
    qkv_bias [tokens, rows * head_dim], post_attn and post_mlp [tokens, hidden],
    qk_gain [tokens, heads + kv_heads, head_dim] or None when the caller folds the
    query/key gains into cos and sin. cos, sin [tokens, heads + kv_heads, head_dim],
    or None for a layer without RoPE. mask broadcasts to the scores
    [kv_heads, tokens * heads/kv_heads, past + tokens]; past_k, past_v [kv_heads, past, head_dim].
    Returns (h_out [tokens, hidden], k, v [kv_heads, tokens, head_dim]).
    """
    c, S = config, tokens
    hidden, d, kvh, heads = c.hidden, c.head_dim, c.kv_heads, c.heads
    rep, qk_rows = heads // kvh, heads + kvh

    qkv = linear(_rms_norm(h, hidden, c.residual_eps, rows=S), "qkv")
    if c.qkv_bias:
        qkv = op.add(qkv, vector("qkv_bias"))
    qk, v = op.variadic_split(op.reshape(qkv, _i64(S, qk_rows + kvh, d), False), _i64(1), _i64(qk_rows, kvh)).outputs()
    if c.qk_norm:
        qk = op.reshape(_rms_norm(op.reshape(qk, _i64(S * qk_rows, d), False), d, c.eps, rows=S * qk_rows),
                        _i64(S, qk_rows, d), False)
        gain = vector("qk_gain")
        if gain is not None:
            qk = op.multiply(qk, gain)
    if cos is not None:
        rotate = _const(rotate_half_matrix(d, c.rope_dim))
        qk = op.add(op.multiply(qk, cos), op.multiply(op.matmul(qk, rotate, False, False), sin))
    q, k = op.variadic_split(qk, _i64(1), _i64(heads, kvh)).outputs()
    q = op.reshape(op.transpose(op.reshape(q, _i64(S, kvh, rep, d), False), _i64(1, 0, 2, 3)), _i64(kvh, S * rep, d), False)
    k = op.transpose(k, _i64(1, 0, 2))  # [kvh, S, d]
    v = op.transpose(v, _i64(1, 0, 2))
    scores = _softcap(op.matmul(q, op.concat([past_k, k], 1), False, True), c.attn_softcap)
    attn = op.matmul(op.softmax(op.add(scores, mask), 2), op.concat([past_v, v], 1), False, False)
    attn = op.reshape(op.transpose(op.reshape(attn, _i64(kvh, S, rep, d), False), _i64(1, 0, 2, 3)), _i64(S, heads * d), False)
    o = linear(attn, "o")
    if c.post_norms:
        o = op.multiply(_rms_norm(o, hidden, c.eps, rows=S), vector("post_attn"))
    h1 = op.add(h, o)

    gate, up = op.split(linear(_rms_norm(h1, hidden, c.residual_eps, rows=S), "gate_up"), op.constant(np.int64(1)), 2).outputs()
    down = linear(op.multiply(_activate(gate, c.activation), up), "down")
    if c.post_norms:
        down = op.multiply(_rms_norm(down, hidden, c.eps, rows=S), vector("post_mlp"))
    return op.add(h1, down), k, v


def tiled_vectors(config, vectors, layer, tokens):
    """layer_vectors' entries for `layer`, tiled to the shapes transformer_layer
    takes them at, FP16 (qk_gain only for callers that do not fold it into cos/sin)."""
    c, i = config, layer
    tiled = {}
    if c.qkv_bias:
        tiled["qkv_bias"] = np.tile(vectors[f"l{i}_qkv_bias"], (tokens, 1))
    if c.qk_norm:
        gains = np.concatenate([np.tile(vectors[f"l{i}_q_gain"], (c.heads, 1)),
                                np.tile(vectors[f"l{i}_k_gain"], (c.kv_heads, 1))])
        tiled["qk_gain"] = np.tile(gains, (tokens, 1, 1))
    if c.post_norms:
        tiled["post_attn"] = np.tile(vectors[f"l{i}_post_attn"], (tokens, 1))
        tiled["post_mlp"] = np.tile(vectors[f"l{i}_post_mlp"], (tokens, 1))
    return {k: np.ascontiguousarray(a, dtype=F16) for k, a in tiled.items()}


def build_decode_graph(config, linears, vectors, max_len):
    """Return an ov.Model for one decode step over a cache of `max_len` slots.

    `linears` is weights.linear_weights(config, weights), `vectors` weights.layer_vectors.
    Inputs:  x [1, hidden] token embedding; cos, sin [1, heads + kv_heads, head_dim],
             and cos_local, sin_local for models with a local RoPE; mask [1, 1, max_len + 1]
             additive, last slot is the current token; past_k_i, past_v_i [kv_heads, max_len, head_dim].
    Outputs: logits [1, vocab]; kv [layers * 2, kv_heads, head_dim] holding each
             layer's new K row (rotated) then new V row.
    """
    c = config
    hidden, d, kvh = c.hidden, c.head_dim, c.kv_heads
    qk_rows = c.heads + kvh

    x = op.parameter([1, hidden], F16, name="x")
    mask = op.parameter([1, 1, max_len + 1], F16, name="mask")
    params = [x, mask]
    rope = []
    for suffix in ("", "_local")[: len(rope_tables(c))]:
        pair = (op.parameter([1, qk_rows, d], F16, name="cos" + suffix), op.parameter([1, qk_rows, d], F16, name="sin" + suffix))
        params += pair
        rope.append(pair)

    h = x
    new_kv = []
    for i in range(c.layers):
        past_k = op.parameter([kvh, max_len, d], F16, name=f"past_k_{i}")
        past_v = op.parameter([kvh, max_len, d], F16, name=f"past_v_{i}")
        params += [past_k, past_v]
        consts = tiled_vectors(c, vectors, i, 1)
        kind = c.layer_rope[i] if c.layer_rope else 0
        cos, sin = rope[kind] if kind >= 0 else (None, None)
        h, k_new, v_new = transformer_layer(
            c, h, 1, lambda t, name, i=i: _linear(t, linears, f"l{i}_{name}"),
            lambda name, consts=consts: _const(consts[name]), cos, sin, mask, past_k, past_v)
        new_kv += [op.reshape(k_new, _i64(1, kvh, d), False), op.reshape(v_new, _i64(1, kvh, d), False)]

    logits = _softcap(_linear(_rms_norm(h, hidden, eps=c.residual_eps), linears, "lm_head"), c.final_softcap)
    kv = op.concat(new_kv, 0)
    logits.output(0).get_tensor().set_names({"logits"})
    kv.output(0).get_tensor().set_names({"kv"})
    return ov.Model([logits, kv], params, "decode_step")
