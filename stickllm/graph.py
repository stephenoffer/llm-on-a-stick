"""Build a static-shape, FP16 OpenVINO graph of one Llama decode step that the
Myriad X can run.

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
  (25936 * 8 > 65504) and saturate. calibrate.py finds those layers and the
  engine runs them on the SHAVE vector cores instead (MYRIAD_HW_BLACK_LIST).

Every per-channel gain and scale is folded into the next matmul's weights, so
the device runs MatMul, MVN, Softmax, Sigmoid and a few reshapes, nothing else.
"""

from pathlib import Path

import numpy as np

try:  # OpenVINO 2022.3, the last release with the Myriad plugin
    import openvino.runtime as ov
    from openvino.runtime import opset8 as op
except ImportError:  # 2025+, used to check graphs on the CPU plugin
    import openvino as ov
    from openvino import opset8 as op

F16 = np.float16
MASK_VALUE = -30000.0  # additive mask; finite so FP16 softmax never sees inf - inf


BLOB_DIR = Path(__file__).resolve().parent.parent / "blobs"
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


def stage_seconds(request, into):
    """Add the last infer's device time per stage type to `into`; return the total.

    Stages the Myriad runs on its neural compute engine are marked " · NCE";
    the rest run on the SHAVE vector cores.
    """
    total = 0.0
    for info in request.get_profiling_info():
        if info.status != ov.ProfilingInfo.Status.EXECUTED:
            continue
        seconds = info.real_time.total_seconds()
        key = info.node_type + (" · NCE" if "HwOp" in info.exec_type else "")
        into[key] = into.get(key, 0.0) + seconds
        total += seconds
    return total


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


def _rotate_half_matrix(head_dim):
    """R with x @ R == concat(-x[half:], x[:half]) along the last axis."""
    half = head_dim // 2
    r = np.zeros((head_dim, head_dim), np.float32)
    r[np.arange(half) + half, np.arange(half)] = -1.0
    r[np.arange(half), np.arange(half) + half] = 1.0
    return r


def build_decode_graph(config, linears, max_len):
    """Return an ov.Model for one decode step over a cache of `max_len` slots.

    `linears` is weights.linear_weights(config, weights).
    Inputs:  x [1, hidden] token embedding; cos, sin [heads + 2*kv_heads, head_dim]
             (rows for V are 1 and 0); mask [1, 1, max_len + 1] additive, last
             slot is the current token; past_k_i, past_v_i [kv_heads, max_len, head_dim].
    Outputs: logits [1, vocab]; kv [layers * 2, kv_heads, head_dim] holding each
             layer's new K row (rotated) then new V row.
    """
    c = config
    hidden, d, kvh, heads = c.hidden, c.head_dim, c.kv_heads, c.heads
    rep, rows = heads // kvh, heads + 2 * kvh

    x = op.parameter([1, hidden], F16, name="x")
    cos = op.parameter([rows, d], F16, name="cos")
    sin = op.parameter([rows, d], F16, name="sin")
    mask = op.parameter([1, 1, max_len + 1], F16, name="mask")
    params = [x, cos, sin, mask]
    rotate = _const(_rotate_half_matrix(d))

    h = x
    new_kv = []
    for i in range(c.layers):
        past_k = op.parameter([kvh, max_len, d], F16, name=f"past_k_{i}")
        past_v = op.parameter([kvh, max_len, d], F16, name=f"past_v_{i}")
        params += [past_k, past_v]

        qkv = _linear(_rms_norm(h, hidden, eps=c.eps), linears, f"l{i}_qkv")
        qkv = op.reshape(qkv, _i64(rows, d), False)
        qkv = op.add(op.multiply(qkv, cos), op.multiply(op.matmul(qkv, rotate, False, False), sin))
        q, k_new, v_new = op.variadic_split(qkv, _i64(0), _i64(heads, kvh, kvh)).outputs()
        q = op.reshape(q, _i64(kvh, rep, d), False)
        k_new = op.reshape(k_new, _i64(kvh, 1, d), False)
        v_new = op.reshape(v_new, _i64(kvh, 1, d), False)
        new_kv += [op.reshape(k_new, _i64(1, kvh, d), False), op.reshape(v_new, _i64(1, kvh, d), False)]

        keys = op.concat([past_k, k_new], 1)
        values = op.concat([past_v, v_new], 1)
        scores = op.add(op.matmul(q, keys, False, True), mask)
        attn = op.matmul(op.softmax(scores, 2), values, False, False)
        attn = op.reshape(attn, _i64(1, hidden), False)
        h = op.add(h, _linear(attn, linears, f"l{i}_o"))

        gate_up = _linear(_rms_norm(h, hidden, eps=c.eps), linears, f"l{i}_gate_up")
        gate, up = op.variadic_split(gate_up, _i64(1), _i64(c.ffn, c.ffn)).outputs()
        act = op.multiply(op.multiply(gate, op.sigmoid(gate)), up)
        h = op.add(h, _linear(act, linears, f"l{i}_down"))

    logits = _linear(_rms_norm(h, hidden, eps=c.eps), linears, "lm_head")
    kv = op.concat(new_kv, 0)
    logits.output(0).get_tensor().set_names({"logits"})
    kv.output(0).get_tensor().set_names({"kv"})
    return ov.Model([logits, kv], params, "llama_decode_step")
