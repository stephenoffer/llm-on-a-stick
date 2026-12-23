"""Measure a model's value ranges on the float32 reference, for FP16 hardware.

FP16 tops out at 65504, and a transformer's first token (an attention sink)
pushes some activations far past what the other tokens reach: SmolLM2's
residual stream hits 26,000 there and Gemma 3 270M's 103,000. output_ranges runs
the reference over a few chats it answers itself and records the largest |value|
each matmul and the residual stream reach. From those:

  residual_scale  a power of two to carry the residual stream divided by, which
                  is exact (see weights.fold_residual_scale).
  output_shift    how far a matmul's output can be scaled up and still fit, which
                  keeps quantization scales clear of FP16's subnormals.

Every range gets HEADROOM on top, for outputs the calibration chats didn't reach.
"""

import numpy as np

from .chat import encode
from .reference import ReferenceEngine
from .weights import fold_residual_scale

FP16_MAX = 65504.0
HEADROOM = 4.0  # outputs the calibration chats did not reach may still come
NEW_TOKENS = 48

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about a tiny computer that lives inside a USB stick.",
    "Explain how a rainbow forms, in two sentences.",
    "List three tips for staying focused while studying.",
]


def output_ranges(config, weights, tokenizer, template, max_len, linears=None):
    """Largest |output| of every named matmul and of the residual stream over the
    calibration chats, plus the input energies ReferenceEngine.step records (l{i}_qkv_in,
    l{i}_gate_up_in). `linears` are float32 linear_weights to reuse."""
    stats = {}
    for prompt in PROMPTS:
        reference = ReferenceEngine(config, weights, max_len, linears)
        ids = encode(tokenizer, template.format([("user", prompt)]))[:max_len]
        for position, token in enumerate(ids):
            logits = reference.step(token, position, stats)
        for position in range(len(ids), min(len(ids) + NEW_TOKENS, max_len)):
            logits = reference.step(int(logits.argmax()), position, stats)
    return stats


def output_shift(output_range, limit=14):
    """The largest k <= limit for which an output range times 2**k, with headroom,
    still fits in FP16 (0 if even k = 0 leaves no headroom)."""
    k = int(np.floor(np.log2(FP16_MAX / (HEADROOM * max(output_range, 1e-30)))))
    return min(max(k, 0), limit)


def residual_scale(config, ranges):
    """The power of two to divide the residual stream by so that it stays inside
    FP16 with headroom (1 if it already does); `ranges` from output_ranges."""
    peak = max(ranges[f"l{i}_residual"] for i in range(config.layers)) * HEADROOM
    return float(2 ** max(0, int(np.ceil(np.log2(peak / FP16_MAX))))) if peak > FP16_MAX else 1.0


def apply_residual_scale(config, ranges, linears):
    """Pick residual_scale(config, ranges), fold it into `linears` (in place) and
    `ranges`; return the new config."""
    scale = residual_scale(config, ranges)
    if scale == 1.0:
        return config
    for name in list(ranges):
        if name.endswith("_residual") or (not config.post_norms and name.endswith(("_o", "_down"))):
            ranges[name] /= scale
    return fold_residual_scale(config, scale, linears)
