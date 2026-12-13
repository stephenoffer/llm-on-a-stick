"""Pick the matmuls that must not run on the Myriad's hardware engine.

Two reasons keep a matmul on the SHAVE vector cores instead:

Overflow. The plugin's weights_analysis pass scales each hardware matmul's FP16
weights by 2**shift, picked from the weights' exponents, and divides the output
back down afterwards. The scaled output has to fit in FP16, so a layer whose real
outputs reach |y| saturates once |y| * 2**shift > 65504. The shift is reproduced
here exactly; the output range comes from running the float32 reference over a
few chats it answers itself.

Precision. The hardware engine's error grows as its inputs shrink: on the stick,
SmolLM2's layer-1 down projection fed Gaussian inputs is off by 0.7% at RMS 4,
4.6% at RMS 1 and 49% at RMS 0.1 (SHAVE: 0.02%). Transformer inputs are small
where CNN activations are not: the down projection sees SiLU(gate) * up at RMS
0.04-0.2, the output projection sees attention averages, and the normalized
inputs of gate_up carry outlier channels. With those three on SHAVE the stick
tracks the float32 reference at cosine >= 0.9998 over a whole chat (0.95 with
only the overflow rule), for 140 ms per token instead of 101.
"""

import numpy as np

from .chat import encode
from .cpu import CpuLlama
from .weights import fold_residual_scale

FP16_MAX = 65504.0
HEADROOM = 4.0  # outputs the calibration chats did not reach may still come
SHAVE_KINDS = ("_o", "_gate_up", "_down")  # too imprecise on the hardware engine, see above
NEW_TOKENS = 48

PROMPTS = [
    "What is the capital of France?",
    "Write a haiku about a tiny computer that lives inside a USB stick.",
    "Explain how a rainbow forms, in two sentences.",
    "List three tips for staying focused while studying.",
]


def plugin_weight_shift(weight):
    """The shift weights_analysis.cpp picks for a FullyConnected layer."""
    exponents = ((weight.view(np.uint16).astype(np.int32) >> 10) & 31) - 15
    shift = 15 - int(exponents.max())
    used = exponents[exponents != -15]
    mean = int(used.sum() / used.size) if used.size else -15  # C++ truncates toward zero
    return max(min(-mean, shift, 9), 0)  # 9 is correctShift's cap for FullyConnected


def output_ranges(config, weights, tokenizer, template, max_len, linears=None):
    """Largest |output| of every named matmul and of the residual stream over the
    calibration chats, plus the input energies CpuLlama.step records (l{i}_qkv_in,
    l{i}_gate_up_in). `linears` are float32 linear_weights to reuse."""
    stats = {}
    for prompt in PROMPTS:
        cpu = CpuLlama(config, weights, max_len, linears)
        ids = encode(tokenizer, template.format([("user", prompt)]))[:max_len]
        for position, token in enumerate(ids):
            logits = cpu.step(token, position, stats)
        for position in range(len(ids), min(len(ids) + NEW_TOKENS, max_len)):
            logits = cpu.step(int(logits.argmax()), position, stats)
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


def hw_blacklist(linears, ranges):
    """Names of the matmuls to run on SHAVE: the imprecise kinds, and any whose
    scaled outputs would not fit in FP16."""
    return sorted(
        name for name, weight in linears.items()
        if name.endswith(SHAVE_KINDS) or ranges[name] * 2.0 ** plugin_weight_shift(weight) * HEADROOM > FP16_MAX
    )
