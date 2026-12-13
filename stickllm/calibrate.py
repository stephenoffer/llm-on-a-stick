"""Pick the matmuls that would overflow on the Myriad's hardware engine.

The plugin's weights_analysis pass scales each hardware matmul's FP16 weights by
2**shift, picked from the weights' exponents, and divides the output back down
afterwards. The scaled output has to fit in FP16, so a layer whose real outputs
reach |y| saturates once |y| * 2**shift > 65504. The shift is reproduced here
exactly; the output range comes from running the float32 reference over a few
chats it answers itself.
"""

import numpy as np

from .chat import encode, template_for
from .cpu import CpuLlama

FP16_MAX = 65504.0
HEADROOM = 4.0  # outputs the calibration chats did not reach may still come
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


def output_ranges(config, weights, tokenizer, max_len):
    """Largest |output| of every named matmul over the calibration chats."""
    stats = {}
    template = template_for(tokenizer)
    for prompt in PROMPTS:
        cpu = CpuLlama(config, weights, max_len)
        ids = encode(tokenizer, template.format([("user", prompt)]))
        for position, token in enumerate(ids):
            logits = cpu.step(token, position, stats)
        for position in range(len(ids), min(len(ids) + NEW_TOKENS, max_len)):
            logits = cpu.step(int(logits.argmax()), position, stats)
    return stats


def hw_blacklist(linears, ranges):
    """Names of the matmuls whose scaled outputs would not fit in FP16."""
    return sorted(
        name for name, weight in linears.items()
        if ranges[name] * 2.0 ** plugin_weight_shift(weight) * HEADROOM > FP16_MAX
    )
