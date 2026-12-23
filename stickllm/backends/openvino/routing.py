"""Pick the matmuls that must not run on the Myriad X's neural compute engine.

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

from ...calibrate import FP16_MAX, HEADROOM

SHAVE_KINDS = ("_o", "_gate_up", "_down")  # too imprecise on the hardware engine, see above


def plugin_weight_shift(weight):
    """The shift weights_analysis.cpp picks for a FullyConnected layer."""
    exponents = ((weight.view(np.uint16).astype(np.int32) >> 10) & 31) - 15
    shift = 15 - int(exponents.max())
    used = exponents[exponents != -15]
    mean = int(used.sum() / used.size) if used.size else -15  # C++ truncates toward zero
    return max(min(-mean, shift, 9), 0)  # 9 is correctShift's cap for FullyConnected


def hw_blacklist(linears, ranges):
    """Names of the matmuls to run on SHAVE: the imprecise kinds, and any whose
    scaled outputs would not fit in FP16."""
    return sorted(
        name for name, weight in linears.items()
        if name.endswith(SHAVE_KINDS) or ranges[name] * 2.0 ** plugin_weight_shift(weight) * HEADROOM > FP16_MAX
    )
