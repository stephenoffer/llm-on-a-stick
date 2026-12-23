"""Weight quantization, for models whose FP16 weights don't fit on a device.

Symmetric and per group of `group` consecutive input channels: w ~ q * scale,
with q an integer in [-2^(bits-1), 2^(bits-1) - 1]. At 4 bits a few clipping
levels are tried per group and the one with the least squared error is kept; at
8 bits the step is already so fine that clipping saves almost nothing and only
hurts outlier weights, so the full range is used. Either way the scale is then
refit by least squares for the integers chosen.

Packed int4, the layout the OpenVINO backends stream, is stored transposed,
[in / 2, out], so the device multiplies x @ codes with no transpose. Byte [j, o] holds input channel j of output o in
its low nibble and channel j + in/2 in its high one, each biased by 8. The
device unpacks in FP16 with no rounding error: high = floor(v / 16 - 8) and
low = v - 136 - 16 * high give the signed codes directly.
"""

import re

import numpy as np

CLIP_LEVELS = np.linspace(0.70, 1.0, 13)  # fractions of the group's max |w| tried as the top level at 4 bits


def parse_format(name):
    """'int8' -> (8, None), per output channel; 'int4' -> (4, 32); 'int4g64' -> (4, 64)."""
    match = re.fullmatch(r"int([48])(?:g(\d+))?", name)
    if not match:
        raise ValueError(f"unknown weight format {name!r}: use int8, int4 or int4g<group>")
    bits = int(match[1])
    return bits, int(match[2]) if match[2] else (32 if bits == 4 else None)


def quantize(weight, bits, group, grid="search"):
    """Return (q int8 [out, in], scale float32 [out, in // group]).

    grid "search" tries clipping levels at 4 bits and refits each scale; "q4_0" is
    llama.cpp's Q4_0, the grid quantization-aware trained checkpoints are trained
    for: scale = the group's largest-magnitude weight / -8, so that weight is exact."""
    out, inp = weight.shape
    if inp % group:
        raise ValueError(f"{inp} input channels do not split into groups of {group}")
    w = weight.reshape(out, inp // group, group).astype(np.float32)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    if grid == "q4_0":
        if bits != 4:
            raise ValueError("the q4_0 grid is 4-bit")
        extreme = np.take_along_axis(w, np.abs(w).argmax(-1)[..., None], -1)
        scale = np.where(extreme == 0, 1.0, extreme / -8.0)
        q = np.clip(np.rint(w / scale), lo, hi)
        return q.astype(np.int8).reshape(out, inp), scale[..., 0].astype(np.float32)
    absmax = np.abs(w).max(-1, keepdims=True)
    absmax[absmax == 0] = 1.0
    best_err = best_scale = None
    for clip in CLIP_LEVELS if bits <= 4 else (1.0,):
        scale = absmax * clip / hi
        q = np.clip(np.rint(w / scale), lo, hi)
        err = np.square(q * scale - w).sum(-1, keepdims=True)
        if best_err is None:
            best_err, best_scale = err, scale
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_scale = np.where(better, scale, best_scale)
    q = np.clip(np.rint(w / best_scale), lo, hi)
    qq = np.square(q).sum(-1, keepdims=True)
    refit = np.where(qq > 0, (q * w).sum(-1, keepdims=True) / np.maximum(qq, 1), best_scale)
    return q.astype(np.int8).reshape(out, inp), refit[..., 0].astype(np.float32)


def dequantize(q, scale):
    """float32 [out, in] from quantize()'s output."""
    out, inp = q.shape
    groups = scale.shape[1]
    return (q.reshape(out, groups, inp // groups) * scale[..., None]).reshape(out, inp).astype(np.float32)


def pack_int4(q):
    """uint8 [in // 2, out] holding int4 codes q [out, in]; see the module docstring."""
    codes = (q.T + 8).astype(np.uint8)
    half = codes.shape[0] // 2
    return np.ascontiguousarray(codes[:half] + np.uint8(16) * codes[half:])


def unpack_int4(packed):
    """Inverse of pack_int4, computed the way the device does: FP16 and floor()."""
    v = packed.astype(np.float16)
    high = np.floor(v / np.float16(16) - np.float16(8))
    low = v - np.float16(136) - np.float16(16) * high
    return np.concatenate([low, high], axis=0).T.astype(np.int8)


GAIN_SPLITS = (0.0, 0.5, 1.0)  # exponents a tried by split_gain


def split_gain(raw, gain, energy, bits, group, grid="search", splits=GAIN_SPLITS):
    """How to quantize x @ (raw * gain)^T, where `gain` scales the input channels:
    quantize raw * |gain|**a and multiply the input by gain / |gain|**a at run time.

    a = 1 folds the whole gain into the weights, a = 0 keeps the raw weights. Folding
    a spiky gain lets one loud channel set the step for its whole group (Gemma's gains
    reach 50). Picks the a in `splits` with the least output error, estimated as the
    weight error per input channel times `energy`, that channel's mean square input.
    Returns (weight to quantize [out, in] float32, input scale [in] float32)."""
    want = raw * gain
    best = None
    for a in splits:
        magnitude = np.abs(gain) ** a if a else np.ones_like(gain)  # a dead channel (gain 0) stays dead
        scale = np.divide(gain, magnitude, out=np.zeros_like(gain), where=magnitude != 0)
        weight = raw * magnitude
        error = (np.square(dequantize(*quantize(weight, bits, group, grid)) * scale - want).sum(0) * energy).sum()
        if best is None or error < best[0]:
            best = (error, weight, scale)
    return best[1], best[2].astype(np.float32)
