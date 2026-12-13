"""Quantization: exact int4 packing, and errors no worse than plain rounding."""

import numpy as np
import pytest

from stickllm.quant import dequantize, pack_int4, quantize, unpack_int4

rng = np.random.default_rng(0)


def test_int4_packing_round_trips_through_the_device_arithmetic():
    q = rng.integers(-8, 8, size=(64, 256)).astype(np.int8)
    packed = pack_int4(q)
    assert packed.dtype == np.uint8 and packed.shape == (128, 64) and packed.flags.c_contiguous
    np.testing.assert_array_equal(unpack_int4(packed), q)


@pytest.mark.parametrize("bits, group", [(4, 32), (4, 128), (8, 256)])
def test_codes_stay_in_range(bits, group):
    q, scale = quantize(rng.standard_normal((32, 256)), bits, group)
    assert q.min() >= -(2 ** (bits - 1)) and q.max() <= 2 ** (bits - 1) - 1
    assert scale.shape == (32, 256 // group)


def test_beats_round_to_nearest_on_heavy_tails():
    w = rng.standard_t(df=3, size=(256, 512)).astype(np.float32)  # outliers, like real weights
    q, scale = quantize(w, 4, 32)
    groups = w.reshape(256, 16, 32)
    rtn_scale = np.abs(groups).max(-1, keepdims=True) / 7
    rtn = (np.clip(np.rint(groups / rtn_scale), -8, 7) * rtn_scale).reshape(w.shape)
    assert np.square(dequantize(q, scale) - w).mean() < 0.9 * np.square(rtn - w).mean()


def test_int8_per_channel_is_nearly_lossless():
    w = rng.standard_normal((64, 512)).astype(np.float32)
    q, scale = quantize(w, 8, 512)
    assert np.abs(dequantize(q, scale) - w).max() < np.abs(w).max() / 127


def test_rejects_groups_that_do_not_divide_the_input():
    with pytest.raises(ValueError):
        quantize(np.zeros((4, 100)), 4, 32)
