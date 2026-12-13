"""plugin_weight_shift must match weights_analysis.cpp in the 2022.3 MYRIAD plugin:
shift = min(-mean_exponent, 15 - max_exponent, 9), floored at 0, where exponents
are FP16 exponent fields minus 15 and the mean skips zeros (exponent -15)."""

import numpy as np

from stickllm.calibrate import FP16_MAX, HEADROOM, hw_blacklist, plugin_weight_shift


def f16(*values):
    return np.array(values, np.float16)


def test_shift_brings_mean_exponent_to_zero():
    assert plugin_weight_shift(f16(0.01, -0.01, 0.012)) == 7  # 0.01 = 1.28 * 2**-7


def test_zeros_do_not_count_toward_the_mean():
    assert plugin_weight_shift(f16(0.01, 0.0, 0.0, 0.0)) == 7


def test_mean_is_truncated_toward_zero_like_cpp():
    # exponents -7 and -8 average to -7.5; static_cast<int> gives -7, so shift 7
    assert plugin_weight_shift(f16(0.01, 0.005)) == 7


def test_largest_weight_limits_the_shift():
    # mean exponent (30 * -7 + 12) / 31 truncates to -6, but 15 - 12 = 3 is smaller
    assert plugin_weight_shift(f16(*[0.01] * 30, 4096.0)) == 3


def test_fully_connected_cap_is_nine():
    assert plugin_weight_shift(f16(2.0 ** -12, 2.0 ** -12)) == 9


def test_large_weights_get_no_scale():
    assert plugin_weight_shift(f16(1000.0, -1000.0)) == 0


def test_blacklist_flags_only_layers_that_would_saturate():
    linears = {"small": f16(0.01, 0.01), "sink": f16(0.01, 0.01)}  # both shift 7
    limit = FP16_MAX / HEADROOM / 2 ** 7
    assert hw_blacklist(linears, {"small": limit * 0.9, "sink": limit * 1.1}) == ["sink"]
