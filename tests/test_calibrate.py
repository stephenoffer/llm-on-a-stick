"""plugin_weight_shift must match weights_analysis.cpp in the 2022.3 MYRIAD plugin:
shift = min(-mean_exponent, 15 - max_exponent, 9), floored at 0, where exponents
are FP16 exponent fields minus 15 and the mean skips zeros (exponent -15)."""

import numpy as np

from stickllm.backends.openvino.routing import hw_blacklist, plugin_weight_shift
from stickllm.calibrate import FP16_MAX, HEADROOM, output_shift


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


def test_imprecise_kinds_always_run_on_shave():
    linears = {name: f16(0.01, 0.01) for name in ("l0_qkv", "l0_o", "l0_gate_up", "l0_down", "lm_head")}
    assert hw_blacklist(linears, dict.fromkeys(linears, 1.0)) == ["l0_down", "l0_gate_up", "l0_o"]


def test_output_shift_keeps_headroom_inside_fp16():
    for output_range in (0.01, 1.0, 37.0, 1000.0):
        k = output_shift(output_range)
        assert output_range * 2.0 ** k * HEADROOM <= FP16_MAX < output_range * 2.0 ** (k + 1) * HEADROOM or k == 14
    assert output_shift(1e-9) == 14  # capped: 2**-14 is the smallest normal FP16
    assert output_shift(30000.0) == 0  # never scaled down


def test_residual_scale_keeps_the_stream_inside_fp16():
    from stickllm.calibrate import HEADROOM, residual_scale
    from stickllm.weights import ModelConfig

    config = ModelConfig(hidden=8, layers=2, heads=2, kv_heads=1, head_dim=4, ffn=8, vocab=4, eps=1e-6, rope_theta=1e4)
    assert residual_scale(config, {"l0_residual": 900.0, "l1_residual": 1700.0}) == 1.0
    scale = residual_scale(config, {"l0_residual": 30.0, "l1_residual": 102956.0})  # Gemma 3 270M's peak
    assert scale == 8.0 and 102956.0 / scale * HEADROOM <= 65504
