"""The streamed engine must compute what the CPU reference computes with the same
dequantized weights. It runs on whatever OpenVINO device this machine has: the
stick (MYRIAD, OpenVINO 2022.3) or the CPU plugin of a recent OpenVINO."""

import numpy as np
import pytest
from tokenizers import Tokenizer

from stickllm.chat import encode, template_for
from stickllm.cpu import CpuLlama
from stickllm.graph import MASK_VALUE, ov
from stickllm.quant import parse_format
from stickllm.stream import MATMULS, StreamedLlama, block_inputs, unpack_matmul
from stickllm.weights import load_model

DEVICES = [d for d in ("MYRIAD", "CPU") if d in ov.Core().available_devices]
CONTEXT, BLOCK, NEW_TOKENS = 64, 4, 8
COSINE_FLOOR = 0.999  # same weights on both sides: only FP16 arithmetic differs


def dequantized(engine):
    """The float32 matrices the engine's packed weights stand for."""
    bits, _ = parse_format(engine.weight_format)
    linears = {"lm_head": engine.lm_head}
    for i, layer in enumerate(engine.layers):
        for name in MATMULS:
            linears[f"l{i}_{name}"] = unpack_matmul(
                layer[f"{name}_codes"], layer[f"{name}_scales"], layer[f"{name}_unscale"], bits)
    return linears


def test_block_inputs_mask_is_causal_over_past_and_block():
    from stickllm.weights import LlamaConfig

    config = LlamaConfig(hidden=8, layers=1, heads=2, kv_heads=1, head_dim=4, ffn=8, vocab=4,
                         eps=1e-5, rope_theta=1e4, tie_embeddings=True)
    cos, sin, mask = block_inputs(config, np.ones(2), start=3, block=2, max_len=6)
    visible = mask[0] == 0
    assert mask.shape == (1, 4, 8) and cos.shape == sin.shape == (2, 4, 4)
    for row, token in enumerate([0, 0, 1, 1]):  # two query heads share each KV head
        assert visible[row, :3].all() and not visible[row, 3:6].any()  # past slots 0-2 only
        assert list(visible[row, 6:]) == [True, token == 1]  # the block, causally
    assert (cos[:, 3] == 1).all() and (sin[:, 3] == 0).all()  # the V row is not rotated
    assert mask.min() == np.float16(MASK_VALUE)


@pytest.mark.parametrize("device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])
@pytest.mark.parametrize("weight_format", ["int8", "int4"])
def test_matches_cpu_reference(model_dir, device, weight_format):
    engine = StreamedLlama(model_dir, max_len=CONTEXT, weight_format=weight_format, block=BLOCK,
                           device=device, log=lambda _: None)
    config, weights = load_model(model_dir)
    reference = CpuLlama(config, weights, CONTEXT, dequantized(engine))
    tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tokens = encode(tokenizer, template_for(tokenizer).format([("user", "What is the capital of France?")]))

    cosines, agree = [], []

    def compare(got, expected):
        cosines.append(got @ expected / np.linalg.norm(got) / np.linalg.norm(expected))
        agree.append(got.argmax() == expected.argmax())

    for start in range(0, len(tokens), BLOCK):
        chunk = tokens[start:start + BLOCK]
        got = engine.run(chunk, start)
        for offset, token in enumerate(chunk):
            expected = reference.step(token, start + offset)
        compare(got, expected)
    for position in range(len(tokens), len(tokens) + NEW_TOKENS):
        token = int(expected.argmax())
        expected = reference.step(token, position)
        compare(engine.step(token, position), expected)

    print(f"{device} {weight_format}: min cosine {min(cosines):.5f}, top-1 {np.mean(agree):.0%}")
    assert min(cosines) >= COSINE_FLOOR
    assert all(agree)


@pytest.mark.parametrize("device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])
def test_last_pass_reports_timings(model_dir, device):
    engine = StreamedLlama(model_dir, max_len=CONTEXT, weight_format="int4", block=BLOCK, device=device,
                           log=lambda _: None, profile=True)
    finished = []
    engine.on_layer = lambda index, seconds: finished.append(index)
    engine.run([1, 2, 3], 0)
    last = engine.last_pass
    assert finished == list(range(engine.config.layers)) and len(last["layer_seconds"]) == engine.config.layers
    assert last["tokens"] == 3 and last["usb_bytes"] == engine.usb_bytes_per_step
    assert 0 < last["device_seconds"] <= last["seconds"] and last["stages"]


@pytest.mark.parametrize("weight_format", ["int8", "int4", "int4g64"])
@pytest.mark.parametrize("shift", [0, 6])
def test_pack_matmul_round_trips(weight_format, shift):
    from stickllm.quant import dequantize, quantize
    from stickllm.stream import pack_matmul

    bits, group = parse_format(weight_format)
    w = np.random.default_rng(0).standard_normal((96, 256)).astype(np.float32) * 0.05
    codes, scales, unscale = pack_matmul(w, bits, group or 256, shift)
    assert codes.flags.c_contiguous and scales.flags.c_contiguous
    assert unscale.dtype == np.float16 and float(unscale[0]) == 2.0 ** -shift
    expected = dequantize(*quantize(w, bits, group or 256))
    np.testing.assert_allclose(unpack_matmul(codes, scales, unscale, bits), expected, rtol=2e-3, atol=1e-6)


def test_shift_lifts_tiny_scales_out_of_the_subnormals():
    """The Myriad flushes FP16 subnormals to zero: a row whose scale is one vanishes."""
    from stickllm.calibrate import output_shift
    from stickllm.stream import pack_matmul

    w = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32) * 1e-3  # scales ~3e-5
    _, unshifted, _ = pack_matmul(w, 8, 128)
    assert unshifted.min() < 2.0 ** -14
    output_range = float(np.abs(w).sum(1).max())  # bounds |w @ x| for |x| <= 1
    _, scales, _ = pack_matmul(w, 8, 128, output_shift(output_range))
    assert scales.min() >= 2.0 ** -14
