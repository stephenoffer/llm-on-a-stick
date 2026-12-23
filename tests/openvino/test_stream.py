"""The streamed engine must compute what the CPU reference computes with the same
dequantized weights. It runs on whatever OpenVINO device this machine has: the
stick (MYRIAD, OpenVINO 2022.3) or the CPU plugin of a recent OpenVINO."""

import numpy as np
import pytest

pytest.importorskip("openvino")

from stickllm.backends.openvino import Myriad, OpenVinoCpu  # noqa: E402
from stickllm.backends.openvino.graph import MASK_VALUE, ov  # noqa: E402
from stickllm.backends.openvino.streamed import StreamedEngine, block_mask, block_rope, unpack_matmul  # noqa: E402
from stickllm.chat import encode, load_chat  # noqa: E402
from stickllm.quant import parse_format  # noqa: E402
from stickllm.reference import ReferenceEngine  # noqa: E402
from stickllm.weights import ModelConfig, load_model, rope_cos_sin, rope_tables  # noqa: E402

DEVICES = [d for d in ("MYRIAD", "CPU") if d in ov.Core().available_devices]
CONTEXT, BLOCK, NEW_TOKENS = 64, 4, 8
COSINE_FLOOR = 0.999  # same weights on both sides: only FP16 arithmetic differs


def dequantized(engine):
    """The float32 matrices the engine's packed weights stand for."""
    return engine.effective_linears()


def test_block_mask_is_causal_over_past_and_block():
    config = ModelConfig(hidden=8, layers=1, heads=2, kv_heads=1, head_dim=4, ffn=8, vocab=4, eps=1e-5, rope_theta=1e4)
    mask = block_mask(config, start=3, block=2, max_len=6)
    visible = mask[0] == 0
    assert mask.shape == (1, 4, 8)
    for row, token in enumerate([0, 0, 1, 1]):  # two query heads share each KV head
        assert visible[row, :3].all() and not visible[row, 3:6].any()  # past slots 0-2 only
        assert list(visible[row, 6:]) == [True, token == 1]  # the block, causally
    assert mask.min() == np.float16(MASK_VALUE)


def test_folded_query_key_gains_equal_a_gain_after_the_norm():
    """block_rope's cos/sin with the gains folded in must equal rope(gain * x)."""
    from stickllm.reference import rotate_half

    config = ModelConfig(hidden=8, layers=1, heads=1, kv_heads=1, head_dim=8, ffn=8, vocab=4, eps=1e-5,
                         rope_theta=1e4, qk_norm=True, rotary_dim=6)
    rng = np.random.default_rng(0)
    vectors = {"l0_q_gain": rng.standard_normal(8).astype(np.float32),
               "l0_k_gain": rng.standard_normal(8).astype(np.float32)}
    cos, sin = block_rope(config, rope_tables(config), vectors, start=5, block=1)
    x = rng.standard_normal((2, 8)).astype(np.float32)  # a query row and a key row
    plain_cos, plain_sin = rope_cos_sin(5, rope_tables(config)[0], 8)
    gained = x * np.stack([vectors["l0_q_gain"], vectors["l0_k_gain"]])
    want = gained * plain_cos + rotate_half(gained, 6) * plain_sin
    got = x * cos[0, 0].astype(np.float32) + rotate_half(x, 6) * sin[0, 0].astype(np.float32)
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])
@pytest.mark.parametrize("weight_format", ["int8", "int4"])
def test_matches_cpu_reference(model_dir, device, weight_format):
    engine = StreamedEngine(model_dir, max_len=CONTEXT, weight_format=weight_format, block=BLOCK,
                           device=device, log=lambda _: None)
    _, weights = load_model(model_dir)
    reference = ReferenceEngine(engine.config, weights, CONTEXT, dequantized(engine))  # with its residual scale
    tokenizer, template = load_chat(model_dir)
    tokens = encode(tokenizer, template.format([("user", "What is the capital of France?")]))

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
    for load in ("first", "cached"):  # a graph imported from the cache would report one "UNKNOWN" stage
        engine = StreamedEngine(model_dir, max_len=CONTEXT, weight_format="int4", block=BLOCK, device=device,
                               log=lambda _: None, profile=True)
        finished = []
        engine.on_layer = lambda index, seconds, finished=finished: finished.append(index)
        engine.run([1, 2, 3], 0)
        last = engine.last_pass
        assert finished == list(range(engine.config.layers)) and len(last["layer_seconds"]) == engine.config.layers
        assert last["tokens"] == 3 and last["link_bytes"] == engine.link_bytes_per_pass
        assert 0 < last["device_seconds"] <= last["seconds"], load
        named = (Myriad if device == "MYRIAD" else OpenVinoCpu).stage_labels
        assert set(last["stages"]) <= set(named) - {"host"}, last["stages"]
        # a graph imported from the cache once reported a single "UNKNOWN" stage instead of the real ones
        assert "matmul" in last["stages"] or "nce" in last["stages"], (load, last["stages"])
        info = engine.describe()
        assert info["mode"] == "streamed" and info["weights"] == "int4" and info["block"] == BLOCK
        assert info["link_bytes"] == engine.link_bytes_per_pass > info["weight_bytes"] > 0
        del engine


@pytest.mark.parametrize("weight_format", ["int8", "int4", "int4g64"])
@pytest.mark.parametrize("shift", [0, 6])
def test_pack_matmul_round_trips(weight_format, shift):
    from stickllm.quant import dequantize, quantize
    from stickllm.backends.openvino.streamed import pack_matmul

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
    from stickllm.backends.openvino.streamed import pack_matmul

    w = np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32) * 1e-3  # scales ~3e-5
    _, unshifted, _ = pack_matmul(w, 8, 128)
    assert unshifted.min() < 2.0 ** -14
    output_range = float(np.abs(w).sum(1).max())  # bounds |w @ x| for |x| <= 1
    _, scales, _ = pack_matmul(w, 8, 128, output_shift(output_range))
    assert scales.min() >= 2.0 ** -14


def test_stage_times_never_exceed_the_infer_call():
    """The CPU plugin's node timers overlap (threads); the Myriad's run one after another."""
    from datetime import timedelta
    from types import SimpleNamespace

    from stickllm.backends.openvino.graph import stage_seconds

    def request(*nodes):
        infos = [SimpleNamespace(status=ov.ProfilingInfo.Status.EXECUTED, node_type=kind, exec_type=exec_type,
                                 real_time=timedelta(seconds=seconds)) for kind, exec_type, seconds in nodes]
        return SimpleNamespace(get_profiling_info=lambda: infos)

    nodes = [("MatMul", "jit_f32", 0.006), ("Softmax", "ref_f32", 0.002), ("<Receive-Tensor>", "", 9.0)]
    overlapping, sequential = {}, {}
    assert stage_seconds(request(*nodes), overlapping, infer_seconds=0.004) == pytest.approx(0.004)
    assert overlapping == pytest.approx({"matmul": 0.003, "norm": 0.001})  # proportions kept
    assert stage_seconds(request(*nodes), sequential, infer_seconds=0.010) == pytest.approx(0.008)
    assert sequential == pytest.approx({"matmul": 0.006, "norm": 0.002})  # the rest was the transfer
