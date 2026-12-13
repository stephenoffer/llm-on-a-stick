"""On the Neural Compute Stick 2 the logits must track the float32 reference.
Where there is no stick, the same graph runs on the CPU plugin of a recent
OpenVINO, which checks the graph itself.

Both engines are fed the same tokens: a chat prompt, then the reference's own
greedy continuation, so a disagreement at one position cannot derail the rest.
"""

import numpy as np
import pytest
from tokenizers import Tokenizer

from stickllm.chat import encode, template_for
from stickllm.cpu import CpuLlama
from stickllm.graph import ov
from stickllm.weights import load_model

DEVICES = [d for d in ("MYRIAD", "CPU") if d in ov.Core().available_devices]

PROMPT = "Write a haiku about a tiny computer that lives inside a USB stick."
CONTEXT = 256  # the demo's default, so the compiled blob is shared
NEW_TOKENS = 48
# FP16 weights and activations cost about 1e-3 relative error per op, which
# leaves the logits' direction intact. A saturating layer, like the ones
# calibrate.py moves off the hardware engine, drops this to ~0.8 at once.
COSINE_FLOOR = 0.999
# FP16 rounding may flip the top token where the reference's top two nearly tie.
TOP1_AGREEMENT = 0.95


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@pytest.mark.parametrize("device", DEVICES or [pytest.param("none", marks=pytest.mark.skip("no OpenVINO device"))])
def test_stick_tracks_reference(model_dir, device):
    from stickllm.stick import StickLlama

    stick = StickLlama(model_dir, max_len=CONTEXT, device=device, log=lambda message: None)
    cpu = CpuLlama(*load_model(model_dir), max_len=CONTEXT)
    tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    tokens = encode(tokenizer, template_for(tokenizer).format([("user", PROMPT)]))
    cosines, agree = [], []
    for position in range(len(tokens) + NEW_TOKENS):
        expected = cpu.step(tokens[position], position)
        got = stick.step(tokens[position], position)
        cosines.append(cosine(expected, got))
        agree.append(expected.argmax() == got.argmax())
        if position + 1 == len(tokens):
            tokens.append(int(expected.argmax()))
    assert min(cosines) > COSINE_FLOOR, f"worst position {int(np.argmin(cosines))}: {min(cosines):.5f}"
    assert np.mean(agree) >= TOP1_AGREEMENT, f"top-1 agreement {np.mean(agree):.3f}"
