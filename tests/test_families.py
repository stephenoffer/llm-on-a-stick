"""Every supported family's float32 reference matches Hugging Face transformers."""

import numpy as np
import pytest

from stickllm.reference import ReferenceEngine
from stickllm.weights import load_model

from families import FAMILIES, as_vision_language, build

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71, 9, 13, 3000]


def hugging_face_logits(model, tokens):
    with torch.no_grad():
        return model(torch.tensor([tokens])).logits[0].numpy()


@pytest.mark.parametrize("family", FAMILIES)
def test_reference_matches_hugging_face(family, tmp_path, model_dir):
    model = build(family, tmp_path, model_dir)
    model.config._attn_implementation = "eager"
    want = hugging_face_logits(model, TOKENS)
    if family == "gemma3":
        as_vision_language(tmp_path)  # and read it back the way Gemma 3 4B ships
    config, weights = load_model(tmp_path)
    cpu = ReferenceEngine(config, weights, max_len=64)
    got = np.stack([cpu.step(t, p) for p, t in enumerate(TOKENS)])
    scale = np.abs(want).max()
    assert np.abs(got - want).max() < 2e-4 * scale, f"{family}: max |diff| {np.abs(got - want).max():.3g} of {scale:.3g}"
    assert (got.argmax(-1) == want.argmax(-1)).all()


@pytest.mark.parametrize("family", ["llama", "gemma3"])  # o/down carry the scale, or Gemma's post-norm gains
def test_residual_scale_changes_nothing(family, tmp_path, model_dir):
    """Dividing the residual stream (with the norms' eps divided to match) is exact."""
    from stickllm.weights import fold_residual_scale, linear_weights

    build(family, tmp_path, model_dir)
    config, weights = load_model(tmp_path)
    plain = ReferenceEngine(config, weights, max_len=32)
    linears = linear_weights(config, weights, np.float32)
    scaled = ReferenceEngine(fold_residual_scale(config, 64.0, linears), weights, max_len=32, linears=linears)
    for position, token in enumerate(TOKENS[:8]):
        want, got = plain.step(token, position), scaled.step(token, position)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.abs(want).max())
