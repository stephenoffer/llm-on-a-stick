"""Every supported family's float32 reference matches Hugging Face transformers,
on check.py's tiny checkpoints, which transformers loads as its own."""

import json

import numpy as np
import pytest

from stickllm.check import FAMILIES, tiny_checkpoint
from stickllm.reference import ReferenceEngine
from stickllm.weights import fold_residual_scale, linear_weights, load_model

TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71, 9, 13, 3000]


def as_vision_language(out_dir):
    """Rewrite a tiny Gemma 3 checkpoint the way Gemma 3 4B ships: the text model's
    config under text_config and its weights under language_model.model."""
    from safetensors.numpy import load_file, save_file

    config = json.loads((out_dir / "config.json").read_text())
    (out_dir / "config.json").write_text(json.dumps({"model_type": "gemma3", "text_config": config}))
    path = out_dir / "model.safetensors"
    tensors = load_file(path)
    save_file({"language_model." + k: v for k, v in tensors.items()}, path)


@pytest.mark.parametrize("family", FAMILIES)
def test_reference_matches_hugging_face(family, tmp_path, model_dir):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tiny_checkpoint(family, tmp_path, model_dir)
    model, loading = getattr(transformers, FAMILIES[family][1]).from_pretrained(tmp_path, output_loading_info=True)
    assert not any(loading.values()), loading  # transformers expects exactly the tensors check.py writes
    model = model.float().eval()
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        want = model(torch.tensor([TOKENS])).logits[0].numpy()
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
    tiny_checkpoint(family, tmp_path, model_dir)
    config, weights = load_model(tmp_path)
    plain = ReferenceEngine(config, weights, max_len=32)
    linears = linear_weights(config, weights, np.float32)
    scaled = ReferenceEngine(fold_residual_scale(config, 64.0, linears), weights, max_len=32, linears=linears)
    for position, token in enumerate(TOKENS[:8]):
        want, got = plain.step(token, position), scaled.step(token, position)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * np.abs(want).max())
