"""The numpy reference must match Hugging Face transformers token for token."""

import numpy as np
import pytest

from stickllm.reference import ReferenceEngine
from stickllm.weights import load_model
from tokenizers import Tokenizer

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

PROMPT = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"


def test_matches_transformers(model_dir):
    config, weights = load_model(model_dir)
    ids = Tokenizer.from_file(f"{model_dir}/tokenizer.json").encode(PROMPT).ids
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    with torch.no_grad():
        expected = hf(torch.tensor([ids])).logits[0].numpy()
    cpu = ReferenceEngine(config, weights, max_len=64)
    got = np.stack([cpu.step(t, i) for i, t in enumerate(ids)])
    np.testing.assert_allclose(got, expected, atol=2e-3, rtol=1e-3)
    assert (got.argmax(-1) == expected.argmax(-1)).all()
