"""Each chat template must render exactly what the model's own Jinja template does."""

import pytest
from huggingface_hub import snapshot_download

from stickllm.chat import CHATML, LLAMA3

transformers = pytest.importorskip("transformers")

TURNS = [("user", "What is the capital of France?"), ("assistant", "Paris."), ("user", "And of Spain?")]


@pytest.mark.parametrize("repo, template", [
    ("HuggingFaceTB/SmolLM2-135M-Instruct", CHATML),
    ("unsloth/Llama-3.2-1B-Instruct", LLAMA3),
])
def test_matches_hugging_face_template(repo, template):
    path = snapshot_download(repo, allow_patterns=["tokenizer*", "special_tokens_map.json"])
    hf = transformers.AutoTokenizer.from_pretrained(path)
    messages = [{"role": "system", "content": template.system}]
    messages += [{"role": role, "content": text} for role, text in TURNS]
    expected = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert template.format(TURNS) == expected
