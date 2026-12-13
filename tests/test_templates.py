"""Each model's chat template renders exactly what transformers' apply_chat_template does."""

import pytest
from huggingface_hub import snapshot_download

from stickllm.chat import encode, load_chat

transformers = pytest.importorskip("transformers")
from jinja2.exceptions import TemplateError  # noqa: E402

TURNS = [("user", "What is the capital of France?"), ("assistant", "Paris."), ("user", "And of Spain?")]
REPOS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM3-3B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "unsloth/Llama-3.2-1B-Instruct", "ibm-granite/granite-4.2-3b", "ibm-granite/granite-4.0-350m",
    "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B-Instruct-2507",
    "unsloth/gemma-3-1b-it", "unsloth/gemma-2-2b-it", "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct", "microsoft/Phi-4-mini-instruct",
]


def tokenizer_files(repo):
    return snapshot_download(repo, allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template.*",
                                                   "generation_config.json", "vocab.json", "merges.txt"])


@pytest.mark.parametrize("repo", REPOS)
@pytest.mark.parametrize("system", [None, "You are terse."])
def test_matches_hugging_face(repo, system):
    path = tokenizer_files(repo)
    tokenizer, template = load_chat(path)
    hf = transformers.AutoTokenizer.from_pretrained(path)
    messages = [{"role": role, "content": text} for role, text in TURNS]
    if system is not None:
        try:
            expected = hf.apply_chat_template([{"role": "system", "content": system}] + messages, tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        except TemplateError:  # Gemma 2 takes no system turn: it goes atop the first user turn
            messages[0]["content"] = f"{system}\n\n{messages[0]['content']}"
            expected = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        expected = hf.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert template.format(TURNS, system) == expected
    assert encode(tokenizer, expected) == hf(expected, add_special_tokens=False)["input_ids"]


@pytest.mark.parametrize("repo", REPOS)
def test_end_of_turn_closes_assistant_turns(repo):
    tokenizer, template = load_chat(tokenizer_files(repo))
    closing = template.render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}], False)
    assert template.end_of_turn in template.end_ids
    assert tokenizer.decode([template.end_of_turn], skip_special_tokens=False) in closing.split("Yo", 1)[1]
