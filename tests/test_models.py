"""Every model in the registry loads, and every draft model speaks its target's tokens."""

import json
from pathlib import Path

import pytest
from huggingface_hub import snapshot_download

from stickllm.models import MODELS
from stickllm.weights import ModelConfig

SMALL_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
               "chat_template.jinja", "special_tokens_map.json"]


def small_files(key):
    return Path(snapshot_download(MODELS[key]["repo"], allow_patterns=SMALL_FILES))


@pytest.mark.parametrize("key", MODELS)
def test_config_is_supported(key):
    config = ModelConfig.from_json(small_files(key) / "config.json")
    config.check_context(256)  # the demo's default context
    assert config.heads % config.kv_heads == 0


def base_vocab(path):
    """The tokenizer's own vocabulary, without the tokens added on top of it."""
    data = json.loads((path / "tokenizer.json").read_text())
    added = {t["content"] for t in data.get("added_tokens", [])}
    return {token: i for token, i in data["model"]["vocab"].items() if token not in added}


@pytest.mark.parametrize("key", [k for k, m in MODELS.items() if m["draft"]])
def test_draft_shares_the_vocabulary(key):
    draft, target = base_vocab(small_files(MODELS[key]["draft"])), base_vocab(small_files(key))
    mismatched = [t for t, i in draft.items() if target.get(t) != i]
    assert not mismatched, f"{len(mismatched)} of {len(draft)} draft tokens differ, e.g. {mismatched[:5]}"
