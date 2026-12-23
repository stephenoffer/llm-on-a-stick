import pytest
from huggingface_hub import snapshot_download

from stickllm import check

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def model_dir():
    return snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


@pytest.fixture(scope="session")
def checkpoints(tmp_path_factory):
    """{family: directory} of check.py's tiny checkpoints, written once."""
    root, tokenizers = tmp_path_factory.mktemp("families"), check.tokenizer_dir()
    return {family: check.tiny_checkpoint(family, root / family, tokenizers) for family in check.FAMILIES}
