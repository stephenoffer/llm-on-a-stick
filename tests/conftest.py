import sys
from pathlib import Path

import pytest
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).parent))  # tests/families.py

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def model_dir():
    return snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


@pytest.fixture(scope="session")
def checkpoints(tmp_path_factory, model_dir):
    """{family: directory} of tests/families.py's tiny checkpoints, built once."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from families import FAMILIES, build

    root = tmp_path_factory.mktemp("families")
    return {family: build(family, root / family, model_dir) and root / family for family in FAMILIES}
