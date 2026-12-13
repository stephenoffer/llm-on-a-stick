import pytest
from huggingface_hub import snapshot_download

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="session")
def model_dir():
    return snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"])


import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # tests/families.py
