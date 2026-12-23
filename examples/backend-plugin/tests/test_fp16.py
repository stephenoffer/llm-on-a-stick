"""The check `stickllm --check --device numpy-fp16` runs, as a test: the backend against
the float32 reference on a tiny checkpoint of every architecture stickllm supports."""

import pytest
from stickllm import check

from stickllm_fp16 import Fp16


@pytest.fixture(scope="session")
def tokenizers():
    return check.tokenizer_dir()  # SmolLM2's tokenizer, downloaded once (3 MB)


@pytest.mark.parametrize("family", check.FAMILIES)
def test_fp16_computes_what_the_reference_does(family, tmp_path, tokenizers):
    worst, problems = check.check_backend(Fp16(), check.tiny_checkpoint(family, tmp_path, tokenizers))
    assert not problems
