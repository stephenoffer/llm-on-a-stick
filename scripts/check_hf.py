"""Check stickllm's float32 reference against Hugging Face transformers on a real checkpoint.

    .venv/bin/python scripts/check_hf.py --model qwen3-0.6b [--model gemma3-1b ...]

Both run the same chat prompt in float32; prints the largest logit difference
(relative to the largest logit) and how often the top token agrees.
"""

import argparse

import numpy as np

from stickllm.chat import encode, load_chat
from stickllm.reference import ReferenceEngine
from stickllm.models import MODELS, download
from stickllm.weights import load_model

PROMPT = "Explain in two sentences why the sky is blue."


def check(key):
    import torch
    import transformers

    model_dir = download(key)
    tokenizer, template = load_chat(model_dir)
    tokens = encode(tokenizer, template.format([("user", PROMPT)]))
    hf = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32,
                                                           attn_implementation="eager").eval()
    with torch.no_grad():
        want = hf(torch.tensor([tokens])).logits[0].numpy()
    del hf
    config, weights = load_model(model_dir)
    cpu = ReferenceEngine(config, weights, max_len=len(tokens))
    got = np.stack([cpu.step(t, p) for p, t in enumerate(tokens)])
    relative = np.abs(got - want).max() / np.abs(want).max()
    agree = (got.argmax(-1) == want.argmax(-1)).mean()
    print(f"{key:16s} {len(tokens):3d} positions  max |diff| {relative:.2e} of the largest logit  "
          f"top-1 agrees {agree:.1%}", flush=True)
    return relative, agree


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, action="append", required=True)
    for key in parser.parse_args().model:
        check(key)


if __name__ == "__main__":
    main()
