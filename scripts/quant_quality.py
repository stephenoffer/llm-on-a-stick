"""What does quantizing the device's weights cost a model? Measured on the CPU.

    .venv/bin/python scripts/quant_quality.py [--model KEY] [--formats int8,int4g32,...]

Every transformer matmul gets quantized and dequantized exactly as the stick
would see it (the vocab projection stays float32: it runs on the host). Both
models are teacher-forced along the float32 model's greedy answer to each
calibration prompt, and the script reports how often the top token agrees, the
mean cosine between logits, and the mean KL divergence of the next-token
distribution. One float32 copy of the weights is held at a time, so a 3B model
needs about 15 GB.
"""

import argparse
import gc
import time

import numpy as np
from tokenizers import Tokenizer

from stickllm.calibrate import NEW_TOKENS, PROMPTS
from stickllm.chat import encode, template_for
from stickllm.cpu import CpuLlama
from stickllm.models import MODELS, download
from stickllm.quant import dequantize, parse_format, quantize
from stickllm.weights import linear_weights, load_model


def bits_per_weight(bits, group):
    return bits + (16 / group if group else 0)  # an FP16 scale per group


def run(engine, tokens):
    return np.stack([engine.step(t, i) for i, t in enumerate(tokens)])


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="llama3.2-1b")
    parser.add_argument("--formats", default="int8,int4g32,int4g64,int4g128")
    args = parser.parse_args()

    model_dir = download(args.model)
    config, weights = load_model(model_dir)
    tokenizer = Tokenizer.from_file(f"{model_dir}/tokenizer.json")
    template = template_for(tokenizer)
    reference = linear_weights(config, weights, np.float32)
    max_len = 256

    sequences, ref_logits = [], []
    for prompt in PROMPTS:
        cpu = CpuLlama(config, weights, max_len, reference)
        tokens = encode(tokenizer, template.format([("user", prompt)]))
        prompt_len = len(tokens)
        expected = [run(cpu, tokens)[-1]]
        for _ in range(NEW_TOKENS - 1):
            tokens.append(int(expected[-1].argmax()))
            expected.append(cpu.step(tokens[-1], len(tokens) - 1))
        sequences.append((tokens, prompt_len))
        ref_logits.append(np.stack(expected))  # predictions after the prompt and each answer token
    del reference, cpu
    gc.collect()
    print(f"{MODELS[args.model]['name']}: {len(PROMPTS)} chats, {sum(len(r) for r in ref_logits)} scored positions")
    print(f"{'format':>9} {'bits/w':>6} {'top-1':>7} {'cosine':>8} {'KL':>8}   quantize")

    for name in args.formats.split(","):
        bits, group = parse_format(name)
        quantized = linear_weights(config, weights, np.float32)
        start = time.perf_counter()
        for key, m in quantized.items():  # in place, so only one copy is alive
            if key != "lm_head":
                quantized[key] = dequantize(*quantize(m, bits, group or m.shape[1]))
        seconds = time.perf_counter() - start
        agree, cosines, kls = [], [], []
        for (tokens, prompt_len), expected in zip(sequences, ref_logits):
            got = run(CpuLlama(config, weights, max_len, quantized), tokens)[prompt_len - 1:]
            agree.append(got.argmax(-1) == expected.argmax(-1))
            cosines.append((got * expected).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(expected, axis=-1))
            p = log_softmax(expected.astype(np.float64))
            kls.append((np.exp(p) * (p - log_softmax(got.astype(np.float64)))).sum(-1))
        agree, cosines, kls = (np.concatenate(v) for v in (agree, cosines, kls))
        print(f"{name:>9} {bits_per_weight(bits, group):6.2f} {agree.mean():7.1%} {cosines.mean():8.5f} "
              f"{kls.mean():8.4f}   {seconds:.0f}s", flush=True)
        del quantized
        gc.collect()


if __name__ == "__main__":
    main()
