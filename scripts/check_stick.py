"""Run a model on the stick and check it against the float32 reference with the same weights.

    .venv/bin/python scripts/check_stick.py --model qwen3-0.6b [--weights int4] [--device MYRIAD]

The reference multiplies by the dequantized weights the stick receives, so what
is left is the device's FP16 arithmetic; the full float32 model then shows what
quantization costs on top. All three get a chat prompt, then the float32 model's
greedy continuation; prints logit cosines, top-1 agreement and seconds per pass.
"""

import argparse
import time

import numpy as np

from stickllm.chat import encode, load_chat
from stickllm.cpu import CpuLlama
from stickllm.models import MODELS, download, load_engine
from stickllm.weights import load_model

PROMPT = "Write a haiku about a tiny computer that lives inside a USB stick."


def reference_for(engine, model_dir, context):
    config, weights = load_model(model_dir)
    if not hasattr(engine, "layers"):  # resident: FP16 weights, the float32 reference as it is
        return CpuLlama(config, weights, context)
    return CpuLlama(engine.config, weights, context, engine.effective_linears())  # its residual scale too


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--weights", default="int4")
    parser.add_argument("--device", default="MYRIAD")
    parser.add_argument("--new-tokens", type=int, default=24)
    args = parser.parse_args()
    context, block = 256, 8
    model_dir = download(args.model)
    engine = load_engine(args.model, args.device, model_dir, context=context, weights=args.weights, block=block,
                         log=lambda m: print(m, flush=True))
    reference = reference_for(engine, model_dir, context)
    full = CpuLlama(*load_model(model_dir), context) if hasattr(engine, "layers") else reference
    tokenizer, template = load_chat(model_dir)
    tokens = encode(tokenizer, template.format([("user", PROMPT)]))
    block = getattr(engine, "block", 1)
    got, want, best, seconds = [], [], [], []
    for start in range(0, len(tokens), block):
        chunk = tokens[start:start + block]
        t = time.perf_counter()
        got.extend(engine.run(chunk, start, all_logits=True) if block > 1 else [engine.step(chunk[0], start)])
        seconds.append(time.perf_counter() - t)
        want.extend(reference.step(token, start + i) for i, token in enumerate(chunk))
        if full is not reference:
            best.extend(full.step(token, start + i) for i, token in enumerate(chunk))
    for position in range(len(tokens), len(tokens) + args.new_tokens):
        token = int((best or want)[-1].argmax())
        tokens.append(token)
        t = time.perf_counter()
        got.append(engine.step(token, position))
        seconds.append(time.perf_counter() - t)
        want.append(reference.step(token, position))
        if full is not reference:
            best.append(full.step(token, position))
    cosines = [float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, want)]
    agree = np.mean([g.argmax() == w.argmax() for g, w in zip(got, want)])
    print(f"{args.model} {args.weights if block > 1 else 'FP16'} on {args.device}: against the same weights, "
          f"worst cosine {min(cosines):.5f} at position {int(np.argmin(cosines))}, top-1 agrees {agree:.1%}; "
          f"{np.median(seconds):.2f} s per pass", flush=True)
    if best:
        cosines = [float(g @ w / np.linalg.norm(g) / np.linalg.norm(w)) for g, w in zip(got, best)]
        agree = np.mean([g.argmax() == w.argmax() for g, w in zip(got, best)])
        print(f"  against the float32 model: mean cosine {np.mean(cosines):.4f}, worst {min(cosines):.4f}, "
              f"top-1 agrees {agree:.1%}", flush=True)
    print(f"  float32 model's reply: {tokenizer.decode(tokens[-args.new_tokens:])!r}", flush=True)


if __name__ == "__main__":
    main()
