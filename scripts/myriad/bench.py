"""Decode and prompt speed on the Neural Compute Stick 2.

    .venv/bin/python scripts/myriad/bench.py [--contexts 64,128,256,512]
    .venv/bin/python scripts/myriad/bench.py --model llama3.2-1b --weights int4,int8 --blocks 1,8

Resident models (SmolLM2): each context is its own compiled graph, and the whole
KV cache crosses USB every step, so latency grows with the context.
Streamed models (Llama 3.2 1B): every pass uploads all the weights, so a pass
costs about the same for 1 token or a block; prompt tok/s shows what blocks buy.
"""

import argparse
import gc
import time

import numpy as np

from stickllm import backends
from stickllm.models import MODELS, download

STEPS = 64


def time_steps(engine, steps):
    times = []
    for position in range(steps):
        start = time.perf_counter()
        engine.step(100 + position, position)
        times.append(time.perf_counter() - start)
    return float(np.median(times[1:]))


def resident(model_dir, contexts):
    from stickllm.backends.openvino.resident import ResidentEngine

    print(f"{'context':>8} {'ms/token':>9} {'tok/s':>7} {'USB MB/token':>13} {'load s':>7} {'VPU °C':>7}")
    for context in contexts:
        stick = ResidentEngine(model_dir, max_len=context, log=lambda message: None)
        ms = 1000 * time_steps(stick, min(STEPS, context))
        print(f"{context:>8} {ms:>9.1f} {1000 / ms:>7.1f} {stick.link_bytes_per_pass / 1e6:>13.1f} "
              f"{stick.load_seconds:>7.1f} {stick.temperature():>7.1f}")
        del stick  # frees the device for the next graph; two copies of the weights don't fit
        gc.collect()


def streamed(model_dir, context, formats, blocks, qat=False):
    from stickllm.backends.openvino.streamed import StreamedEngine

    print(f"{'weights':>8} {'block':>6} {'s/token':>8} {'prompt tok/s':>13} {'USB MB/pass':>12} {'MB/s':>6} {'VPU °C':>7}")
    for weight_format in formats:
        for block in blocks:
            engine = StreamedEngine(model_dir, max_len=context, weight_format=weight_format, block=block,
                                   log=lambda message: None, qat=qat)
            decode = time_steps(engine, 4)
            start = time.perf_counter()
            engine.run(list(range(100, 100 + block)), 0)
            prompt = block / (time.perf_counter() - start)
            mb = engine.link_bytes_per_pass / 1e6
            print(f"{weight_format:>8} {block:>6} {decode:>8.2f} {prompt:>13.2f} {mb:>12.0f} {mb / decode:>6.0f} "
                  f"{engine.temperature():>7.1f}")
            del engine
            gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="smollm2-135m")
    parser.add_argument("--contexts", default="64,128,256,512", help="resident models")
    parser.add_argument("--context", type=int, default=256, help="streamed models")
    parser.add_argument("--weights", default="int4,int8", help="streamed models")
    parser.add_argument("--blocks", default="1,8", help="streamed models")
    args = parser.parse_args()
    model_dir = download(args.model)
    if backends.backends()["myriad"].mode(MODELS[args.model]["params"]) == "streamed":
        streamed(model_dir, args.context, args.weights.split(","), [int(b) for b in args.blocks.split(",")],
                 MODELS[args.model].get("qat", False))
    else:
        resident(model_dir, [int(c) for c in args.contexts.split(",")])


if __name__ == "__main__":
    main()
