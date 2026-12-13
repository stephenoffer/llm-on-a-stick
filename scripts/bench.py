"""Decode latency on the Neural Compute Stick 2 at several context sizes.

    .venv/bin/python scripts/bench.py [CONTEXT ...]     default: 64 128 256 512

Each context is its own compiled graph (first run compiles and caches it). The
whole KV cache crosses USB every step, so latency grows with the context even
while the conversation is short.
"""

import gc
import sys
import time

import numpy as np
from huggingface_hub import snapshot_download

from stickllm.__main__ import MODEL_ID
from stickllm.stick import StickLlama

STEPS = 64


def main():
    contexts = [int(a) for a in sys.argv[1:]] or [64, 128, 256, 512]
    model_dir = snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"])
    print(f"{'context':>8} {'ms/token':>9} {'tok/s':>7} {'USB MB/token':>13} {'load s':>7} {'VPU °C':>7}")
    for context in contexts:
        stick = StickLlama(model_dir, max_len=context, log=lambda message: None)
        times = []
        for position in range(min(STEPS, context)):
            start = time.perf_counter()
            stick.step(100 + position, position)
            times.append(time.perf_counter() - start)
        ms = 1000 * float(np.median(times[1:]))
        print(f"{context:>8} {ms:>9.1f} {1000 / ms:>7.1f} {stick.usb_bytes_per_step / 1e6:>13.1f} "
              f"{stick.load_seconds:>7.1f} {stick.temperature():>7.1f}")
        del stick  # frees the device for the next graph; two copies of the weights don't fit
        gc.collect()


if __name__ == "__main__":
    main()
