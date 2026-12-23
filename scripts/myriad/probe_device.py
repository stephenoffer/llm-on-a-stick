"""Measure what bounds a big model on the Neural Compute Stick 2.

    .venv/bin/python scripts/myriad/probe_device.py [usb] [convert] [matmul] [capacity]

With no arguments it runs all four. The capacity step loads ever larger blocks
and has hung the stick's firmware once; the engines' force reset recovers it.

1. USB upload bandwidth, from the time to ship inputs of growing size.
2. On-device u8 -> FP16 conversion throughput.
3. One Llama-3.2-1B-sized matmul ([1, 2048] x [2048, 16384], the fused gate/up
   projection) with weights resident in FP16, streamed in FP16, and streamed
   as u8 that the stick converts.
4. The largest block of resident FP16 weights the stick will load.
"""

import gc
import time

import numpy as np
import openvino.runtime as ov
from openvino.runtime import opset8 as op

core = ov.Core()
rng = np.random.default_rng(0)
RESET = {"MYRIAD_ENABLE_FORCE_RESET": "YES"}


def head(x, n=16):
    """A tiny output that depends on x, so the whole input must reach the device."""
    flat = op.reshape(x, op.constant(np.array([1, -1], np.int64)), False)
    return op.strided_slice(flat, op.constant(np.array([0, 0], np.int64)), op.constant(np.array([1, n], np.int64)),
                            op.constant(np.array([1, 1], np.int64)), [0, 0], [0, 0])


def timed(model, feed, repeats=5):
    compiled = core.compile_model(model, "MYRIAD", RESET)
    request = compiled.create_infer_request()
    request.infer(feed)
    start = time.perf_counter()
    for _ in range(repeats):
        request.infer(feed)
    seconds = (time.perf_counter() - start) / repeats
    del request, compiled
    gc.collect()
    return seconds


def usb_bandwidth():
    print("1. USB upload")
    sizes_mb = [1, 8, 32, 64]
    times = []
    for mb in sizes_mb:
        n = mb * 2**20 // 2
        x = op.parameter([n], np.float16, name="x")
        t = timed(ov.Model([head(x)], [x], "usb"), {"x": np.zeros(n, np.float16)})
        times.append(t)
        print(f"   {mb:3d} MB input: {t * 1000:7.1f} ms")
    slope = np.polyfit(np.array(sizes_mb, float), np.array(times), 1)[0]
    print(f"   => {1 / slope:.0f} MB/s marginal upload bandwidth")
    return 1 / slope


def convert_throughput():
    print("2. on-device u8 -> FP16 (+ subtract zero point)")
    n = 32 * 2**20
    x = op.parameter([n], np.uint8, name="x")
    plain = timed(ov.Model([head(op.convert(x, "f16"))], [x], "c0"), {"x": np.zeros(n, np.uint8)})
    shifted = op.subtract(op.convert(x, "f16"), op.constant(np.float16(128)))
    both = timed(ov.Model([head(shifted)], [x], "c1"), {"x": np.zeros(n, np.uint8)})
    print(f"   32M elements: convert {plain * 1000:.1f} ms, convert+subtract {both * 1000:.1f} ms (USB included)")


def matmul_paths():
    print("3. [1, 2048] x [2048, 16384] matmul")
    k, n = 2048, 16384
    w = (rng.standard_normal((n, k)) * 0.02).astype(np.float16)
    xv = rng.standard_normal((1, k)).astype(np.float16)

    x = op.parameter([1, k], np.float16, name="x")
    resident = timed(ov.Model([op.matmul(x, op.constant(w), False, True)], [x], "fc"), {"x": xv})
    print(f"   resident FP16 weights (hardware FC): {resident * 1000:7.1f} ms")

    x = op.parameter([1, k], np.float16, name="x")
    wp = op.parameter([n, k], np.float16, name="w")
    streamed = timed(ov.Model([op.matmul(x, wp, False, True)], [x, wp], "gemm"), {"x": xv, "w": w})
    print(f"   streamed FP16 weights (SHAVE GEMM):  {streamed * 1000:7.1f} ms")

    x = op.parameter([1, k], np.float16, name="x")
    wq = op.parameter([n, k], np.uint8, name="w")
    wf = op.subtract(op.convert(wq, "f16"), op.constant(np.float16(128)))
    feed = {"x": xv, "w": rng.integers(0, 256, (n, k), dtype=np.uint8)}
    int8 = timed(ov.Model([op.matmul(x, wf, False, True)], [x, wq], "q8"), feed)
    print(f"   streamed u8 weights + convert:       {int8 * 1000:7.1f} ms")


def resident_capacity():
    print("4. largest resident FP16 weight block")
    fits = 0
    for mb in (256, 320, 384, 416, 448, 480):
        rows = mb * 2**20 // 2 // 4096
        x = op.parameter([1, 4096], np.float16, name="x")
        w = op.constant(np.zeros((rows, 4096), np.float16))
        try:
            timed(ov.Model([op.matmul(x, w, False, True)], [x], f"cap{mb}"), {"x": np.zeros((1, 4096), np.float16)}, 1)
            fits = mb
            print(f"   {mb} MB: loads")
        except RuntimeError as e:
            print(f"   {mb} MB: fails ({str(e).strip().splitlines()[-1][:80]})")
            break
    return fits


if __name__ == "__main__":
    import sys

    steps = {"usb": usb_bandwidth, "convert": convert_throughput, "matmul": matmul_paths,
             "capacity": resident_capacity}
    print(core.get_property("MYRIAD", "FULL_DEVICE_NAME"), flush=True)
    for name in sys.argv[1:] or steps:
        steps[name]()
