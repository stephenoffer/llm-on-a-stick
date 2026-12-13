# LLM on a Stick

A chatbot running on a 2018 **Intel Neural Compute Stick 2**: SmolLM2-135M-Instruct
runs all 30 transformer layers and the vocabulary projection on the stick's Movidius
Myriad X VPU, in FP16. The host is an Apple Silicon Mac, a platform Intel never shipped
NCS2 support for.

The chat streams tokens with a live telemetry strip: the VPU die temperature (read from
the stick's own sensor), decode speed, per-token latency, context fill, and the bytes
that cross USB on each step.

It can also run models far too big for the stick's 512 MB by streaming their quantized
weights over USB one layer at a time (see [Bigger models](#bigger-models-streaming-quantized-weights)):
**Llama 3.2 1B Instruct**, the smallest model on the LMArena text leaderboard, and
**Granite 4.2 3B**, the best-ranked model there with 3B parameters or fewer.

`stickllm-demo` opens a window to switch between the three models and watch the hardware
while they chat (see [The pop-up demo](#the-pop-up-demo)).

## What it took

Intel dropped the MYRIAD plugin after OpenVINO 2022.3 and never built it for macOS
arm64. The stick also has no dynamic shapes and keeps no state between inferences, and
it computes only in FP16. A straight port of the model runs, but every answer comes out
as garbage. Five things had to change.

1. **Build the runtime.** `scripts/build_openvino.sh` builds OpenVINO 2022.3.2 (the
   last release with MYRIAD) natively for arm64 macOS. The plugin, the XLink USB stack
   and the Python bindings all build with stock sources against Homebrew's libusb; the
   only build fix is telling CMake 4 to accept the 2022-era submodules. The stick's
   firmware still downloads from Intel's storage and matches the pinned SHA-256.

2. **A static decode graph with the KV cache on the host.** `stickllm/graph.py` builds
   one decode step directly with the OpenVINO opset API. The inputs are one token's
   embedding, the RoPE rows, an attention mask and the whole KV cache (fixed at 256
   slots). The outputs are the logits and that token's new K/V rows. The host keeps the
   cache in FP16 numpy arrays that are bound to the infer request as shared memory, so
   a step writes a few rows in place and calls `infer()`. RMSNorm gains and the
   attention scale are folded into the weights, Q/K/V and gate/up are fused into single
   matmuls, and RoPE's rotate-half is a constant 64x64 matmul. The stick runs MatMul,
   MVN, Softmax, Sigmoid and reshapes, nothing else.

3. **RMSNorm that survives the attention sink.** The first token of every chat
   (`<|im_start|>`) is an attention sink: after layer 11 its residual stream reaches
   about 26,000. Squaring that inside RMSNorm gives about 7e8, far past FP16's 65,504.
   Dividing by `max|x|` first doesn't help either: the plugin rewrites `x / m` as
   `x * (1/m)`, `1/26000` is an FP16 subnormal, and the VPU flushes subnormals to zero.
   The fix is the Myriad's MVN kernel, which accumulates safely, applied to `[x, -x]`.
   The mean of that is exactly zero, so MVN computes `x / sqrt(mean(x²) + eps)`, which
   is RMSNorm.

4. **Matmuls that saturate.** The plugin's `weights_analysis` pass scales every
   hardware matmul's FP16 weights by `2^shift`, picked from the weights alone, and
   divides the output back down afterwards. On the sink token, layer 11's
   down-projection really outputs 25,936; scaled by 8 that saturates at 65,504 and
   comes back as `65504 / 8 = 8188`. `stickllm/calibrate.py` reproduces the plugin's
   shift formula, measures every matmul's output range with a float32 reference over a
   few chats, and moves the layers that would overflow (3 of 121) to the SHAVE vector
   cores through `MYRIAD_HW_BLACK_LIST`. The other 118 stay on the hardware engine.

5. **A dead reset option.** If a process dies while holding the stick, the stick stays
   booted and every later open fails. OpenVINO 2022.3 registers
   `MYRIAD_ENABLE_FORCE_RESET` but never passes it on: the executor is always built
   with `false`. `patches/0001-myriad-honor-force-reset.patch` wires it through, and the
   engine always sets it.

## Results

Measured on an M3 Pro, with the stick on a USB 3 hub.

- **Speed:** about 80 ms per token (12 tokens/s) with a 64-slot cache. Compiling the
  graph for the stick took 9 s.
- **Accuracy:** before the fixes, the stick's logits had a cosine similarity of 0.83
  with the float32 reference on the very first token and were unrelated by the second
  (cosine down to -0.68). With both fixes, the first token's logits match at
  cosine 0.99997 and the new K/V rows at 0.9996.
- **Temperature:** the VPU die ran at 28-32 °C.

Still to measure: a whole conversation compared position by position
(`tests/test_stick.py`), and speed at 128-512 slots (`scripts/bench.py`). The stick's
firmware hung during development and needs a replug before those can run.

## Bigger models: streaming quantized weights

The stick has 512 MB of DRAM, shared by the firmware, working buffers and weights.
SmolLM2-135M's 270 MB of FP16 weights fit; a model twice that size cannot. Nothing that
small is on [LMArena's text leaderboard](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset)
(2026-11-22 snapshot, 427 models): the smallest ranked model is Llama 3.2 1B Instruct
(rating 1054.6, rank 400), and the best-ranked with 3B parameters or fewer is IBM's
Granite 4.2 3B (1292.6, rank 264). The two small models just above it, Gemma 3n E4B
(1305.7) and Granite 4.2 8B (1318.5), hold 8B parameters each. Llama 3.2 1B's
transformer alone is 2 GB in FP16; Granite 4.2 3B's is 6.3 GB.

Things I tried or checked:

- **int8 constants in the blob don't save memory.** The plugin constant-folds a
  `Convert` from u8 back to FP16 at compile time (an 8.4 MB FP16 layer and its u8
  version both compile to 8.4 MB blobs). Marking the `Convert` as not foldable makes
  the plugin's legacy constant pass fail instead. Keeping weights small on the device
  would take deeper plugin surgery.
- **A custom SHAVE kernel** (a fused int4 matrix-vector product) would be fastest, but
  the plugin's OpenCL compiler for the SHAVE cores (`movi-cltools`) is no longer on
  Intel's dependency server.
- **Streaming works with stock ops.** `stickllm/stream.py` compiles *one* transformer
  layer with its weights as inputs, about 40 KB of blob, and runs it once per layer.
  Each call uploads that layer's packed weights and KV cache. The SHAVE cores unpack
  int4 exactly in FP16 (`high = floor(v/16 - 8)`, `low = v - 136 - 16·high`), multiply
  each group of 32 inputs, scale and sum the groups. The embedding lookup and the vocab
  projection stay on the host. A call carries a block of up to 8 tokens, so a prompt
  costs one weight upload per 8 tokens instead of per token.

Two FP16 traps showed up while checking the graph against the float32 reference:
scaling int8 rows *after* the matmul overflows (the unscaled sums reach 128·Σ|x|), and
the CPU plugin's default f16 mode accumulates long dot products in FP16 (1.4% error on
a 1536-wide matmul). The int8 path rebuilds real FP16 weights before multiplying, the
int4 partial sums are kept below Σ|x| per group, and graph checks on the CPU plugin run
in f32.

What the formats cost Llama 3.2 1B, measured with `scripts/quant_quality.py`. It
teacher-forces the float32 model's own answers to 4 chats (192 scored positions):

| weights | bits/weight | MB uploaded per pass | top-1 agreement | logit cosine | KL |
|---|---|---|---|---|---|
| int8, per channel | 8.0 | 974 | 98.4% | 0.9988 | 0.0019 |
| int4, groups of 32 | 4.5 | 547 | 89.1% | 0.9400 | 0.153 |
| int4, groups of 128 | 4.1 | 502 | 88.5% | 0.8914 | 0.211 |

The same measurement for Granite 4.2 3B:

| weights | bits/weight | MB uploaded per pass | top-1 agreement | logit cosine | KL |
|---|---|---|---|---|---|
| int8, per channel | 8.0 | 3,148 | 97.9% | 0.9981 | 0.0083 |
| int4, groups of 32 | 4.5 | 1,769 | 79.2% | 0.9384 | 0.429 |

int4 costs Granite more than it costs Llama: its top token changes at one position in
five. int8 keeps it close to the original at almost twice the upload.

Checked so far without the stick (it hung, see Troubleshooting):

- The layer graph compiles for the Myriad X in both formats, at 1 and 8 tokens per block.
  `patches/0002-myriad-compile-only.patch` adds `MYRIAD_COMPILE_ONLY=1`, which compiles
  and exports a blob without opening a device.
- The same engine code on OpenVINO 2026.5's CPU plugin matches the float32 reference with
  the same dequantized weights at cosine 0.99999 per position, with the same top token
  every time, in both formats (`tests/test_stream.py`).
- Driven through the chat loop there, int4 Llama 3.2 1B and int4 Granite 4.2 3B both
  answer "What is the capital of France?" with "The capital of France is Paris."
- The numpy reference for Granite (its embedding, attention, residual and logit
  multipliers folded into the weights) matches Hugging Face transformers on a 30-token
  chat: largest logit difference 2.1e-4, same top token at every position.

Not measured yet: speed on the stick. Each token moves 547 MB (Llama, int4) or 1,769 MB
(Granite, int4) over USB, so USB throughput will set the pace; `scripts/probe_device.py` measures it, along with the
cost of unpacking on the SHAVE cores and how much resident memory is free.

## The pop-up demo

```bash
.venv/bin/stickllm-demo
```

![Granite 4.2 3B in the demo, running the stick's streamed graph on the OpenVINO CPU plugin](docs/demo-granite-cpu-plugin.png)

*Granite 4.2 3B answering through the stick's int4 layer graph. The stick was hung when
this was taken, so the graph ran on OpenVINO 2026.5's CPU plugin; the speeds are the
Mac's, not the stick's.*

Pick a model and where to run it, then chat:

- **Models**: SmolLM2 135M (resident FP16), Llama 3.2 1B and Granite 4.2 3B (streamed,
  int4 or int8), with their LMArena ratings.
- **Devices**: the stick, the OpenVINO CPU plugin if the installed OpenVINO has one (it
  runs the stick's exact graph, as a check), or the float32 numpy reference. Rescan
  finds a stick plugged in after the window opened.
- **Speed**: decode and prompt tokens per second, and a latency chart per token.
- **Hardware**: VPU die temperature from the stick's sensor, the share of each pass the
  device spends executing (from OpenVINO's per-stage counters, with the device-side USB
  receive time broken out), the payload rate, host CPU and memory, and context fill.
- **Where each pass goes**: device time per stage type, plus the time spent outside the
  device's stages (host work and the USB link).
- **Layer pipeline**: for streamed models, a cell per layer that lights up as each layer
  finishes, shaded by how long it took.

The window is a Chrome app window if Chrome is installed, else a browser tab. The server
listens on 127.0.0.1 only. It opens the window on a one-time link that sets an HttpOnly,
SameSite=Strict session cookie; every other request needs that cookie and a 127.0.0.1
`Host`, and POSTs need a same-origin `Origin`, so other web pages can't drive the stick.
Quitting (the button or Ctrl-C) waits for the pass in flight, because killing a process
mid-inference can hang the stick.

## Quick start

You need an NCS2, Homebrew, and [uv](https://docs.astral.sh/uv/).

```bash
brew install cmake ninja pkg-config libusb
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
scripts/setup.sh            # venv + deps, then builds OpenVINO 2022.3.2 (about 5 min on an M3 Pro)
.venv/bin/stickllm          # chat
```

The first run calibrates (about 10 s on the CPU) and compiles the graph for the stick
(about 10 s). The compiled blob is cached under `blobs/`, so later starts take a few
seconds, most of them spent loading 270 MB of weights over USB.

```
stickllm --prompt "Write a haiku about USB sticks"   # one answer, then exit
stickllm --cpu                                       # same chat on the float32 numpy reference
stickllm --save-svg docs/demo.svg                    # record the session as an SVG
stickllm --model llama3.2-1b                         # Llama 3.2 1B, int4 weights streamed per layer
stickllm --model llama3.2-1b --weights int8          # twice the USB traffic, near-lossless
stickllm --model granite4.2-3b                       # Granite 4.2 3B: 1.8 GB per pass in int4
stickllm-demo                                        # the pop-up window
```

## Layout

| path | what it does |
|---|---|
| `stickllm/weights.py` | safetensors reader with bf16 → fp32 by hand (no torch), config, weight folding, RoPE (incl. Llama 3 scaling) |
| `stickllm/cpu.py` | float32 numpy decode step on the folded weights: the reference, and `--cpu` |
| `stickllm/graph.py` | the FP16 static decode graph for the Myriad X |
| `stickllm/quant.py` | int8/int4 quantization with a clipping search, exact int4 packing |
| `stickllm/stream.py` | the streamed engine: one layer graph, weights as inputs, blocks of tokens |
| `stickllm/calibrate.py` | the plugin's weight-shift formula and the overflow check |
| `stickllm/stick.py` | compiles or loads the blob, owns the KV cache, runs a step |
| `stickllm/chat.py` | chat templates (ChatML, Llama 3, Granite 4), sampling, multi-turn cache reuse |
| `stickllm/models.py` | the model list (with LMArena ratings) and `load_engine` |
| `stickllm/__main__.py` | the terminal demo |
| `stickllm/demo.py`, `demo.html` | the pop-up demo: local server and page |
| `scripts/build_openvino.sh` | clone, patch and build OpenVINO 2022.3.2 with MYRIAD |
| `scripts/quant_quality.py` | what each weight format costs a model, on the CPU |
| `scripts/probe_device.py` | USB bandwidth, SHAVE unpack cost and free memory on the stick |
| `scripts/bench.py` | decode and prompt speed, resident or streamed |
| `patches/` | the force-reset fix, and compile-only mode |

## Tests

```bash
.venv/bin/python -m pytest
```

- `test_cpu_reference.py`: the numpy reference matches Hugging Face transformers on
  every logit (atol 2e-3).
- `test_calibrate.py`: the shift formula matches `weights_analysis.cpp`.
- `test_chat.py`: cache reuse between turns, dropping old turns when the context fills,
  and feeding prompts to block engines in chunks.
- `test_templates.py`: each chat template renders exactly like the model's own Jinja one.
- `test_quant.py`: int4 packing round-trips through the device's FP16 arithmetic.
- `test_stream.py`: the streamed engine tracks the reference on any OpenVINO device
  present (the stick, or a recent OpenVINO's CPU plugin).
- `test_stick.py`: the resident engine's logits track the reference at every position,
  on the stick or a recent OpenVINO's CPU plugin.
- `test_demo.py`: the demo server refuses requests without the session cookie, from
  another `Host` or another `Origin`, and rejects bad input; a chat turn streams through
  it on the numpy reference.

## Troubleshooting

- **The stick stops responding after a crash.** Don't kill a process while the stick is
  mid-inference: the firmware can hang so hard that neither XLink nor a USB reset
  reaches it (I tried both). Unplug the stick and plug it back in.
- **Only one process can use the stick at a time.**
- **Linux or a Raspberry Pi** should work with the same build script plus Intel's udev
  rules, since 2022.3 supports MYRIAD there. I've only tested macOS 14 on an M3 Pro.

## Limitations

- The context is fixed when the graph compiles (`--context`, default 256 tokens). The
  whole KV cache crosses USB on every step, so a longer context costs latency on every
  token, not just memory. When a chat outgrows it, the oldest turns are dropped.
- On the resident engine the prompt runs one token per step. A second graph that batches the prompt would need
  its own copy of the weights, and two copies don't fit in the stick's 512 MB.
- SmolLM2-135M is small. It is fluent and often wrong.
