# LLM on a Stick

Popular small language models running on a 2018 **Intel Neural Compute Stick 2**, from an
Apple Silicon Mac, a platform Intel never shipped NCS2 support for. The stick's Movidius
Myriad X VPU computes only in FP16 and holds 512 MB.

- **23 models from 8 families**: SmolLM2, SmolLM3, Gemma 2 and 3, Qwen2.5, Qwen3,
  Llama 3.2, TinyLlama, Phi-3, 3.5 and 4 mini, and Granite 4.0 and 4.2. SmolLM2-135M fits
  on the stick whole, in FP16. The rest stream int4 or int8 weights over USB one layer at
  a time, up to Granite 4.2 3B and Gemma 3 4B, the two best-ranked models of 4B
  parameters or fewer on LMArena's text leaderboard.
- **Speculative decoding** fills the spare token slots of each pass with guesses, from
  text already in the chat or from a smaller sibling model, and keeps the output
  distribution exactly the model's own.
- **`stickllm-demo`** opens a window to switch models and watch the hardware: per-pass
  timing split by device stage and USB, a strip that lights each layer as its weights
  stream through, guesses kept and missed, and the VPU's die temperature.

![Gemma 3 1B on the stick in the demo, guessing ahead from the conversation](docs/demo.png)

## What it took

Intel dropped the MYRIAD plugin after OpenVINO 2022.3 and never built it for macOS
arm64. The stick has no dynamic shapes, keeps no state between inferences, and computes
only in FP16. A straight port of a model runs, but every answer comes out as garbage.

1. **Build the runtime.** `scripts/build_openvino.sh` builds OpenVINO 2022.3.2 (the
   last release with MYRIAD) natively for arm64 macOS. The plugin, the XLink USB stack
   and the Python bindings all build from stock sources against Homebrew's libusb; the
   only build fix is telling CMake 4 to accept the 2022-era submodules. The stick's
   firmware still downloads from Intel's storage and matches the pinned SHA-256.

2. **A static decode graph with the KV cache on the host.** `stickllm/graph.py` builds
   the transformer directly with the OpenVINO opset API. The host keeps the KV cache in
   FP16 numpy arrays bound to the infer request as shared memory, so a step writes a few
   rows in place and calls `infer()`. RMSNorm gains and the attention scale are folded
   into the weights, Q/K/V and gate/up are fused into single matmuls, and RoPE's
   rotate-half is a constant matmul. The stick runs MatMul, MVN, Softmax, Sigmoid and
   reshapes, nothing else.

3. **RMSNorm that survives the attention sink.** The first token of every chat is an
   attention sink: in SmolLM2 its residual stream reaches about 26,000. Squaring that
   inside RMSNorm gives about 7e8, far past FP16's 65,504, and dividing by `max|x|` first
   doesn't help: the plugin rewrites `x / m` as `x * (1/m)`, `1/26000` is an FP16
   subnormal, and the VPU flushes subnormals to zero. The Myriad's MVN kernel
   accumulates safely, and applied to `[x, -x]` (whose mean is exactly zero) it computes
   `x / sqrt(mean(x²) + eps)`, which is RMSNorm.

4. **Matmuls that saturate.** The plugin scales every hardware matmul's FP16 weights by
   `2^shift`, picked from the weights alone, and divides the output back afterwards. On
   the sink token, SmolLM2's layer-11 down projection really outputs 25,936; scaled by 8
   it saturates and comes back as 8188. `stickllm/calibrate.py` reproduces the plugin's
   shift formula, measures every matmul's output range on a float32 reference over a few
   chats, and moves the matmuls that would overflow to the SHAVE vector cores through
   `MYRIAD_HW_BLACK_LIST`.

5. **A dead reset option.** If a process dies while holding the stick, the stick stays
   booted and every later open fails. OpenVINO 2022.3 registers
   `MYRIAD_ENABLE_FORCE_RESET` but never passes it on.
   `patches/0001-myriad-honor-force-reset.patch` wires it through.

6. **The compute engine loses precision on small inputs.** The Myriad's hardware matmul
   engine gets worse as its inputs shrink: SmolLM2's layer-1 down projection is off by
   0.7% at input RMS 4 and by 49% at RMS 0.1, against 0.02% on the SHAVE cores. A
   transformer's matmul inputs are small (SiLU(gate)·up, attention averages, normalized
   rows), so the o, gate_up and down projections run on SHAVE. A whole chat then tracks
   the float32 reference at cosine 0.9998 instead of 0.95, at 140 ms per token instead
   of 101.

7. **Subnormal flushes in quantized matmuls.** Query rows carry the 1/√d attention
   scale, so their int8 scales fell to 3e-5 and the flush zeroed whole rows. Each
   streamed matmul's scales are stored times `2^k` and its output multiplied by `2^-k`
   (exact), with k the largest that keeps its calibrated output range, with 4x headroom,
   inside FP16. That took the streamed engine from cosine 0.67 to 0.9999 against the
   reference.

8. **A residual stream past FP16.** Gemma 3 270M's residual stream reaches 103,000, so
   the stick produced NaN from the first layer. The engines carry the stream divided by
   a power of two (8 for that model) and divide every norm's epsilon that reads it by
   the square of that, which makes the division exact: RMSNorm(x/s) with eps/s² equals
   RMSNorm(x) with eps.

## Every popular small model

`stickllm/weights.py` reads each family's config into one `ModelConfig`. The engines,
the numpy reference and the chat loop work from that:

| family | what differs from a Llama layer |
|---|---|
| Llama 3.2, TinyLlama, SmolLM2 | nothing (Llama 3 RoPE scaling for Llama 3.2) |
| SmolLM3 | no RoPE on every fourth layer |
| Granite 4.0 and 4.2 | four multipliers, folded into the weights; Granite 4.0's attention-only checkpoints keep their MLP under other names |
| Qwen2.5 | biases on Q, K and V |
| Qwen3 | RMSNorm on every query and key head |
| Phi-3, 3.5 and 4 mini | fused QKV and gate/up weights; LongRoPE (3.5 and 4); RoPE on part of each head (4) |
| Gemma 2 | (1+w) norms, norms after attention and the MLP, GELU, scaled embeddings, soft-capped scores and logits |
| Gemma 3 | Gemma 2's traits plus query/key norms, local layers with their own RoPE, a 512-token window, and the vision-language checkpoint's layout for 4B |

Query/key norm gains are folded into the RoPE tables on the host, since
rope(g·x) = x·(g·cos) + rotate_half(x)·(g'·sin) with g' the gain's halves swapped.
Chat formatting uses each model's own Jinja template in a sandbox, as transformers
does.

How the families are checked:

- `tests/families.py` builds a tiny random checkpoint for each family with transformers.
  The numpy reference matches transformers' float32 logits on all 10 (relative error
  under 2e-4). Breaking any one trait (a soft-cap, local RoPE, LongRoPE, NoPE layers,
  query/key norms, a multiplier) makes its test fail.
- The streamed and resident engines track the reference with the same weights on those
  checkpoints at cosine above 0.999, on the stick and on the CPU plugin.
- Real checkpoints against transformers (`scripts/check_hf.py`): Qwen2.5 0.5B, Gemma 3
  270M, Granite 4.0 350M and Qwen3 0.6B, largest relative logit difference 1.3e-5 or
  less, same top token at every position.
- Chat templates render exactly like `apply_chat_template` for 14 models, with and
  without a system prompt.
- Real models on the stick (`scripts/check_stick.py`, int4, a chat prompt plus 24 new
  tokens). "Same weights" compares against the float32 reference using the dequantized
  weights the stick receives, so the gap is the stick's FP16 arithmetic. "Float32
  model" compares against the original, so it adds what quantization costs:

| model | same weights: worst cosine, top-1 | float32 model: top-1 | seconds per pass |
|---|---|---|---|
| Qwen2.5 0.5B | 0.998, 98.5% | | 2.24 |
| Granite 4.0 350M | 0.9999, 100% | | 1.65 |
| Qwen3 0.6B | 0.9999, 98.0% | | 2.89 |
| Gemma 3 270M (QAT) | 0.948, 89.6% | 70.8% | 0.75 |
| Gemma 3 1B (QAT) | 0.995, 97.9% | 75.0% (mean cosine 0.983) | 4.21 |

## Bigger models: streaming quantized weights

SmolLM2-135M's 270 MB of FP16 weights fit in the stick's 512 MB; a model twice that size
cannot. Things I tried:

- **int8 constants in the blob don't save memory.** The plugin constant-folds a
  `Convert` from u8 back to FP16 at compile time. Marking it not foldable makes the
  plugin's legacy constant pass fail instead.
- **A custom SHAVE kernel** (a fused int4 matrix-vector product) would be fastest, but
  the plugin's OpenCL compiler for the SHAVE cores is no longer on Intel's dependency
  server.
- **Streaming works with stock ops.** `stickllm/stream.py` compiles *one* transformer
  layer with its weights as inputs and runs it once per layer. Each call uploads that
  layer's packed weights and its slice of the KV cache. The SHAVE cores unpack int4
  exactly in FP16 (`high = floor(v/16 - 8)`, `low = v - 136 - 16·high`), multiply each
  group of 32 inputs, scale and sum the groups. The embedding lookup and the vocab
  projection stay on the host. A call carries a block of up to 8 tokens for the same
  upload, which prompts and speculative decoding use.

On the stick, an int4 Llama 3.2 1B pass moves 547 MB and takes 5.6 s, the same for 1
token or 8. USB carries 263 MB/s, about 2.1 s of it; the device's own stages take
3.5 s, and unpacking int4 (Floor, Power, Convert: 2.3 s) costs more than the matmuls
(0.6 s). OpenVINO's `<Receive-Tensor>` timers overlap (they add up to 10 s of a 5.6 s
pass), so the profile leaves them out. int8 doubles the upload, and int8 Llama 3.2 1B
doesn't compile for the stick at all, so int4 is the default.

### Quantization that suits LLMs

- **Quantization-aware trained checkpoints.** Gemma 3 at plain int4 falls apart: its top
  token matched the float32 model at 0% of positions for both 270M and 1B. Google's QAT
  Gemma 3 checkpoints are trained for llama.cpp's Q4_0 format, so the Gemma 3 entries
  load those (open copies on Hugging Face) and quantize their raw weights on exactly
  that grid. Gemma 3 1B then agrees with its float32 model on 83% of positions on the
  host and 75% on the stick.
- **Norm gains split per matmul.** Folding an RMSNorm gain into the next matmul is free
  at full precision, but a spiky gain (Gemma's reach 50) sets the quantization step for
  its whole group of 32 inputs. `quant.split_gain` tries folding all, half or none of the
  gain into each norm-fed matmul, and keeps whichever has the least output error
  weighted by calibration activations. The rest becomes a per-channel scale on the
  matmul's input, which replaces a scalar multiply the int4 path already did.
- **Clipping search and refit.** At int4 each group tries 13 clipping levels and refits
  its scale by least squares.

What the formats cost, from `scripts/quant_quality.py` (the float32 model's own answers
to 4 chats, 192 scored positions; measured before the gain split):

| model | weights | MB per pass | top-1 agreement | logit cosine | KL |
|---|---|---|---|---|---|
| Llama 3.2 1B | int8, per channel | 974 | 98.4% | 0.9988 | 0.0019 |
| Llama 3.2 1B | int4, groups of 32 | 547 | 89.1% | 0.9400 | 0.153 |
| Granite 4.2 3B | int8, per channel | 3,148 | 97.9% | 0.9981 | 0.0083 |
| Granite 4.2 3B | int4, groups of 32 | 1,769 | 79.2% | 0.9384 | 0.429 |

## Speculative decoding

A streamed pass costs the same for 1 token or 8, because the weight upload dominates.
`stickllm/speculate.py` fills the other 7 slots with guesses, and one pass checks them
all:

- **Prompt lookup** finds the last few tokens earlier in the conversation and guesses
  what followed them. It costs nothing and does well when replies quote the prompt.
- **A draft model** runs a small sibling with the same vocabulary on the host CPU (for
  example SmolLM2 135M for SmolLM2 1.7B, or Gemma 3 270M for Gemma 3 1B and 4B).

Guesses are accepted by speculative sampling, so a reply has exactly the distribution
plain decoding would give it; at temperature 0 it is the same reply. On the stick, a
Llama 3.2 1B reply took 10 passes and 98 s instead of 17 passes and 138 s, word for
word the same. In the demo, Qwen3 0.6B averaged 2.5 tokens per pass on a reply that
repeated a list.

## The pop-up demo

```bash
.venv/bin/stickllm-demo
```

It looks like a chat app: the conversation in the middle, the model picker behind the
model name at the top, and a performance panel on the right that you can hide.

- **Model picker**: all 23 models, grouped by family, with size, LMArena rating and
  whether the weights are on disk. Selecting one shows what makes its architecture
  different and how to run it: the stick, OpenVINO's CPU plugin if installed, or the
  float32 reference on the Mac; int4 or int8; context length; tokens per pass; and
  guessing (off, from the chat, or a draft model).
- **Chat**: replies stream in as Markdown (paragraphs, lists, headings, code, bold and
  italic), and words the model confirmed from guesses are highlighted as they arrive.
  Each reply ends with its token count, time, decode speed and tokens per pass. A new
  model starts a new conversation; reloading the page brings back the turns the model
  still has in context. The bar under the message box shows how full the context is.
- **Performance panel**: decode speed, seconds per pass, tokens per pass and the die
  temperature from the stick's own sensor. Below them:
  - **Passes**: one stacked bar per pass, newest on the right, split into device stages
    and USB plus host time. Hover a bar for its numbers.
  - **Last pass**: the device stages grouped by hardware: matmuls on the SHAVE cores or
    the compute engine, unpacking quantized weights, elementwise work, softmax and norms.
  - **Layers**: for streamed models, one bar per layer that lights as the layer runs,
    sized by its time. For the resident model, which compute unit runs each matmul.
  - **Speculative decoding**: the last pass's guesses, kept or missed, and the
    acceptance rate.
  - Sampling (temperature and maximum new tokens), and the bytes each pass moves over USB.

The window is a Chrome app window if Chrome is installed, else a browser tab. The server
listens on 127.0.0.1 only. It opens the window on a one-time link that sets an HttpOnly,
SameSite=Strict session cookie; every other request needs that cookie and a 127.0.0.1
`Host`, and POSTs need a same-origin `Origin`, so other web pages can't drive the stick.
Quitting waits for the pass in flight, because killing a process mid-inference can hang
the stick.

## Quick start

You need an NCS2, Homebrew, and [uv](https://docs.astral.sh/uv/).

```bash
brew install cmake ninja pkg-config libusb
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
scripts/setup.sh            # venv + deps, then builds OpenVINO 2022.3.2 (about 5 min on an M3 Pro)
.venv/bin/stickllm          # chat with SmolLM2 135M
```

A model's first run downloads it, calibrates on the CPU and quantizes; the results are
cached under `blobs/`, keyed by the source code, so later starts take seconds. After
updating the code, old entries in `blobs/` are never read again and can be deleted.

```
stickllm --list                                      # the models, sizes and LMArena ratings
stickllm --model qwen3-0.6b                          # any model from the list, streamed in int4
stickllm --model llama3.2-1b --weights int8          # twice the USB traffic, closer to the original
stickllm --model gemma3-1b --draft lookup            # guess tokens from the conversation
stickllm --model smollm2-1.7b --draft model          # ... or with SmolLM2 135M on the host CPU
stickllm --prompt "Write a haiku about USB sticks"   # one answer, then exit
stickllm --cpu                                       # the float32 numpy reference instead of the stick
stickllm-demo                                        # the pop-up window
```

## Layout

| path | what it does |
|---|---|
| `stickllm/weights.py` | safetensors reader (bf16 → fp32 by hand, no torch), `ModelConfig` for every family, weight folding, RoPE scaling |
| `stickllm/cpu.py` | float32 numpy decode step: the reference, and `--cpu` |
| `stickllm/graph.py` | the transformer layer in FP16 for the Myriad X, the resident decode graph, device profiling |
| `stickllm/quant.py` | int8/int4 quantization, the Q4_0 grid, the gain split, exact int4 packing |
| `stickllm/stream.py` | the streamed engine: one layer graph, weights as inputs, blocks of tokens |
| `stickllm/stick.py` | the resident engine: compiles or loads the blob, owns the KV cache |
| `stickllm/calibrate.py` | output ranges, the plugin's weight-shift formula, output shifts, the residual scale |
| `stickllm/chat.py` | each model's own chat template, sampling, multi-turn cache reuse |
| `stickllm/speculate.py` | prompt lookup and draft-model guessing |
| `stickllm/models.py` | the model list (with LMArena ratings and draft pairs) and `load_engine` |
| `stickllm/__main__.py` | the terminal chat |
| `stickllm/demo.py`, `demo.html` | the pop-up demo: local server and page |
| `scripts/build_openvino.sh` | clone, patch and build OpenVINO 2022.3.2 with MYRIAD |
| `scripts/check_hf.py` | a real checkpoint's reference against transformers |
| `scripts/check_stick.py` | a real model on the stick against the same weights and the float32 model |
| `scripts/quant_quality.py` | what each weight format costs a model, on the CPU |
| `scripts/probe_device.py` | USB bandwidth, SHAVE unpack cost and free memory on the stick |
| `scripts/bench.py` | decode and prompt speed, resident or streamed |
| `patches/` | the force-reset fix, and compile-only mode |

## Tests

```bash
.venv/bin/python -m pytest
```

- `test_families.py`: the reference against transformers on a tiny checkpoint of each
  family, and the residual scale changes nothing.
- `test_family_engines.py`: both engines against the reference on those checkpoints, on
  any OpenVINO device present.
- `test_cpu_reference.py`: SmolLM2's reference against transformers.
- `test_templates.py`: 14 models' chat templates against `apply_chat_template`.
- `test_models.py`: every registered config parses, fits the context, and shares a
  vocabulary with its draft model.
- `test_speculate.py`: guessing never changes a greedy reply, and speculative sampling
  keeps the model's distribution.
- `test_quant.py`: int4 packing round-trips through the device's FP16 arithmetic, the
  Q4_0 grid is exact for weights on it, and the gain split picks the smaller error.
- `test_calibrate.py`: the shift formula matches the plugin's, and the residual scale
  keeps the stream inside FP16.
- `test_stream.py`, `test_stick.py`: SmolLM2 on each engine tracks the reference, and a
  pass reports per-stage device time even when its graph came from the cache.
- `test_chat.py`: cache reuse between turns, dropping old turns when the context fills.
- `test_demo.py`: the demo server refuses requests without the session cookie, from
  another `Host` or `Origin`, and rejects bad input; a chat turn streams through it.

Tests that need a device run on the stick if one is plugged in, and on OpenVINO's CPU
plugin if the installed OpenVINO has one.

## Troubleshooting

- **The stick stops responding after a crash.** Don't kill a process while the stick is
  mid-inference: the firmware can hang so hard that neither XLink nor a USB reset reaches
  it. Unplug the stick and plug it back in. It also reboots itself after some hangs and
  works again on the next open.
- **Only one process can use the stick at a time.** Quit the demo before running the
  terminal chat or the tests.
- **Linux or a Raspberry Pi** should work with the same build script plus Intel's udev
  rules, since 2022.3 supports MYRIAD there. I've only tested macOS 14 on an M3 Pro.

## Limitations

- Streamed models are slow: every pass uploads all the weights, so a 1B model in int4
  makes about one pass every 4 to 6 seconds. Speculative decoding helps most when the
  reply repeats text.
- The context is fixed when the graph compiles (`--context`, 128 to 1024 tokens). The
  KV cache crosses USB with every pass. Gemma 3 270M and 1B are limited to their
  512-token attention window, and Phi-3.5 and Phi-4 mini to LongRoPE's original length.
- int4 costs small models real accuracy: in the tables above, the float32 model's top
  token survives at 71% to 89% of positions. int8 is close to lossless but doubles the
  upload, and int8 Llama 3.2 1B doesn't compile for the stick.
- The resident engine runs prompts one token per step: a second graph that batched the
  prompt would need its own copy of the weights, and two copies don't fit in 512 MB.
