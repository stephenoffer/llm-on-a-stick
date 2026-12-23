# LLM on a Stick

**Run Llama 3.2, Qwen3, Gemma 3, Phi-4 and Granite 4 on small accelerators, starting with
a 2018 Intel Neural Compute Stick 2. Bring your own hardware: a backend is one class, and
one command checks it.**

[![CI](https://github.com/stephenoffer/llm-on-a-stick/actions/workflows/ci.yml/badge.svg)](https://github.com/stephenoffer/llm-on-a-stick/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

stickllm splits an LLM runtime in two. Everything that doesn't depend on the hardware is
shared: reading checkpoints of 10 architectures, a float32 reference, quantization, FP16
calibration, chat templates, speculative decoding, a terminal chat and a demo app. A
*backend* turns a checkpoint into decode steps on one kind of hardware, and the rest
works with any backend.

The first backend is the hard case. The stick's Myriad X VPU was built to run CNNs. It
holds 512 MB, computes only in FP16, has no dynamic shapes and keeps no state between
calls, and Intel dropped it from OpenVINO after the 2022.3 release. stickllm runs 23
current small language models on it anyway, up to 4B parameters, from an Apple Silicon
Mac that Intel never supported.

![Gemma 3 1B on the stick in the demo, guessing ahead from the conversation](docs/demo.png)

- **23 models from 8 families**: SmolLM2 and SmolLM3, Gemma 2 and 3, Qwen2.5 and Qwen3,
  Llama 3.2, TinyLlama, Phi-3, 3.5 and 4 mini, and Granite 4.0 and 4.2.
- **Models bigger than the stick.** SmolLM2 135M fits in its memory. The rest stream int4
  weights over USB a layer at a time, up to Granite 4.2 3B and Gemma 3 4B, the two
  best-ranked models of 4B parameters or fewer on LMArena's text leaderboard.
- **Speculative decoding** fills the spare token slots of each pass with guesses, and
  keeps each model's exact output distribution.
- **A pop-up app** to switch models and watch the hardware work: where each pass's time
  goes, layers lighting up as their weights stream through, guesses kept and missed, and
  the chip's temperature.
- **Any hardware.** A backend says whether its device is here and runs a decode step on
  it. It can live in this repository or in your own package, which stickllm finds once
  it's installed. See [Adding hardware](docs/adding-hardware.md).
- **One command to check a backend.** `stickllm --check --device NAME` holds it to the
  float32 reference on tiny models of all 10 supported architectures, and on a real model
  if you name one. The check ships with the package, so a backend in its own package
  passes the same test as the built-in ones.
- **Checked against transformers.** The float32 numpy reference matches Hugging Face
  transformers on every supported architecture.

## Quick start

**No stick?** You can still run everything on your computer's CPU. You need Python 3.10
or newer and [uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/stephenoffer/llm-on-a-stick
stickllm-demo                       # the app
stickllm --model qwen3-0.6b         # or chat in the terminal
```

Models download from Hugging Face the first time you use them. To also run the stick's
own graphs on OpenVINO's CPU plugin, install the `openvino` extra:
`uv tool install "stickllm[openvino] @ git+https://github.com/stephenoffer/llm-on-a-stick"`.

**With a Neural Compute Stick 2**, on an Apple Silicon Mac with Homebrew and uv:

```bash
brew install cmake ninja pkg-config libusb
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
scripts/myriad/setup.sh     # a Python 3.10 venv, then OpenVINO 2022.3.2 with its MYRIAD plugin (about 5 min on an M3 Pro)
.venv/bin/stickllm-demo
```

Linux, including a Raspberry Pi, should work with the same build script plus Intel's udev
rules, since OpenVINO 2022.3 supports MYRIAD there. I've only tested macOS 14 on an M3 Pro.

`stickllm --devices` lists the backends and, for any that can't run, says why.

## Models

| model | `--model` | parameters | on the stick | LMArena |
|---|---|---|---|---|
| SmolLM2 135M | `smollm2-135m` | 135M | resident, FP16 | |
| SmolLM2 360M | `smollm2-360m` | 362M | streamed, int4 | |
| SmolLM2 1.7B | `smollm2-1.7b` | 1.7B | streamed, int4 | 1042 |
| Gemma 3 270M | `gemma3-270m` | 268M | streamed, int4 (QAT) | |
| Gemma 3 1B | `gemma3-1b` | 1.0B | streamed, int4 (QAT) | |
| Gemma 3 4B | `gemma3-4b` | 3.9B | streamed, int4 (QAT) | 1291 |
| Gemma 2 2B | `gemma2-2b` | 2.6B | streamed, int4 | 1156 |
| Qwen2.5 0.5B | `qwen2.5-0.5b` | 494M | streamed, int4 | |
| Qwen2.5 1.5B | `qwen2.5-1.5b` | 1.5B | streamed, int4 | |
| Qwen2.5 3B | `qwen2.5-3b` | 3.1B | streamed, int4 | |
| Qwen3 0.6B | `qwen3-0.6b` | 596M | streamed, int4 | |
| Qwen3 1.7B | `qwen3-1.7b` | 2.0B | streamed, int4 | |
| Qwen3 4B Instruct 2507 | `qwen3-4b` | 4.0B | streamed, int4 | |
| Llama 3.2 1B | `llama3.2-1b` | 1.2B | streamed, int4 | 1055 |
| Llama 3.2 3B | `llama3.2-3b` | 3.2B | streamed, int4 | 1110 |
| TinyLlama 1.1B Chat | `tinyllama-1.1b` | 1.1B | streamed, int4 | |
| Phi-3 Mini 4K | `phi3-mini` | 3.8B | streamed, int4 | 1080 |
| Phi-3.5 Mini | `phi3.5-mini` | 3.8B | streamed, int4 | |
| Phi-4 Mini | `phi4-mini` | 3.8B | streamed, int4 | |
| SmolLM3 3B | `smollm3-3b` | 3.1B | streamed, int4 | |
| Granite 4.0 350M | `granite4.0-350m` | 352M | streamed, int4 | |
| Granite 4.0 1B | `granite4.0-1b` | 1.6B | streamed, int4 | |
| Granite 4.2 3B | `granite4.2-3b` | 3.4B | streamed, int4 | 1293 |

LMArena text ratings are from the 2026-11-22 leaderboard; a blank means the model isn't
on it. QAT checkpoints were trained for 4-bit weights, so they keep their quality at int4.
Any streamed model also runs with `--weights int8`, closer to the original at twice the
upload.

## Hardware

| `--device` | hardware | how it runs models |
|---|---|---|
| `myriad` | Intel Neural Compute Stick 2 (Movidius Myriad X VPU) | OpenVINO 2022.3 built from source. FP16; small models resident, larger ones streamed over USB as int4 or int8 |
| `openvino-cpu` | any CPU OpenVINO supports | the stick's exact graphs on OpenVINO's CPU plugin, to check them without a stick |
| `cpu` | any CPU | the float32 numpy reference |

`--device auto`, the default, picks the first accelerator that can run and the host CPU
otherwise. The "on the stick" column in [Models](#models) is the stick's choice; each
backend decides for itself how to hold a model.

### Add yours

1. **Write a backend**: a `Backend` that says whether your device is here, and an
   `Engine` that runs a model's decode step on it. `stickllm/backends/cpu.py` is a
   complete one in 24 lines; reuse the shared quantization and FP16 calibration if your
   device needs them.
2. **Register it**, in `stickllm/backends/__init__.py` or from your own package:

   ```toml
   [project.entry-points."stickllm.backends"]
   mychip = "mychip_stickllm:MyChip"
   ```

3. **Check it**: `stickllm --check --device mychip` has to pass, and
   `stickllm --check --device mychip --model qwen3-0.6b` gives the accuracy and speed
   numbers for a real model. Then `stickllm-demo` shows your hardware: its stages, link,
   temperature and layers, as far as your backend reports them.

[Adding hardware](docs/adding-hardware.md) has the contract, a skeleton and ideas for
hardware nobody has written a backend for yet: Intel GPUs and NPUs, Hailo-8, the
RK3588's NPU, Apple's Neural Engine and the Coral Edge TPU.

## The demo

```bash
stickllm-demo
```

It opens a chat app: the conversation in the middle, the model picker behind the model's
name at the top, and a performance panel on the right that you can hide.

- **Model picker**: all 23 models, grouped by family, with size, LMArena rating and
  whether the weights are on disk. Selecting one shows how its architecture differs from
  a plain Llama and lets you choose how to run it: the device, int4 or int8, context
  length, tokens per pass, and guessing (off, from the chat, or a draft model).
- **Chat**: replies stream in as Markdown, and words the model confirmed from guesses are
  highlighted as they arrive. Each reply ends with its token count, time, decode speed
  and tokens per pass. Reloading the page brings back the turns the model still has in
  context, and a bar under the message box shows how full the context is.
- **Performance panel**: decode speed, seconds and tokens per pass, and the device's
  temperature if it has a sensor. Below them, a stacked bar per pass split by where the
  time went, in the stages the backend names (on the stick: matmuls on the SHAVE cores
  or the compute engine, unpacking quantized weights, elementwise work, norms, and USB
  plus host), a strip that lights each layer as its weights stream through, the last
  pass's guesses, and the bytes each pass moves over the device's link.

The window is a Chrome app window if Chrome is installed, else a browser tab. The server
listens on 127.0.0.1 only and opens the window on a one-time link that sets an HttpOnly,
SameSite=Strict session cookie. Every other request needs that cookie and a 127.0.0.1
`Host`, and POSTs need a same-origin `Origin`, so other web pages can't drive your
hardware. Quitting waits for the pass in flight, because killing a process
mid-inference can hang a device; the stick is one that hangs.

## The terminal chat

```
stickllm --list                                      # the models, sizes and LMArena ratings
stickllm --devices                                   # the backends, and whether each can run here
stickllm --model qwen3-0.6b                          # any model from the list
stickllm --model llama3.2-1b --weights int8          # twice the USB traffic, closer to the original
stickllm --model gemma3-1b --draft lookup            # guess tokens from the conversation
stickllm --model smollm2-1.7b --draft model          # ... or with SmolLM2 135M on the host CPU
stickllm --prompt "Write a haiku about USB sticks"   # one answer, then exit
stickllm --device cpu                                # on the host CPU: the float32 reference
stickllm --check --device openvino-cpu               # check a backend against the reference
```

A model's first run on an OpenVINO backend downloads it, calibrates on the CPU and quantizes. The
results are cached in `~/.cache/stickllm` (or `$STICKLLM_CACHE`), keyed by the source
code, so later starts take seconds. Entries from older versions are never read again and
can be deleted.

## How the stick backend works

A straight port of a language model runs on the stick, but every answer comes out as
garbage. The fixes, in short:

- **A static decode graph with the KV cache on the host.** The transformer is built
  directly with OpenVINO's opset API. The host keeps the cache in FP16 arrays bound to
  the device as shared memory, and a step writes a few rows in place.
- **RMSNorm that survives the attention sink.** The first token's residual stream reaches
  26,000; squaring it overflows FP16. The stick's MVN kernel applied to `[x, -x]` computes
  RMSNorm without the overflow.
- **Matmuls moved off the compute engine.** The hardware matmul engine saturates on
  large outputs and loses precision on the small inputs transformers have, so
  calibration moves those matmuls to the SHAVE vector cores.
- **Streaming one layer graph.** Models over 512 MB compile a single transformer layer
  with its weights as inputs and run it once per layer, unpacking int4 exactly in FP16 on
  the SHAVE cores.
- **Quantization that suits LLMs**: QAT checkpoints on their own Q4_0 grid, norm gains
  split per matmul, clipping search, and scales shifted clear of FP16's subnormals, which
  the VPU flushes to zero.

[How the stick backend works](docs/how-it-works.md) has the whole story with
measurements: the runtime build, each precision fix, streaming, quantization,
speculative decoding and the tests.

On the stick, against the float32 reference with the same weights:

| model | worst logit cosine | top-1 agreement | seconds per pass |
|---|---|---|---|
| Granite 4.0 350M (int4) | 0.9999 | 100% | 1.65 |
| Qwen3 0.6B (int4) | 0.9999 | 98.0% | 2.89 |
| Qwen2.5 0.5B (int4) | 0.998 | 98.5% | 2.24 |
| Gemma 3 1B (int4, QAT) | 0.995 | 97.9% | 4.21 |
| Gemma 3 270M (int4, QAT) | 0.948 | 89.6% | 0.75 |

## Limitations on the stick

- Streamed models are slow: every pass uploads all the weights, so a 1B model in int4
  makes about one pass every 4 to 6 seconds. Speculative decoding helps most when the
  reply repeats text.
- The context is fixed when the graph compiles (`--context`, 128 to 1024 tokens). The
  KV cache crosses USB with every pass. Gemma 3 270M and 1B are limited to their
  512-token attention window, and Phi-3.5 and Phi-4 mini to LongRoPE's original length.
- int4 costs small models real accuracy: the float32 model's top token survives at 71%
  to 89% of positions. int8 is close to lossless but doubles the upload, and int8 Llama
  3.2 1B doesn't compile for the stick.
- The resident engine runs prompts one token per step: a second graph that batched the
  prompt would need its own copy of the weights, and two copies don't fit in 512 MB.
- Only one process can use the stick at a time. If it stops responding after a crash,
  unplug it and plug it back in.

## Layout

| path | what it does |
|---|---|
| `stickllm/backends/` | the backend contract and registry; `cpu.py`, the smallest backend |
| `stickllm/backends/openvino/` | the stick (`myriad`) and `openvino-cpu`: graphs, resident and streamed engines, compute-unit routing |
| `stickllm/check.py` | `stickllm --check`: tiny checkpoints of every architecture, and the check every backend has to pass |
| `stickllm/weights.py` | safetensors reader (no torch), `ModelConfig` for every family, weight folding, RoPE scaling |
| `stickllm/reference.py` | the float32 numpy decode step every backend is checked against |
| `stickllm/quant.py`, `calibrate.py` | int8/int4 quantization, the Q4_0 grid, gain splits; FP16 value ranges |
| `stickllm/chat.py`, `speculate.py` | chat templates, sampling, multi-turn cache reuse; prompt lookup and draft models |
| `stickllm/models.py` | the model list, with LMArena ratings and draft pairs |
| `stickllm/__main__.py`, `demo.py`, `demo.html` | the terminal chat, and the pop-up demo's server and page |
| `tests/`, `tests/openvino/` | the shared code's tests and the backend check; the OpenVINO backends' own tests |
| `scripts/` | the reference against transformers on real checkpoints, what quantization costs |
| `scripts/myriad/`, `patches/` | the stick's setup and OpenVINO 2022.3 build with its fixes, benchmarks and probes |

## Contributing

Bug reports, new models and new hardware are all welcome. [CONTRIBUTING.md](CONTRIBUTING.md)
covers the dev setup and tests, and [Adding hardware](docs/adding-hardware.md) covers new
backends.

## License

Apache 2.0. See [LICENSE](LICENSE).
