# LLM on a Stick

**Run Gemma 3, Qwen3, Llama 3.2, Phi-4 and Granite 4 on a 2018 USB stick with 512 MB of
memory. Then plug in your own hardware.**

[![CI](https://github.com/stephenoffer/llm-on-a-stick/actions/workflows/ci.yml/badge.svg)](https://github.com/stephenoffer/llm-on-a-stick/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

stickllm runs small language models on any hardware a backend drives. Its first backend
is a hard case: Intel's Neural Compute Stick 2, a Myriad X VPU built for CNNs, which
computes only in FP16 and was dropped from OpenVINO after the 2022.3 release. stickllm
runs 23 current models on it, up to Gemma 3 4B, from an Apple Silicon Mac that Intel
never supported.

![Gemma 3 1B on the stick in the demo, guessing ahead from the conversation](docs/demo.png)

- **Models bigger than the device.** Weights that don't fit stream over USB as int4, a
  layer at a time, up to Granite 4.2 3B and Gemma 3 4B, the two best-ranked models of 4B
  parameters or fewer on LMArena's text leaderboard.
- **The same reply in fewer passes.** Speculative decoding fills each pass's spare token
  slots with guesses and keeps the model's exact output. On the stick, a Llama 3.2 1B
  reply took 98 seconds instead of 138, word for word the same.
- **An app that shows the hardware working.** It charts where each pass's time goes,
  lights each layer as its weights stream through, marks the guesses kept and missed,
  and reads the chip's temperature.
- **Pluggable hardware.** A backend says whether its device is here and runs decode
  steps on it, from this repository or your own package. `stickllm --check` holds it to
  a float32 reference that matches Hugging Face transformers on all 10 supported
  architectures.
- **No PyTorch.** stickllm reads safetensors itself, and the rest needs only numpy,
  tokenizers, Jinja, huggingface_hub and rich.

## Quick start

No stick needed: without an accelerator, stickllm runs on your CPU.

```bash
uv tool install git+https://github.com/stephenoffer/llm-on-a-stick
stickllm-demo                       # the chat app
stickllm --model qwen3-0.6b         # or chat in the terminal
```

Have a Neural Compute Stick 2? One script builds its runtime:
[Getting started](docs/getting-started.md#with-a-neural-compute-stick-2).

## What it runs

**Models:** SmolLM2 and SmolLM3, Gemma 2 and 3, Qwen2.5 and Qwen3, Llama 3.2, TinyLlama,
Phi-3, 3.5 and 4 mini, and Granite 4.0 and 4.2: 23 in all, from 135M to 4B parameters.
[See the list](docs/models.md).

**Hardware:**

| `--device` | hardware |
|---|---|
| `myriad` | Intel Neural Compute Stick 2 (Movidius Myriad X VPU) |
| `openvino-cpu` | the stick's exact graphs on OpenVINO's CPU plugin, to check them without a stick |
| `cpu` | any CPU, with the float32 numpy reference |
| yours | a backend in this repository or your own package |

## Bring your own hardware

Write a `Backend` and an `Engine` whose `step(token, position)` returns logits, then
register it from your package:

```toml
[project.entry-points."stickllm.backends"]
mychip = "mychip_stickllm:MyChip"
```

```bash
stickllm --check --device mychip    # tiny models of all 10 architectures against the reference
stickllm-demo                       # your device in the picker, with whatever telemetry it reports
```

Start from [examples/backend-plugin](examples/backend-plugin/), a complete plugin that
passes the check, and read [Adding hardware](docs/adding-hardware.md) for the contract.

## Docs

- [Getting started](docs/getting-started.md): install, first chat, the stick's setup
- [Models](docs/models.md): all 23, how the stick holds each, LMArena ratings
- [Terminal chat](docs/terminal-chat.md) and [the demo app](docs/demo.md)
- [Python API](docs/python-api.md): models, chats and decode steps from your own code
- [Adding hardware](docs/adding-hardware.md): the backend contract and `stickllm --check`
- [How the stick backend works](docs/how-it-works.md): the precision fixes, streaming,
  quantization and speculative decoding, with measurements and limitations

## Examples

| example | what it shows |
|---|---|
| [chat.py](examples/chat.py) | a two-turn chat from Python, streaming |
| [decode_loop.py](examples/decode_loop.py) | the engine API alone: prompt to reply with `engine.step` |
| [speculative_decoding.py](examples/speculative_decoding.py) | SmolLM2 360M's reply in 13 passes instead of 68, word for word the same |
| [compare_devices.py](examples/compare_devices.py) | one prompt on every backend here: speed and agreement with the reference |
| [backend-plugin/](examples/backend-plugin/) | a backend in its own package, with its test |

## Contributing

Bug reports, new models and new hardware are all welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
