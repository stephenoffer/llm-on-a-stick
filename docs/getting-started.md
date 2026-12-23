# Getting started

## Without a stick

Everything runs on your computer's CPU. You need Python 3.10 or newer and
[uv](https://docs.astral.sh/uv/):

```bash
uv tool install git+https://github.com/stephenoffer/llm-on-a-stick
stickllm-demo                       # the chat app
stickllm --model qwen3-0.6b         # or chat in the terminal
```

A model downloads from Hugging Face the first time you use it. `stickllm --devices`
lists the backends and says why any of them can't run here. With no accelerator,
`--device auto` (the default) runs on the host CPU with the float32 numpy reference.

To also run the stick's own graphs on OpenVINO's CPU plugin (the `openvino-cpu`
backend), install the `openvino` extra:

```bash
uv tool install "stickllm[openvino] @ git+https://github.com/stephenoffer/llm-on-a-stick"
```

## In your own environment

`uv tool install` keeps stickllm in an environment of its own. To use the
[Python API](python-api.md) or run the [examples](../examples/), install it into one you
can import from:

```bash
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[openvino]"
.venv/bin/python examples/chat.py
```

## With a Neural Compute Stick 2

The stick needs OpenVINO 2022.3, the last release with its MYRIAD plugin, which never
shipped for Apple Silicon. A script builds it. On an Apple Silicon Mac with Homebrew and
uv:

```bash
brew install cmake ninja pkg-config libusb
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
scripts/myriad/setup.sh     # about 5 minutes on an M3 Pro
.venv/bin/stickllm-demo
```

`scripts/myriad/setup.sh` makes a Python 3.10 venv in `.venv`, installs stickllm into it
with the stick's version pins, and builds OpenVINO 2022.3.2 with the MYRIAD plugin. Run
the examples with `.venv/bin/python` too; that environment already has stickllm.

Linux, including a Raspberry Pi, should work with the same build script plus Intel's
udev rules, since OpenVINO 2022.3 supports MYRIAD there. Only macOS 14 on an M3 Pro has
been tested.

Only one process can use the stick at a time. If it stops answering after a crash,
unplug it and plug it back in.

## The first run of a model

The first time a model runs on an OpenVINO backend, stickllm measures its value ranges
on the CPU, quantizes it if it streams, and compiles it, which can take a few minutes.
The results go to `~/.cache/stickllm` (or `$STICKLLM_CACHE`), named by a hash of the
code that made them, so later starts take seconds. Entries left by older versions are
never read again and can be deleted.

## Next

- [Models](models.md): what to try after SmolLM2.
- [The demo app](demo.md) and the [terminal chat](terminal-chat.md).
- [Adding hardware](adding-hardware.md), if you have a device of your own.
