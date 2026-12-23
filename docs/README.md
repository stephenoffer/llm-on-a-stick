# stickllm docs

| page | read it to |
|---|---|
| [Getting started](getting-started.md) | install stickllm, chat with a model, and set up a Neural Compute Stick 2 |
| [Models](models.md) | see the 23 models, how the stick holds each one, and their LMArena ratings |
| [Terminal chat](terminal-chat.md) | use the `stickllm` command and its options |
| [The demo app](demo.md) | find your way around `stickllm-demo` |
| [Python API](python-api.md) | load a model, chat and run decode steps from your own code |
| [Adding hardware](adding-hardware.md) | write a backend for your device and pass `stickllm --check` |
| [How the stick backend works](how-it-works.md) | see what it took to run LLMs on the Myriad X, with measurements |

The [examples](../examples/) run as they are: a chat, the raw decode loop, speculative
decoding, a comparison of every backend on the machine, and a backend plugin package to
copy for your hardware.
