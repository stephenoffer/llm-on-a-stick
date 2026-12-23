# Examples

Each example runs as it is, in an environment with stickllm installed
([Getting started](../docs/getting-started.md#in-your-own-environment)), and takes a
model key from [Models](../docs/models.md) as its first argument.

| example | what it shows |
|---|---|
| [chat.py](chat.py) | a two-turn chat from Python, with the reply streaming in |
| [decode_loop.py](decode_loop.py) | the engine API alone: run a prompt through `engine.step` and pick tokens |
| [speculative_decoding.py](speculative_decoding.py) | the same reply in fewer passes, with guesses from the chat or a draft model |
| [compare_devices.py](compare_devices.py) | one prompt on every backend here: speed, and agreement with the float32 reference |
| [backend-plugin/](backend-plugin/) | a complete backend in its own package, with its test: the place to start for new hardware |

## chat.py

```console
$ python examples/chat.py
smollm2-135m on the Host CPU (float32 numpy reference)

> In two sentences, what is a USB stick?
A USB stick is a small, portable device that stores data and applications on it.

> And what is a neural processing unit?
A neural processing unit is a specialized component in modern computers that processes and analyzes data, enabling the machine to learn from experience.
```

`Conversation` keeps the KV cache between turns, so the second question runs only its
own tokens.

## decode_loop.py

```console
$ python examples/decode_loop.py smollm2-135m openvino-cpu
36 prompt tokens and 16 reply tokens on the OpenVINO CPU plugin (the stick's graphs, as a check):
The three largest planets in our solar system are Jupiter, Saturn, and Uranus.
```

From prompt to reply takes ten lines and nothing but `engine.step(token, position)`.
Every backend's engine answers to that, which is why the chat, the demo and speculative
decoding work on any of them.

## speculative_decoding.py

```console
$ python examples/speculative_decoding.py
guesses off      68 passes   11.8 s
guesses lookup   52 passes    7.2 s
guesses model    13 passes    4.2 s
...
all three replies are the same
```

SmolLM2 360M on OpenVINO's CPU plugin writes the same 68-token reply three times: one
pass per token without guesses, then with guesses from the conversation, then with
SmolLM2 135M drafting on the host CPU. The pass counts repeat from run to run; the
seconds depend on the machine and what else it's doing. On the stick, a pass costs
about the same for one token as for eight, so fewer passes means a faster reply. Pass
`myriad` as the second argument to run it there. It needs an engine that runs several
tokens per pass, so the `cpu` backend won't do.

## compare_devices.py

```console
$ python examples/compare_devices.py
myriad         skipped: OpenVINO 2026.5.1 has no MYRIAD plugin; the stick needs 2022.3 (scripts/myriad/setup.sh)
openvino-cpu     88.3 tokens/s  FP16
cpu             117.5 tokens/s  float32
openvino-cpu: the same reply as the reference
```

Speeds are from an M3 Pro. Install a backend plugin and it shows up here too.

## backend-plugin/

`stickllm_fp16.py` is a backend in its own installable package. It stands in for an FP16
accelerator: the engine keeps FP16 copies of the weights and runs the float32 reference
with them on the host CPU. To start on your hardware, copy the folder, rename the
package and the backend, and replace the engine's `__init__` and `step()` with calls into
your device's runtime.

With the environment that has stickllm activated, from the repository's root:

```bash
uv pip install --no-deps -e examples/backend-plugin   # --no-deps keeps the stickllm you have
stickllm --devices                                    # lists numpy-fp16
stickllm --check --device numpy-fp16                  # 10 of 10 architectures pass
stickllm --device numpy-fp16                          # chat on it; the demo lists it too
cd examples/backend-plugin && python -m pytest        # the same check as a test
```

`pyproject.toml` registers it under the `stickllm.backends` entry point group. A copy in
its own repository keeps the dependency on stickllm from GitHub and installs without
`--no-deps`. [Adding hardware](../docs/adding-hardware.md) has the whole contract.
