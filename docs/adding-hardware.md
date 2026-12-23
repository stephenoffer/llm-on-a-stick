# Adding hardware

stickllm doesn't assume any particular hardware. The Neural Compute Stick 2 was the first
backend, and nothing outside `stickllm/backends/openvino/` knows about it. A backend is
usually one file: a `Backend` that says whether its hardware is here, and an `Engine` that
runs a model's decode step on it. The terminal chat, the demo and the speculative
decoding work with your backend as they do with the stick, and `stickllm --check` tells
you when it's correct.

## What you get for free

| piece | where | what it does |
|---|---|---|
| checkpoints | `stickllm/weights.py` | reads safetensors without torch, maps every supported family onto one `ModelConfig`, folds norm gains and multipliers into the matrices (`linear_weights`) |
| the reference | `stickllm/reference.py` | a float32 numpy decode step, about 60 lines, matched to Hugging Face transformers for every family. Your engine computes what it computes. |
| the check | `stickllm/check.py` | `stickllm --check`: your backend against the reference on tiny checkpoints of every architecture, and on real models |
| quantization | `stickllm/quant.py` | int8 and int4 (grouped, clipping search, llama.cpp's Q4_0 grid for QAT checkpoints), exact int4 packing, how much of a norm's gain to fold into the weights |
| FP16 calibration | `stickllm/calibrate.py` | value ranges per matmul from the reference, and a residual-stream scale that keeps FP16 hardware from overflowing |
| chat | `stickllm/chat.py` | each model's own chat template, sampling, multi-turn KV cache reuse |
| speculative decoding | `stickllm/speculate.py` | guesses from the conversation or a draft model, checked in the spare slots of a block |
| apps | `stickllm/__main__.py`, `stickllm/demo.py` | the terminal chat and the pop-up demo, which show whatever your backend reports |

## The contract

Both base classes are in `stickllm/backends/__init__.py`, with the details in their
docstrings.

**`Backend`**: one kind of hardware.

| attribute or method | what it is |
|---|---|
| `name` | what `--device` takes, e.g. `"mychip"` |
| `label`, `short` | `"MyChip M.2 NPU"` for lists, `"MyChip"` for buttons |
| `accelerator` | `False` if it runs on the host CPU; `--device auto` picks an available accelerator first |
| `link` | the bus a pass's data crosses (`"USB"`, `"PCIe"`), or `None` |
| `sensor` | what `Engine.temperature()` reads, or `None` |
| `stage_labels` | the stages your engine reports device time in, named by you, in order, at most five, each with what it is; plus `"host"` for the rest of a pass |
| `unavailable()` | `None` when it can run here, else a short reason: a runtime that isn't installed, a device that isn't plugged in. Import your runtime inside it, so stickllm runs without it. |
| `mode(params)` | how `load()` holds a model of `params` billion parameters: `"resident"` on the device, `"streamed"` (weights sent each pass; takes `weights` and `block`), or `"host"` |
| `load(model_dir, context, weights, block, profile, log, qat)` | returns an `Engine` |

**`Engine`**: a model loaded on the hardware.

| attribute or method | what it is |
|---|---|
| `config`, `max_len` | the `ModelConfig`, and the number of KV cache slots |
| `step(token, position)` | runs one token, returns float32 logits `[vocab]` |
| `block`, `run(tokens, start, all_logits)` | optional: several tokens per pass. Prompts then go in blocks, and speculative decoding works. |
| `last_pass` | optional: `seconds`, `tokens`, `link_bytes`, `device_seconds`, `stages` (`{stage: seconds}`), `layer_seconds` |
| `on_layer` | set by the app; call `on_layer(index, seconds)` as each layer finishes if you run layer by layer |
| `describe()` | `mode`, `weights` (`"int4"`, `"FP16"`), and optionally `device_name`, `load_seconds`, `link_bytes`, `weight_bytes`, `notes`, `layer_map` |
| `temperature()` | degrees Celsius, if `Backend.sensor` is set |
| `effective_linears()` | if you change the weights (quantize them): the float32 matrices you really multiply by, so the check can separate your arithmetic from your quantization |

The KV cache lives in the engine. Slot `p` holds the token last run at `p`, and running a
position again overwrites it: that is how the chat reuses a cached prefix and drops
rejected guesses.

Stages are yours to name, because every chip divides its work differently. The stick
reports `matmul` and `nce` (matmuls on its SHAVE cores and on its neural compute engine),
`unpack`, `elementwise` and `norm`; a GPU might report `gemm`, `attention` and `copy`.
The demo colors them in the order `stage_labels` lists them, and labels each one with
its text, for example `{"gemm": "matrix multiplies", "copy": "copies", "host": "PCIe
and host"}`.

## A skeleton

`stickllm/backends/cpu.py` is a complete backend in 24 lines, and
[examples/backend-plugin](../examples/backend-plugin/) is one in its own package, with
its test, that installs and passes `stickllm --check` as it is. A device backend in its
own package looks like this (`mychip_runtime` stands in for your hardware's Python API):

```
mychip-stickllm/
  pyproject.toml
  mychip_stickllm.py
  tests/test_mychip.py
```

```python
# mychip_stickllm.py
from stickllm.backends import Backend, Engine
from stickllm.weights import layer_vectors, linear_weights, load_model


class MyChipEngine(Engine):
    def __init__(self, model_dir, max_len):
        self.config, weights = load_model(model_dir)
        self.config.check_context(max_len)
        self.max_len = max_len
        # {"l0_qkv": [out, in], "l0_o", "l0_gate_up", "l0_down", ..., "lm_head"}, gains folded in
        linears = linear_weights(self.config, weights)
        vectors = layer_vectors(self.config, weights)  # biases and the gains that can't be folded
        ...  # compile or upload them to the chip

    def step(self, token, position):
        ...  # what ReferenceEngine.step computes, with K/V written to slot `position`

    def describe(self):
        return {"mode": "resident", "weights": "FP16"}


class MyChip(Backend):
    name, label, short = "mychip", "MyChip M.2 NPU", "MyChip"
    link = "PCIe"

    def unavailable(self):
        try:
            import mychip_runtime
        except ImportError:
            return "needs mychip-runtime (pip install mychip-runtime)"
        return None if mychip_runtime.devices() else "no MyChip found"

    def mode(self, params):
        return "resident"

    def load(self, model_dir, context=256, weights="int4", block=8, profile=False, log=print, qat=False):
        return MyChipEngine(model_dir, context)
```

For a fuller example, read `stickllm/backends/openvino/`. It picks resident or streamed
from the model's size, keeps compiled graphs in `backends.CACHE_DIR` under
`backends.cache_key(...)`, calibrates FP16 ranges, quantizes streamed weights, reports
per-stage device time, and reads the stick's temperature.

## Register it

- **From your own package**, so you release on your own schedule: declare an entry
  point, and stickllm finds the backend once your package is installed.

  ```toml
  # pyproject.toml
  [project]
  name = "mychip-stickllm"
  dependencies = ["stickllm @ git+https://github.com/stephenoffer/llm-on-a-stick"]

  [project.entry-points."stickllm.backends"]
  mychip = "mychip_stickllm:MyChip"
  ```

- **In this repository:** add `"mychip": "stickllm.backends.mychip:MyChip"` to `BUILTIN`
  in `stickllm/backends/__init__.py`.

A plugin that fails to import shows up in `stickllm --devices` with the error, and the
apps keep working with the other backends.

## Check it

```bash
stickllm --devices                                  # is it listed, and can it run?
stickllm --check --device mychip                    # the check it has to pass
stickllm --check --device mychip --family gemma3    # one architecture, while you debug it
stickllm --check --device mychip --model qwen3-0.6b # and a real model
```

`--check` writes a tiny random checkpoint of each of the 10 supported architectures (with
numpy; it borrows SmolLM2's tokenizer, a 3 MB download) and loads each through your
`Backend.load`, the way the apps do. Each passes when:

- the logits track the float32 reference at cosine above 0.999, against your own weights
  if you report `effective_linears()`, including after positions are run again with other
  tokens, which is how the chat drops rejected guesses;
- the logits are float32 `[vocab]`;
- `describe()["mode"]` is what `mode()` promised, and `describe()["weights"]` names the
  format;
- `last_pass["stages"]` and `layer_map`'s legend use only stages `stage_labels` names;
- `temperature()` returns a float when `sensor` is set, and `None` when it isn't.

A failure says which of these broke and where. An engine that ignores the new token when
a position runs again, for example, fails with
`logits drift from the reference: cosine 0.19141 at position 8, run again`.

With `--model`, it also runs a real checkpoint: a chat prompt, then the float32 model's
greedy continuation. It prints the worst logit cosine and top-1 agreement against the
same weights in float32 (your arithmetic), against the original float32 checkpoint if
you changed the weights (what quantization costs on top), and seconds per pass.

To run the same check in your package's tests:

```python
# tests/test_mychip.py
import pytest
from stickllm import check

from mychip_stickllm import MyChip


@pytest.fixture(scope="session")
def tokenizers():
    return check.tokenizer_dir()


@pytest.mark.parametrize("family", check.FAMILIES)
def test_mychip_computes_what_the_reference_does(family, tmp_path, tokenizers):
    worst, problems = check.check_backend(MyChip(), check.tiny_checkpoint(family, tmp_path, tokenizers))
    assert not problems
```

In this repository, `pytest tests/test_backends.py -k mychip` runs it for a built-in
backend.

## Make it shine in the demo

| set this | and the demo shows |
|---|---|
| `last_pass["stages"]`, `device_seconds`, `stage_labels` | each pass's time split by stage, and the last pass's breakdown |
| `link` and `describe()["link_bytes"]` | bytes over the link per pass, and link plus host time |
| `sensor` and `temperature()` | a live temperature tile |
| `describe()["layer_map"]` | a grid of which unit runs each matmul, colored by stage |
| `mode` `"streamed"` and `on_layer` calls | a strip that lights each layer as it runs |
| `mode` `"streamed"` | the Weights and Block settings, which `load()` receives |
| `block` above 1 | speculative decoding: guesses checked in the spare slots of each pass |
| `describe()["notes"]` | detail lines under the terminal chat's banner |

## Hardware that would make a good backend

Nobody has written these yet:

- **Intel GPUs and NPUs through OpenVINO.** OpenVINO's GPU and NPU plugins take the same
  graphs as the stick. A backend could subclass `OpenVinoBackend` with
  `device = "GPU"` or `"NPU"`, plus load options of its own: `graph.device_options`
  currently treats every device but the stick as a checker that computes in float32.
- **Hailo-8 and Hailo-8L**, the accelerators in Raspberry Pi's AI kits.
- **The Rockchip RK3588's NPU**, in many single-board computers.
- **Apple's Neural Engine**, through Core ML.
- **Google's Coral Edge TPU**, which runs int8 only and has 8 MB of on-chip memory, so it
  would stream weights the way the stick does.

## Before you open a pull request

- `stickllm --check --device yourbackend` passes on the hardware. Paste its output.
- `stickllm --check --device yourbackend --model KEY` for at least one real model. Paste
  that too.
- `ruff check .` and `pytest` pass.
- Add a row to the hardware table in the README.
