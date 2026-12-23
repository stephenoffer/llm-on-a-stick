# Contributing

Thanks for helping. Bug reports, new models and new hardware backends are all welcome.

## Set up

Without a stick, any Python from 3.10 up works:

```bash
git clone https://github.com/stephenoffer/llm-on-a-stick && cd llm-on-a-stick
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,openvino]"
```

The `openvino` extra brings OpenVINO's CPU plugin, which runs the stick's graphs, so the
OpenVINO tests run too. For the stick itself, run `scripts/myriad/setup.sh` instead: it
makes a Python 3.10 venv and builds OpenVINO 2022.3 with the MYRIAD plugin.

## Check your change

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest
```

The first run downloads SmolLM2 135M and the configs and tokenizers of the registered
models from Hugging Face. `tests/` covers the shared code and runs the backend check on
every backend that can run; `tests/openvino/` holds the OpenVINO backends' own tests,
which run on the stick if one is plugged in, on OpenVINO's CPU plugin if it's
installed, and are skipped otherwise. CI runs both commands on Linux with the CPU
plugin, and `stickllm --check` in a separate install without torch.

`tests/test_examples.py` runs the examples as a reader would, including the backend
plugin's own test; the speculative decoding example needs OpenVINO's CPU plugin and
downloads SmolLM2 360M.

## Where things are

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
| `docs/`, `examples/` | the guides, and examples that run as they are |
| `tests/`, `tests/openvino/` | the shared code's tests and the backend check; the OpenVINO backends' own tests |
| `scripts/` | the reference against transformers on real checkpoints, what quantization costs |
| `scripts/myriad/`, `patches/` | the stick's setup and OpenVINO 2022.3 build with its fixes, benchmarks and probes |

## Adding a model

Add an entry to `MODELS` in `stickllm/models.py`. If its architecture is new, teach
`ModelConfig.from_json` in `stickllm/weights.py` and `ReferenceEngine` about it, and add
it to `FAMILIES` in `stickllm/check.py` (with `tensor_shapes` if its weights are named
differently). `test_families.py` then checks the reference against transformers on it,
and `stickllm --check` holds every backend to the reference on it.
`scripts/check_hf.py --model KEY` checks a real checkpoint against transformers.

## Adding hardware

See [docs/adding-hardware.md](docs/adding-hardware.md): the backend contract, a skeleton,
how to register it from this repository or your own package, and `stickllm --check`,
which it has to pass.

## Pull requests

Say what you changed and why, and paste the test output. If it touches the stick's code
paths, say whether you ran it on a stick; CI can't.
