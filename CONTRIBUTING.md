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
OpenVINO tests run too. For the stick itself, run `scripts/setup.sh` instead: it makes a
Python 3.10 venv and builds OpenVINO 2022.3 with the MYRIAD plugin.

## Check your change

```bash
.venv/bin/ruff check .
.venv/bin/python -m pytest
```

The first run downloads SmolLM2 135M and the configs and tokenizers of the registered
models from Hugging Face. Tests that need OpenVINO run on the stick if one is plugged in,
on OpenVINO's CPU plugin if it's installed, and are skipped otherwise. CI runs both
commands on Linux with the CPU plugin.

## Adding a model

Add an entry to `MODELS` in `stickllm/models.py`. If its architecture is new, teach
`ModelConfig.from_json` in `stickllm/weights.py` about it, and add a tiny checkpoint of
it to `tests/families.py` so `test_families.py`, `test_family_engines.py` and
`test_backends.py` cover it. `scripts/check_hf.py --model KEY` checks a real checkpoint
against transformers.

## Adding hardware

See [docs/adding-hardware.md](docs/adding-hardware.md): the backend contract, a skeleton,
how to register it, and the conformance test it has to pass.

## Pull requests

Say what you changed and why, and paste the test output. If it touches the stick's code
paths, say whether you ran it on a stick; CI can't.
