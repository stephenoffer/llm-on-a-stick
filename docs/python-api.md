# Python API

Everything the terminal chat and the demo do is available from Python. Install stickllm
into your environment first ([Getting started](getting-started.md#in-your-own-environment)).
stickllm is at version 0.2, so these names may still change.

## Chat

```python
from stickllm.chat import Conversation, load_chat
from stickllm.models import download, load_engine

model_dir = download("qwen3-0.6b")
backend, engine = load_engine("qwen3-0.6b", "auto", model_dir)
conversation = Conversation(engine, *load_chat(model_dir), temperature=0)

for event, *data in conversation.ask("Write a haiku about USB sticks.", max_new_tokens=100):
    if event == "token":
        print(data[0], end="", flush=True)
```

`stickllm.models`:

- `MODELS`: the [models](models.md), by key: Hugging Face `repo`, `name`, `family`,
  `params` in billions, `arena` (LMArena `rating` and `rank`, or `None`) and `draft`
  (the key of its draft model, or `None`).
- `download(key, local_only=False)`: the checkpoint directory, downloaded the first time.
- `load_engine(key, device="auto", model_dir=None, context=256, weights="int4", block=8, profile=False, log=print)`:
  starts the model on a backend, given by name or as a `Backend`, and returns
  `(backend, engine)`. `weights` and `block` apply to streamed models, `profile` makes
  the engine time each stage of a pass, and `log` receives progress messages.
- `load_drafter(key, kind, context=256)`: a drafter for speculative decoding, `kind`
  `"lookup"` or `"model"`, or `None` for `"off"`.

`stickllm.chat`:

- `load_chat(model_dir)`: `(tokenizer, template)`, the model's tokenizer and its own chat
  template.
- `Conversation(engine, tokenizer, template, system=None, temperature=0.3, top_p=0.9, repetition_penalty=1.1, seed=None, drafter=None)`:
  a chat whose KV cache carries over between turns. `system=None` keeps the model's own
  system prompt.
- `Conversation.ask(text, max_new_tokens=200)` yields `("prefill", done, total, seconds)`
  for each chunk of the prompt it runs, then `("token", text, seconds, detail)` as the
  reply grows. `detail["tokens"]` is how many tokens that event covers, and with a
  drafter, `detail["guesses"]` and `detail["kept"]` are the last pass's guesses and how
  many it kept. Closing the generator early keeps the reply so far.
- `Conversation.speculation`: the last reply's `passes`, `drafted` and `accepted` counts.
- `encode(tokenizer, text)` and `template.format(turns, system=None)`, with `turns` as
  `(role, text)` pairs, give the token ids of a prompt; `template.end_ids` are the tokens
  that end a reply.

## Decode steps

An engine is a model loaded on one backend. It holds the KV cache, and its step runs one
token:

```python
import numpy as np

from stickllm.chat import encode, load_chat
from stickllm.models import download, load_engine

model_dir = download("smollm2-135m")
tokenizer, template = load_chat(model_dir)
backend, engine = load_engine("smollm2-135m", "cpu", model_dir)

prompt = encode(tokenizer, template.format([("user", "Hi!")]))
for position, token in enumerate(prompt):
    logits = engine.step(token, position)  # float32 [vocab]
print(tokenizer.decode([int(np.argmax(logits))]))
```

- `engine.step(token, position)` runs one token and returns float32 logits. Running a
  position again overwrites its cache slot, which is how a chat reuses a cached prefix.
- `engine.block` is how many tokens one pass can carry, and
  `engine.run(tokens, start, all_logits=False)` runs that many at once.
- `engine.max_len` is the number of cache slots, and `engine.config` the model's
  `ModelConfig`.
- `engine.describe()` says how the backend holds the model (`mode`, `weights` and more).
- `engine.last_pass` is what the backend reports about the last pass, such as `seconds`,
  `tokens` and, when loaded with `profile=True`, device time per stage. It is empty on
  backends that report nothing, such as `cpu`.
- `engine.temperature()` reads the device's temperature, if its backend has a sensor.

## Backends

`stickllm.backends`:

- `backends()`: every backend, `{name: Backend}`, the built-in ones and installed plugins.
- `get(name)`: one backend, or with `"auto"` the first accelerator that can run, else the
  host CPU. Raises `ValueError` if it's unknown or can't run here.
- `Backend.unavailable()`: `None` if it can run here, else the reason.
- `Backend.load(model_dir, ...)`: what `load_engine` calls.

`stickllm.check`, the check behind `stickllm --check`:

- `check_backend(backend, model_dir)`: `(worst_cosine, problems)` for a backend on one
  checkpoint; `problems` is empty when it passes.
- `tiny_checkpoint(family, out_dir, tokenizer_dir)`: writes a tiny random checkpoint of
  an architecture in `FAMILIES`, for `check_backend`. `tokenizer_dir()` downloads the
  tokenizer it borrows.

[Adding hardware](adding-hardware.md) covers the `Backend` and `Engine` classes in full.
The [examples](../examples/) put these together.
