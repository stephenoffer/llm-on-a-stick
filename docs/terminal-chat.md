# Terminal chat

`stickllm` chats in the terminal, with a panel under each reply showing decode speed,
time per token, the context's fill and, where the backend reports them, the device's
temperature and the bytes each pass moves over its link.

```bash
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

In a chat, `/reset` starts a fresh conversation, and `/quit` or Ctrl-D leaves.

## Options

| option | default | what it does |
|---|---|---|
| `--model KEY` | `smollm2-135m` | a model from `--list` or [Models](models.md) |
| `--device NAME` | `auto` | a backend from `--devices`; `auto` picks the first accelerator that can run, else the host CPU |
| `--prompt TEXT` | | answer one prompt and exit |
| `--system TEXT` | the model's own | system prompt |
| `--context N` | 256 | KV cache slots, fixed when the graph compiles |
| `--max-new-tokens N` | 200 | longest reply |
| `--temperature T` | 0.3 | 0 picks the most likely token every time |
| `--top-p P` | 0.9 | nucleus sampling |
| `--seed N` | | for replies you can reproduce |
| `--weights FORMAT` | `int4` | streamed models: `int4`, `int4g<group>` (groups of `<group>` inputs per scale; `int4` is `int4g32`) or `int8` |
| `--block N` | 8 | streamed models: tokens per pass, for prompts and guesses |
| `--draft KIND` | `off` | speculative decoding: `lookup` guesses from the conversation, `model` runs the model's draft model (`--list` shows which have one) on the host CPU. Needs an engine that runs several tokens per pass. |
| `--model-dir PATH` | | a local checkpoint directory instead of a download |
| `--save-svg PATH` | | save the session as an SVG screenshot on exit |
| `--list`, `--devices` | | list the models or the backends and exit |
| `--check` | | check `--device` against the float32 reference and exit; see [Adding hardware](adding-hardware.md#check-it) |
| `--family NAME` | | with `--check`: only this architecture (repeat for more) |
