# Models

23 models from 8 families, from 135M to 4B parameters. Pass the key to `--model`, to
`examples/*.py`, or to `stickllm.models.load_engine`.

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

`stickllm --list` prints the same list, with a column for each accelerator backend and
each model's draft model for speculative decoding.

The LMArena ratings are from the 2026-11-22 text leaderboard, and a blank means the
model isn't on it. Granite 4.2 3B and Gemma 3 4B are the two best-ranked models there
with 4B parameters or fewer.

A resident model stays in the stick's 512 MB as FP16. A streamed one sends its quantized
weights over USB a layer at a time, every pass. Other backends decide for themselves how
to hold a model; the host CPU runs every model in float32.

QAT checkpoints were trained for 4-bit weights, so they keep their quality at int4. Any
streamed model also runs with `--weights int8`, closer to the original at twice the
upload.

Some models cap the context. Gemma 3 270M and 1B keep to their 512-token attention
window, and Phi-3.5 and Phi-4 mini to LongRoPE's original length; stickllm refuses a
longer `--context` for them.

How each family differs from a plain Llama layer, and how the families are checked
against Hugging Face transformers, is in
[How the stick backend works](how-it-works.md#every-popular-small-model). To add a
model, see [CONTRIBUTING.md](../CONTRIBUTING.md#adding-a-model).
