"""The models stickllm knows, and how to start one on a device."""

from huggingface_hub import snapshot_download

ARENA_SNAPSHOT = "2026-11-22"  # lmarena-ai/leaderboard-dataset, text, overall: 427 models


def _arena(rating, rank):
    return {"rating": rating, "rank": rank}


# Every model but SmolLM2 135M is too big for the stick's 512 MB in FP16, so its
# quantized weights are uploaded layer by layer (stream.py) instead of compiled
# into the blob. `draft` is a smaller model with the same vocabulary that can
# guess tokens for it (speculative decoding); `params` is in billions, the
# embedding included. Repos are the official ones, or ungated mirrors of them.
MODELS = {
    "smollm2-135m": dict(repo="HuggingFaceTB/SmolLM2-135M-Instruct", name="SmolLM2 135M", family="SmolLM2",
                         params=0.135, streamed=False, arena=None, draft=None),
    "smollm2-360m": dict(repo="HuggingFaceTB/SmolLM2-360M-Instruct", name="SmolLM2 360M", family="SmolLM2",
                         params=0.362, streamed=True, arena=None, draft="smollm2-135m"),
    "smollm2-1.7b": dict(repo="HuggingFaceTB/SmolLM2-1.7B-Instruct", name="SmolLM2 1.7B", family="SmolLM2",
                         params=1.71, streamed=True, arena=_arena(1042.0, 406), draft="smollm2-135m"),
    # Google's quantization-aware trained (QAT) checkpoints, open copies: trained for
    # 4-bit Q4_0, they keep their quality at int4, where the originals fall apart.
    "gemma3-270m": dict(repo="unsloth/gemma-3-270m-it-qat", name="Gemma 3 270M", family="Gemma 3",
                        params=0.268, streamed=True, arena=None, draft=None, qat=True),
    "gemma3-1b": dict(repo="unsloth/gemma-3-1b-it-qat", name="Gemma 3 1B", family="Gemma 3",
                      params=1.0, streamed=True, arena=None, draft="gemma3-270m", qat=True),
    "gemma3-4b": dict(repo="unsloth/gemma-3-4b-it-qat", name="Gemma 3 4B", family="Gemma 3",
                      params=3.88, streamed=True, arena=_arena(1290.8, 267), draft="gemma3-270m", qat=True),
    "gemma2-2b": dict(repo="unsloth/gemma-2-2b-it", name="Gemma 2 2B", family="Gemma 2",
                      params=2.61, streamed=True, arena=_arena(1155.8, 353), draft=None),
    "qwen2.5-0.5b": dict(repo="Qwen/Qwen2.5-0.5B-Instruct", name="Qwen2.5 0.5B", family="Qwen2.5",
                         params=0.494, streamed=True, arena=None, draft=None),
    "qwen2.5-1.5b": dict(repo="Qwen/Qwen2.5-1.5B-Instruct", name="Qwen2.5 1.5B", family="Qwen2.5",
                         params=1.54, streamed=True, arena=None, draft="qwen2.5-0.5b"),
    "qwen2.5-3b": dict(repo="Qwen/Qwen2.5-3B-Instruct", name="Qwen2.5 3B", family="Qwen2.5",
                       params=3.09, streamed=True, arena=None, draft="qwen2.5-0.5b"),
    "qwen3-0.6b": dict(repo="Qwen/Qwen3-0.6B", name="Qwen3 0.6B", family="Qwen3",
                       params=0.596, streamed=True, arena=None, draft=None),
    "qwen3-1.7b": dict(repo="Qwen/Qwen3-1.7B", name="Qwen3 1.7B", family="Qwen3",
                       params=2.03, streamed=True, arena=None, draft="qwen3-0.6b"),
    "qwen3-4b": dict(repo="Qwen/Qwen3-4B-Instruct-2507", name="Qwen3 4B Instruct 2507", family="Qwen3",
                     params=4.02, streamed=True, arena=None, draft="qwen3-0.6b"),
    "llama3.2-1b": dict(repo="unsloth/Llama-3.2-1B-Instruct", name="Llama 3.2 1B", family="Llama 3.2",
                        params=1.24, streamed=True, arena=_arena(1054.6, 400), draft=None),
    "llama3.2-3b": dict(repo="unsloth/Llama-3.2-3B-Instruct", name="Llama 3.2 3B", family="Llama 3.2",
                        params=3.21, streamed=True, arena=_arena(1109.5, 372), draft="llama3.2-1b"),
    "tinyllama-1.1b": dict(repo="TinyLlama/TinyLlama-1.1B-Chat-v1.0", name="TinyLlama 1.1B Chat", family="Llama",
                           params=1.10, streamed=True, arena=None, draft=None),
    "phi3-mini": dict(repo="microsoft/Phi-3-mini-4k-instruct", name="Phi-3 Mini 4K", family="Phi-3",
                      params=3.82, streamed=True, arena=_arena(1079.9, 389), draft="tinyllama-1.1b"),
    "phi3.5-mini": dict(repo="microsoft/Phi-3.5-mini-instruct", name="Phi-3.5 Mini", family="Phi-3",
                        params=3.82, streamed=True, arena=None, draft="tinyllama-1.1b"),
    "phi4-mini": dict(repo="microsoft/Phi-4-mini-instruct", name="Phi-4 Mini", family="Phi-4",
                      params=3.84, streamed=True, arena=None, draft=None),
    "smollm3-3b": dict(repo="HuggingFaceTB/SmolLM3-3B", name="SmolLM3 3B", family="SmolLM3",
                       params=3.08, streamed=True, arena=None, draft="llama3.2-1b"),
    "granite4.0-350m": dict(repo="ibm-granite/granite-4.0-350m", name="Granite 4.0 350M", family="Granite 4",
                            params=0.352, streamed=True, arena=None, draft=None),
    "granite4.0-1b": dict(repo="ibm-granite/granite-4.0-1b", name="Granite 4.0 1B", family="Granite 4",
                          params=1.63, streamed=True, arena=None, draft="granite4.0-350m"),
    "granite4.2-3b": dict(repo="ibm-granite/granite-4.2-3b", name="Granite 4.2 3B", family="Granite 4",
                          params=3.4, streamed=True, arena=_arena(1292.6, 264), draft="granite4.0-350m"),
}

DEVICE_LABELS = {
    "MYRIAD": "Neural Compute Stick 2",
    "CPU": "OpenVINO CPU plugin (the stick's graph, as a check)",
    "numpy": "Host CPU (float32 numpy reference)",
}

FILES = ["*.json", "*.safetensors", "*.jinja"]


def download(key, local_only=False):
    """The checkpoint directory of MODELS[key], downloading it unless `local_only`."""
    return snapshot_download(MODELS[key]["repo"], allow_patterns=FILES, local_files_only=local_only)


def load_engine(key, device="MYRIAD", model_dir=None, context=256, weights="int4", block=8,
                profile=False, log=print):
    """Start MODELS[key] on `device`: "MYRIAD" (the stick), another OpenVINO device
    such as "CPU" (runs the stick's graph, to check it), or "numpy" (the reference)."""
    model_dir = model_dir or download(key)
    if device == "numpy":
        from .cpu import CpuLlama
        from .weights import load_model

        return CpuLlama(*load_model(model_dir), max_len=context)
    if MODELS[key]["streamed"]:
        from .stream import StreamedLlama

        return StreamedLlama(model_dir, max_len=context, weight_format=weights, block=block, device=device,
                             log=log, profile=profile, qat=MODELS[key].get("qat", False))
    from .stick import StickLlama

    return StickLlama(model_dir, max_len=context, device=device, log=log, profile=profile)


DRAFTERS = ("off", "lookup", "model")


def load_drafter(key, kind, context=256):
    """A drafter for speculative decoding on MODELS[key], or None for "off":
    "lookup" guesses from the conversation so far (free); "model" runs the
    registry's draft model on the host CPU."""
    from .speculate import ModelDrafter, NgramDrafter

    if kind not in DRAFTERS:
        raise ValueError(f"unknown drafter {kind!r}; choose from {', '.join(DRAFTERS)}")
    if kind == "off":
        return None
    if kind == "lookup":
        return NgramDrafter()
    draft = MODELS[key]["draft"]
    if draft is None:
        raise ValueError(f"{MODELS[key]['name']} has no draft model")
    from .chat import load_chat
    from .cpu import CpuLlama
    from .weights import load_model

    model_dir = download(draft)
    return ModelDrafter(CpuLlama(*load_model(model_dir), max_len=context), *load_chat(model_dir),
                        MODELS[draft]["name"])
