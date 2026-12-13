"""The models stickllm knows, and how to start one on a device."""

from huggingface_hub import snapshot_download

ARENA_SNAPSHOT = "2026-11-22"  # lmarena-ai/leaderboard-dataset, text, overall: 427 models

# streamed: too big for the stick's 512 MB in FP16, so quantized weights are
# uploaded layer by layer (stream.py) instead of compiled into the blob.
MODELS = {
    "smollm2-135m": {"repo": "HuggingFaceTB/SmolLM2-135M-Instruct", "name": "SmolLM2 135M Instruct",
                     "streamed": False, "arena": None},
    "llama3.2-1b": {"repo": "unsloth/Llama-3.2-1B-Instruct", "name": "Llama 3.2 1B Instruct",
                    "streamed": True, "arena": {"rating": 1054.6, "rank": 400}},
    "granite4.2-3b": {"repo": "ibm-granite/granite-4.2-3b", "name": "Granite 4.2 3B",
                      "streamed": True, "arena": {"rating": 1292.6, "rank": 264}},
}

DEVICE_LABELS = {
    "MYRIAD": "Neural Compute Stick 2",
    "CPU": "OpenVINO CPU plugin (the stick's graph, as a check)",
    "numpy": "Host CPU (float32 numpy reference)",
}


def download(key, local_only=False):
    """The checkpoint directory of MODELS[key], downloading it unless `local_only`."""
    return snapshot_download(MODELS[key]["repo"], allow_patterns=["*.json", "*.safetensors"],
                             local_files_only=local_only)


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
                             log=log, profile=profile)
    from .stick import StickLlama

    return StickLlama(model_dir, max_len=context, device=device, log=log, profile=profile)
