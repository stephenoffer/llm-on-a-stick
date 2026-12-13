"""Load a Hugging Face Llama-family checkpoint without torch.

SmolLM2 ships its weights as bfloat16, which numpy has no dtype for, so the
safetensors file is parsed by hand and bf16 is widened to float32 bit-exactly.
"""

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_RAW_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


def load_safetensors(path):
    """Return {name: float32 array} for every tensor in a .safetensors file."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    blob = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
    tensors = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        raw = blob[start:end].view(_RAW_DTYPES[info["dtype"]])
        if info["dtype"] == "BF16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        tensors[name] = raw.astype(np.float32).reshape(info["shape"])
    return tensors


@dataclass(frozen=True)
class LlamaConfig:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    vocab: int
    eps: float
    rope_theta: float
    tie_embeddings: bool

    @property
    def head_dim(self):
        return self.hidden // self.heads

    @classmethod
    def from_json(cls, path):
        c = json.loads(Path(path).read_text())
        if c.get("rope_scaling"):
            raise ValueError("rope_scaling is not supported")
        return cls(
            hidden=c["hidden_size"],
            layers=c["num_hidden_layers"],
            heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"],
            ffn=c["intermediate_size"],
            vocab=c["vocab_size"],
            eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta", 10000.0),
            tie_embeddings=c.get("tie_word_embeddings", False),
        )


def load_model(model_dir):
    """Return (config, weights) for a Llama-family checkpoint directory."""
    model_dir = Path(model_dir)
    config = LlamaConfig.from_json(model_dir / "config.json")
    weights = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        weights.update(load_safetensors(shard))
    if config.tie_embeddings:
        weights.setdefault("lm_head.weight", weights["model.embed_tokens.weight"])
    return config, weights


def rope_cos_sin(position, head_dim, theta):
    """cos/sin rows for one position, in Hugging Face's rotate-half layout."""
    inv_freq = 1.0 / theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim)
    angles = np.concatenate([position * inv_freq] * 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
