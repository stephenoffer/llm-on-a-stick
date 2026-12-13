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
    head_dim: int
    ffn: int
    vocab: int
    eps: float
    rope_theta: float
    tie_embeddings: bool
    rope_scaling: tuple = ()  # Llama 3's ("factor", ...) pairs, sorted; empty for plain RoPE

    @classmethod
    def from_json(cls, path):
        c = json.loads(Path(path).read_text())
        scaling = c.get("rope_scaling") or {}
        kind = scaling.get("rope_type", scaling.get("type", "default"))
        if kind not in ("default", "llama3"):
            raise ValueError(f"rope_scaling type {kind!r} is not supported")
        keys = ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings")
        return cls(
            hidden=c["hidden_size"],
            layers=c["num_hidden_layers"],
            heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"],
            head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
            ffn=c["intermediate_size"],
            vocab=c["vocab_size"],
            eps=c["rms_norm_eps"],
            rope_theta=c.get("rope_theta", 10000.0),
            tie_embeddings=c.get("tie_word_embeddings", False),
            rope_scaling=tuple((k, float(scaling[k])) for k in keys) if kind == "llama3" else (),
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


def linear_weights(config, weights, dtype=np.float16):
    """The weight [out, in] of every named MatMul in the decode graph, with the
    RMSNorm gains and the 1/sqrt(head_dim) attention scale folded in, and Q/K/V
    and gate/up each fused into one matrix."""
    c, w = config, weights
    linears = {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        linears[f"l{i}_qkv"] = np.concatenate([
            w[p + "self_attn.q_proj.weight"] / np.sqrt(c.head_dim),
            w[p + "self_attn.k_proj.weight"],
            w[p + "self_attn.v_proj.weight"],
        ]) * w[p + "input_layernorm.weight"]
        linears[f"l{i}_o"] = w[p + "self_attn.o_proj.weight"]
        linears[f"l{i}_gate_up"] = np.concatenate(
            [w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]]
        ) * w[p + "post_attention_layernorm.weight"]
        linears[f"l{i}_down"] = w[p + "mlp.down_proj.weight"]
    linears["lm_head"] = w["lm_head.weight"] * w["model.norm.weight"]
    return {name: np.ascontiguousarray(m, dtype=dtype) for name, m in linears.items()}


def rope_inv_freq(config):
    """RoPE inverse frequencies, with Llama 3's long-context rescaling if the config has it."""
    d = config.head_dim
    inv_freq = 1.0 / config.rope_theta ** (np.arange(0, d, 2, dtype=np.float64) / d)
    if not config.rope_scaling:
        return inv_freq
    s = dict(config.rope_scaling)
    factor, old_len = s["factor"], s["original_max_position_embeddings"]
    low, high = s["low_freq_factor"], s["high_freq_factor"]
    wavelen = 2 * np.pi / inv_freq
    scaled = np.where(wavelen > old_len / low, inv_freq / factor, inv_freq)
    smooth = (old_len / wavelen - low) / (high - low)
    medium = (wavelen >= old_len / high) & (wavelen <= old_len / low)
    return np.where(medium, (1 - smooth) * scaled / factor + smooth * scaled, scaled)


def rope_cos_sin(position, inv_freq):
    """cos/sin rows for one position, in Hugging Face's rotate-half layout."""
    angles = np.concatenate([position * inv_freq] * 2)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
