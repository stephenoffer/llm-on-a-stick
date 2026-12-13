"""Load a Hugging Face Llama-family checkpoint without torch.

The weights ship as bfloat16, which numpy has no dtype for, so the safetensors
files are parsed by hand and bf16 is widened to float32 bit-exactly. Tensors are
read when first accessed, so a 3B model never sits in memory twice (as float32
and as folded matrices).

Llama and IBM Granite are supported. Granite is Llama plus four constant
multipliers, all folded into the weights here.
"""

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_RAW_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class Checkpoint(Mapping):
    """{name: float32 array} over .safetensors files, read on each access.

    Assigning a name stores that array instead (load_model uses it for tied and
    scaled embeddings).
    """

    def __init__(self, paths):
        self._index, self._assigned = {}, {}
        for path in paths:
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            header.pop("__metadata__", None)
            blob = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
            self._index.update({name: (blob, info) for name, info in header.items()})

    def __getitem__(self, name):
        if name in self._assigned:
            return self._assigned[name]
        blob, info = self._index[name]
        start, end = info["data_offsets"]
        raw = blob[start:end].view(_RAW_DTYPES[info["dtype"]])
        if info["dtype"] == "BF16":
            raw = (raw.astype(np.uint32) << 16).view(np.float32)
        return raw.astype(np.float32).reshape(info["shape"])

    def __setitem__(self, name, array):
        self._assigned[name] = array

    @property
    def parameter_count(self):
        """Parameters stored in the files (a tied lm_head counts once), from the headers alone."""
        return sum(int(np.prod(info["shape"])) for _, info in self._index.values())

    def __iter__(self):
        return iter(self._index.keys() | self._assigned.keys())

    def __len__(self):
        return len(self._index.keys() | self._assigned.keys())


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
    # Granite's multipliers; Llama's values are the defaults (0 attention_multiplier = 1/sqrt(head_dim))
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float = 0.0
    logits_scaling: float = 1.0

    @classmethod
    def from_json(cls, path):
        c = json.loads(Path(path).read_text())
        if c.get("model_type") not in ("llama", "granite"):
            raise ValueError(f"model_type {c.get('model_type')!r} is not supported: use a Llama or Granite model")
        if c.get("attention_bias") or c.get("mlp_bias"):
            raise ValueError("biased projections are not supported")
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
            embedding_multiplier=c.get("embedding_multiplier", 1.0),
            residual_multiplier=c.get("residual_multiplier", 1.0),
            attention_multiplier=c.get("attention_multiplier", 0.0),
            logits_scaling=c.get("logits_scaling", 1.0),
        )


def load_model(model_dir):
    """Return (config, weights) for a Llama-family checkpoint directory."""
    model_dir = Path(model_dir)
    config = LlamaConfig.from_json(model_dir / "config.json")
    weights = Checkpoint(sorted(model_dir.glob("*.safetensors")))
    embed = weights["model.embed_tokens.weight"]
    if config.tie_embeddings and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = embed
    if config.embedding_multiplier != 1.0:
        embed = embed * config.embedding_multiplier
    weights["model.embed_tokens.weight"] = embed  # read once, kept
    return config, weights


def linear_weights(config, weights, dtype=np.float16):
    """The weight [out, in] of every named MatMul in the decode graph, with the
    RMSNorm gains, the attention scale and Granite's multipliers folded in, and Q/K/V
    and gate/up each fused into one matrix."""
    c, w = config, weights
    linears = {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        linears[f"l{i}_qkv"] = np.concatenate([
            w[p + "self_attn.q_proj.weight"] * (c.attention_multiplier or 1 / np.sqrt(c.head_dim)),
            w[p + "self_attn.k_proj.weight"],
            w[p + "self_attn.v_proj.weight"],
        ]) * w[p + "input_layernorm.weight"]
        linears[f"l{i}_o"] = w[p + "self_attn.o_proj.weight"] * c.residual_multiplier
        linears[f"l{i}_gate_up"] = np.concatenate(
            [w[p + "mlp.gate_proj.weight"], w[p + "mlp.up_proj.weight"]]
        ) * w[p + "post_attention_layernorm.weight"]
        linears[f"l{i}_down"] = w[p + "mlp.down_proj.weight"] * c.residual_multiplier
    linears["lm_head"] = w["lm_head.weight"] * w["model.norm.weight"] / c.logits_scaling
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
