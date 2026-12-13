"""Load a Hugging Face decoder-only checkpoint without torch, and fold it into
the few tensors the engines run.

The weights ship as bfloat16, which numpy has no dtype for, so the safetensors
files are parsed by hand and bf16 is widened to float32 bit-exactly. Tensors are
read when first accessed, so a 3B model never sits in memory twice (as float32
and as folded matrices).

Every supported family is a pre-norm transformer with grouped-query attention,
RoPE and a gated MLP; ModelConfig records how each one departs from Llama:

  Llama, SmolLM2/3, TinyLlama   the baseline (SmolLM3 skips RoPE on every 4th layer)
  Granite 3/4                   four constant multipliers, folded into the weights
  Qwen2.5                       biases on Q, K and V
  Qwen3                         RMSNorm on each query and key head
  Phi-3/3.5/4-mini              fused QKV and gate/up weights, LongRoPE, partial RoPE
  Gemma 2/3                     GELU, gains stored minus one, extra norms after
                                attention and the MLP, a scaled embedding; Gemma 2
                                soft-caps scores and logits, Gemma 3 normalizes
                                query and key heads and gives local layers their own RoPE
"""

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

_RAW_DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class Checkpoint(Mapping):
    """{name: float32 array} over .safetensors files, read on each access.

    Only names under `prefix` are kept, without it, plus lm_head.weight.
    Assigning a name stores that array instead (load_model uses it for tied and
    scaled embeddings).
    """

    def __init__(self, paths, prefix=""):
        self._index, self._assigned = {}, {}
        for path in paths:
            with open(path, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            header.pop("__metadata__", None)
            blob = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + header_len)
            for name, info in header.items():
                if name.startswith(prefix):
                    self._index[name[len(prefix):]] = (blob, info)
                elif name == "lm_head.weight":
                    self._index[name] = (blob, info)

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


FAMILIES = ("llama", "granite", "granitemoehybrid", "smollm3", "qwen2", "qwen3", "phi3", "gemma2", "gemma3_text",
            "gemma3")


@dataclass(frozen=True)
class ModelConfig:
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    eps: float
    rope_theta: float
    rope_scaling: tuple = ()  # sorted (key, value) pairs of the checkpoint's rope_scaling; lists become tuples
    # Granite's multipliers; Llama's values are the defaults (0 attention_multiplier = 1/sqrt(head_dim))
    embedding_multiplier: float = 1.0
    residual_multiplier: float = 1.0
    attention_multiplier: float = 0.0
    logits_scaling: float = 1.0
    qkv_bias: bool = False  # Qwen2.5
    qk_norm: bool = False  # Qwen3, Gemma 3: RMSNorm with a gain on each query and key head
    post_norms: bool = False  # Gemma: RMSNorm with a gain on the attention and MLP outputs
    norm_offset: float = 0.0  # Gemma stores every RMSNorm gain minus 1
    activation: str = "silu"  # or "gelu_tanh"
    attn_softcap: float = 0.0  # Gemma 2: scores become cap * tanh(scores / cap)
    final_softcap: float = 0.0  # and so do the logits
    rotary_dim: int = 0  # dimensions of each head that RoPE turns; 0 means all of them
    layer_rope: tuple = ()  # per layer: 0 global RoPE, 1 local RoPE (Gemma 3), -1 none (SmolLM3); () is all 0
    rope_local_theta: float = 0.0
    sliding_window: int = 0  # the shortest attention window of any layer; 0 when there is none
    original_max_position: int = 0  # LongRoPE's pretraining context
    max_position: int = 0
    layout: str = "llama"  # weight names: "llama", "phi3" (fused qkv and gate_up) or "granitemoehybrid"
    prefix: str = "model."  # where the decoder's weights sit in the checkpoint
    # The engines may carry the residual stream divided by this (a power of two), to
    # keep it inside FP16: Gemma 3's reaches 1e5. Every norm that reads the stream
    # then uses residual_eps = eps / scale**2, which makes the division exact, since
    # RMSNorm(x / s) with eps / s**2 is RMSNorm(x) with eps. See fold_residual_scale.
    residual_scale: float = 1.0

    @property
    def residual_eps(self):
        return self.eps / self.residual_scale ** 2

    @property
    def rope_dim(self):
        return self.rotary_dim or self.head_dim

    @classmethod
    def from_json(cls, path):
        top = json.loads(Path(path).read_text())
        c = top.get("text_config", top)  # Gemma 3 4B is a vision-language checkpoint
        kind = c.get("model_type") or top.get("model_type")
        if kind not in FAMILIES:
            raise ValueError(f"model_type {kind!r} is not supported; supported: {', '.join(FAMILIES)}")
        if c.get("mlp_bias") or (c.get("attention_bias") and kind != "qwen2"):
            raise ValueError("biased projections are only supported on Q, K and V (Qwen2.5)")
        if kind == "granitemoehybrid":
            if c.get("num_local_experts") or set(c.get("layer_types") or ["attention"]) != {"attention"}:
                raise ValueError("only attention-only Granite 4 models (no Mamba layers, no experts) are supported")
        heads, layers = c["num_attention_heads"], c["num_hidden_layers"]
        head_dim = c.get("head_dim") or c["hidden_size"] // heads
        scaling = c.get("rope_scaling") or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if rope_type == "su":
            rope_type = "longrope"
        if rope_type not in ("default", "llama3", "linear", "longrope"):
            raise ValueError(f"rope_scaling type {rope_type!r} is not supported")
        scaling = dict(scaling, rope_type=rope_type) if scaling else {}
        gemma = kind.startswith("gemma")
        layer_types = c.get("layer_types") or []
        if kind in ("gemma3", "gemma3_text"):
            if not layer_types:
                pattern = c.get("sliding_window_pattern", 6)
                layer_types = ["sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(layers)]
            layer_rope = tuple(1 if t == "sliding_attention" else 0 for t in layer_types)
        elif kind == "smollm3":
            layer_rope = tuple(0 if use else -1 for use in c.get("no_rope_layers", [1] * layers))
        elif kind == "granitemoehybrid" and c.get("position_embedding_type", "rope") != "rope":
            layer_rope = (-1,) * layers
        else:
            layer_rope = ()
        windowed = gemma or kind == "phi3" or c.get("use_sliding_window")
        return cls(
            hidden=c["hidden_size"],
            layers=layers,
            heads=heads,
            kv_heads=c.get("num_key_value_heads") or heads,
            head_dim=head_dim,
            ffn=c.get("shared_intermediate_size") or c["intermediate_size"],
            vocab=c["vocab_size"],
            eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=c.get("rope_theta", 10000.0),
            rope_scaling=tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in scaling.items())),
            embedding_multiplier=c.get("embedding_multiplier", c["hidden_size"] ** 0.5 if gemma else 1.0),
            residual_multiplier=c.get("residual_multiplier", 1.0),
            attention_multiplier=c.get("attention_multiplier", c["query_pre_attn_scalar"] ** -0.5 if gemma else 0.0),
            logits_scaling=c.get("logits_scaling", 1.0),
            qkv_bias=kind == "qwen2",
            qk_norm=kind in ("qwen3", "gemma3", "gemma3_text"),
            post_norms=gemma,
            norm_offset=1.0 if gemma else 0.0,
            activation="gelu_tanh" if gemma else "silu",
            attn_softcap=c.get("attn_logit_softcapping") or 0.0,
            final_softcap=c.get("final_logit_softcapping") or 0.0,
            rotary_dim=int(head_dim * c.get("partial_rotary_factor", 1.0)) if kind == "phi3" else 0,
            layer_rope=layer_rope if any(layer_rope) else (),
            rope_local_theta=c.get("rope_local_base_freq", 0.0) if kind in ("gemma3", "gemma3_text") else 0.0,
            sliding_window=(c.get("sliding_window") or 0) if windowed else 0,
            original_max_position=c.get("original_max_position_embeddings", 0),
            max_position=c.get("max_position_embeddings", 0),
            layout=kind if kind in ("phi3", "granitemoehybrid") else "llama",
            prefix="language_model.model." if "text_config" in top else "model.",
        )

    def check_context(self, max_len):
        """Refuse a context the engines would get wrong."""
        if self.sliding_window and max_len > self.sliding_window:
            raise ValueError(f"context {max_len} is longer than the model's {self.sliding_window}-token attention window")
        if dict(self.rope_scaling).get("rope_type") == "longrope" and max_len > self.original_max_position:
            raise ValueError(f"context {max_len} needs LongRoPE's long factors; keep it within {self.original_max_position}")


def fold_residual_scale(config, scale, linears):
    """The config for a residual stream divided by `scale`, with the matmuls that
    write into it (o and down, unless post-norms do) divided in place to match.
    Recompute layer_vectors from the returned config; divide embeddings by `scale`."""
    if not config.post_norms:
        for i in range(config.layers):
            for name in ("o", "down"):
                linears[f"l{i}_{name}"] *= np.asarray(1 / scale, linears[f"l{i}_{name}"].dtype)
    return replace(config, residual_scale=config.residual_scale * scale)


def load_model(model_dir):
    """Return (config, weights) for a checkpoint directory. `weights` maps the
    decoder's names without their prefix ("embed_tokens.weight", "layers.0...",
    "norm.weight", "lm_head.weight") to float32 arrays."""
    model_dir = Path(model_dir)
    config = ModelConfig.from_json(model_dir / "config.json")
    weights = Checkpoint(sorted(model_dir.glob("*.safetensors")), config.prefix)
    embed = weights["embed_tokens.weight"]
    if "lm_head.weight" not in weights:  # tied, whatever the config says
        weights["lm_head.weight"] = embed
    if config.embedding_multiplier != 1.0:
        embed = embed * np.float32(config.embedding_multiplier)
    weights["embed_tokens.weight"] = embed  # read once, kept
    return config, weights


def _layer_names(config):
    """Where each layer keeps its weights: q/k/v and gate/up name one tensor each
    in the fused (phi3) layout."""
    if config.layout == "phi3":
        return {"qkv": "self_attn.qkv_proj", "gate_up": "mlp.gate_up_proj", "down": "mlp.down_proj"}
    if config.layout == "granitemoehybrid":
        return {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
                "gate_up": "shared_mlp.input_linear", "down": "shared_mlp.output_linear"}
    return {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
            "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def attention_scale(config):
    return config.attention_multiplier or 1 / np.sqrt(config.head_dim)


def _gain(config, weights, name):
    return weights[name] + np.float32(config.norm_offset)


def input_gains(config, weights, layer):
    """The RMSNorm gains on the inputs of `layer`'s qkv and gate_up, float32 [hidden]."""
    p = f"layers.{layer}."
    pre_mlp = "pre_feedforward_layernorm" if config.post_norms else "post_attention_layernorm"
    return {"qkv": _gain(config, weights, p + "input_layernorm.weight"),
            "gate_up": _gain(config, weights, p + pre_mlp + ".weight")}


def layer_linears(config, weights, layer, fold_gains=True):
    """`layer`'s qkv, o, gate_up and down weights [out, in], float32, as linear_weights
    folds them; without fold_gains, qkv and gate_up leave out input_gains."""
    c, w, names, p = config, weights, _layer_names(config), f"layers.{layer}."
    if "qkv" in names:
        qkv = w[p + names["qkv"] + ".weight"].copy()
    else:
        qkv = np.concatenate([w[p + names[k] + ".weight"] for k in "qkv"])
    qkv[: c.heads * c.head_dim] *= np.float32(1.0 if c.qk_norm else attention_scale(c))  # else on the query gain
    if "gate_up" in names:
        gate_up = w[p + names["gate_up"] + ".weight"]
    else:
        gate_up = np.concatenate([w[p + names["gate"] + ".weight"], w[p + names["up"] + ".weight"]])
    out_scale = np.float32(1.0 if c.post_norms else c.residual_multiplier / c.residual_scale)  # post_norms: on their gains
    gains = input_gains(c, w, layer) if fold_gains else {"qkv": 1, "gate_up": 1}
    return {"qkv": qkv * gains["qkv"], "o": w[p + "self_attn.o_proj.weight"] * out_scale,
            "gate_up": gate_up * gains["gate_up"], "down": w[p + names["down"] + ".weight"] * out_scale}


def linear_weights(config, weights, dtype=np.float16):
    """The weight [out, in] of every named MatMul in the decode graph, with the
    RMSNorm gains, the attention scale and Granite's multipliers folded in, and Q/K/V
    and gate/up each fused into one matrix."""
    c, w = config, weights
    linears = {f"l{i}_{name}": m for i in range(c.layers) for name, m in layer_linears(c, w, i).items()}
    linears["lm_head"] = w["lm_head.weight"] * w_gain(c, w, "norm.weight") / np.float32(c.logits_scaling)
    return {name: np.ascontiguousarray(m, dtype=dtype) for name, m in linears.items()}


def w_gain(config, weights, name):
    """An RMSNorm gain as a row to multiply a weight's input columns by."""
    return _gain(config, weights, name)[None, :]


def layer_vectors(config, weights):
    """The per-layer vectors some families add, float32, by name:
    l{i}_qkv_bias [rows * head_dim] (query part scaled like the query weights),
    l{i}_q_gain and l{i}_k_gain [head_dim] (query gain carries the attention scale),
    l{i}_post_attn and l{i}_post_mlp [hidden] (carry the residual multiplier and scale)."""
    c, w = config, weights
    vectors = {}
    for i in range(c.layers):
        p = f"layers.{i}."
        if c.qkv_bias:
            bias = np.concatenate([w[p + f"self_attn.{k}_proj.bias"] for k in "qkv"])
            bias[: c.heads * c.head_dim] *= np.float32(attention_scale(c))
            vectors[f"l{i}_qkv_bias"] = bias
        if c.qk_norm:
            vectors[f"l{i}_q_gain"] = _gain(c, w, p + "self_attn.q_norm.weight") * np.float32(attention_scale(c))
            vectors[f"l{i}_k_gain"] = _gain(c, w, p + "self_attn.k_norm.weight")
        if c.post_norms:
            m = np.float32(c.residual_multiplier / c.residual_scale)
            vectors[f"l{i}_post_attn"] = _gain(c, w, p + "post_attention_layernorm.weight") * m
            vectors[f"l{i}_post_mlp"] = _gain(c, w, p + "post_feedforward_layernorm.weight") * m
    return vectors


def rope_tables(config):
    """[(inv_freq, scale)] for the global RoPE and, if the model has one, the local
    one; `scale` multiplies cos and sin (LongRoPE's attention factor)."""
    c = config
    d = c.rope_dim
    exponents = np.arange(0, d, 2, dtype=np.float64) / d
    inv_freq = 1.0 / c.rope_theta ** exponents
    s = dict(c.rope_scaling)
    kind, scale = s.get("rope_type", "default"), 1.0
    if kind == "linear":
        inv_freq = inv_freq / s["factor"]
    elif kind == "longrope":  # contexts within the pretraining length use the short factors
        inv_freq = 1.0 / (np.array(s["short_factor"], np.float64) * c.rope_theta ** exponents)
        factor = c.max_position / c.original_max_position if c.original_max_position else s.get("factor", 1.0)
        scale = s.get("attention_factor") or (
            np.sqrt(1 + np.log(factor) / np.log(c.original_max_position)) if factor > 1 else 1.0)
    elif kind == "llama3":
        factor, old_len = s["factor"], s["original_max_position_embeddings"]
        low, high = s["low_freq_factor"], s["high_freq_factor"]
        wavelen = 2 * np.pi / inv_freq
        scaled = np.where(wavelen > old_len / low, inv_freq / factor, inv_freq)
        smooth = (old_len / wavelen - low) / (high - low)
        medium = (wavelen >= old_len / high) & (wavelen <= old_len / low)
        inv_freq = np.where(medium, (1 - smooth) * scaled / factor + smooth * scaled, scaled)
    tables = [(inv_freq, scale)]
    if c.rope_local_theta:
        tables.append((1.0 / c.rope_local_theta ** exponents, 1.0))
    return tables


def rope_cos_sin(position, table, head_dim):
    """cos/sin rows [head_dim] for one position, in Hugging Face's rotate-half
    layout; dimensions past the rotary part get cos 1 and sin 0. `table` is one
    of rope_tables(), or None for a layer without RoPE."""
    cos, sin = np.ones(head_dim, np.float32), np.zeros(head_dim, np.float32)
    if table is not None:
        inv_freq, scale = table
        angles = np.concatenate([position * inv_freq] * 2)
        cos[: angles.size], sin[: angles.size] = np.cos(angles) * scale, np.sin(angles) * scale
    return cos, sin


def layer_table(config, tables, layer):
    """The RoPE table layer `layer` uses, or None."""
    kind = config.layer_rope[layer] if config.layer_rope else 0
    return None if kind < 0 else tables[kind]


def rotate_half_matrix(head_dim, rotary_dim=None):
    """R with x @ R == rotate_half(x) on the first `rotary_dim` dimensions and 0 past them."""
    half = (rotary_dim or head_dim) // 2
    r = np.zeros((head_dim, head_dim), np.float32)
    r[np.arange(half) + half, np.arange(half)] = -1.0
    r[np.arange(half), np.arange(half) + half] = 1.0
    return r
