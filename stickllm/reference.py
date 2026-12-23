"""Float32 numpy implementation of one decode step: the reference every backend
is checked against, and the engine of the "cpu" backend.

It multiplies by the same folded matrices the device graphs use
(weights.linear_weights), so swapping in dequantized ones measures exactly what
quantization costs on a device.
"""

import numpy as np

from .backends import Engine
from .weights import layer_table, layer_vectors, linear_weights, rope_cos_sin, rope_tables


def rms_norm(x, eps):
    """RMSNorm over the last axis, without the gain (linear_weights folds it into the next matmul)."""
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def rotate_half(x, rotary_dim):
    """Hugging Face's rotate_half on the first `rotary_dim` dimensions, zero past them."""
    half = rotary_dim // 2
    out = np.zeros_like(x)
    out[..., :half] = -x[..., half:rotary_dim]
    out[..., half:rotary_dim] = x[..., :half]
    return out


def activate(gate, kind):
    if kind == "gelu_tanh":  # GELU's tanh approximation, as Gemma uses
        # a numpy float64 constant would turn float32 activations into float64 under numpy 2's promotion rules
        return 0.5 * gate * (1 + np.tanh(np.float32(np.sqrt(2 / np.pi)) * (gate + 0.044715 * gate ** 3)))
    return 0.5 * gate * (1 + np.tanh(0.5 * gate))  # gate * sigmoid(gate), without exp overflow


def softcap(x, cap):
    return cap * np.tanh(x / cap) if cap else x


class ReferenceEngine(Engine):
    def __init__(self, config, weights, max_len, linears=None):
        """`linears` replaces linear_weights(config, weights) in float32, e.g. with
        dequantized matrices; the embedding and per-layer vectors still come from `weights`."""
        config.check_context(max_len)
        self.config = config
        self.max_len = max_len
        self.embed = weights["embed_tokens.weight"]
        self.linears = linears if linears is not None else linear_weights(config, weights, np.float32)
        self.vectors = layer_vectors(config, weights)
        self.tables = rope_tables(config)
        shape = (config.layers, config.kv_heads, max_len, config.head_dim)
        self.k_cache = np.zeros(shape, np.float32)
        self.v_cache = np.zeros(shape, np.float32)

    def step(self, token, position, stats=None):
        """Run one token at `position` and return float32 logits over the vocab.

        If `stats` is a dict, it is updated with the largest |output| of each
        matmul, under the names the device graph gives them, and of the residual
        stream after each layer (l{i}_residual); and l{i}_qkv_in and l{i}_gate_up_in
        sum, per channel, the squares of those matmuls' normalized inputs.
        """
        c, L, V = self.config, self.linears, self.vectors

        def seen(name, output):
            if stats is not None:
                stats[name] = max(stats.get(name, 0.0), float(np.abs(output).max()))

        def normed(name, x):
            x = rms_norm(x, c.residual_eps)
            if stats is not None:
                stats[name] = stats.get(name, 0.0) + x * x
            return x

        if position >= self.max_len:
            raise ValueError(f"position {position} is past max_len {self.max_len}")
        rep, d = c.heads // c.kv_heads, c.head_dim
        h = self.embed[token].astype(np.float32) / np.float32(c.residual_scale)
        for i in range(c.layers):
            qkv = L[f"l{i}_qkv"] @ normed(f"l{i}_qkv_in", h)  # q already carries the attention scale, unless qk_norm
            seen(f"l{i}_qkv", qkv)
            if c.qkv_bias:
                qkv = qkv + V[f"l{i}_qkv_bias"]
            q, k, v = np.split(qkv.reshape(-1, d), [c.heads, c.heads + c.kv_heads])
            if c.qk_norm:
                q = rms_norm(q, c.eps) * V[f"l{i}_q_gain"]
                k = rms_norm(k, c.eps) * V[f"l{i}_k_gain"]
            cos, sin = rope_cos_sin(position, layer_table(c, self.tables, i), d)
            q = q * cos + rotate_half(q, c.rope_dim) * sin
            k = k * cos + rotate_half(k, c.rope_dim) * sin
            self.k_cache[i, :, position] = k
            self.v_cache[i, :, position] = v
            keys = self.k_cache[i, :, : position + 1]
            values = self.v_cache[i, :, : position + 1]
            scores = softcap(q.reshape(c.kv_heads, rep, d) @ keys.transpose(0, 2, 1), c.attn_softcap)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            probs = scores / scores.sum(-1, keepdims=True)
            o = L[f"l{i}_o"] @ (probs @ values).reshape(-1)
            seen(f"l{i}_o", o)
            if c.post_norms:
                o = rms_norm(o, c.eps) * V[f"l{i}_post_attn"]
            h = h + o
            gate, up = np.split(L[f"l{i}_gate_up"] @ normed(f"l{i}_gate_up_in", h), 2)
            seen(f"l{i}_gate_up", np.concatenate([gate, up]))
            down = L[f"l{i}_down"] @ (activate(gate, c.activation) * up)
            seen(f"l{i}_down", down)
            if c.post_norms:
                down = rms_norm(down, c.eps) * V[f"l{i}_post_mlp"]
            h = h + down
            seen(f"l{i}_residual", h)
        logits = L["lm_head"] @ rms_norm(h, c.residual_eps)
        seen("lm_head", logits)
        return softcap(logits, c.final_softcap)

    def describe(self):
        return {"mode": "host", "weights": "float32"}
