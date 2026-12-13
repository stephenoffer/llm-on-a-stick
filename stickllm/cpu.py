"""Float32 numpy implementation of one Llama decode step: the reference the
stick is checked against, and the CPU side of the demo's race.

It multiplies by the same folded matrices the device graph uses
(weights.linear_weights), so swapping in quantized ones measures exactly what
quantization costs on the stick.
"""

import numpy as np

from .weights import linear_weights, rope_cos_sin, rope_inv_freq


def rms_norm(x, eps):
    """RMSNorm without the gain, which linear_weights folds into the next matmul."""
    return x / np.sqrt(np.mean(x * x) + eps)


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class CpuLlama:
    def __init__(self, config, weights, max_len, linears=None):
        """`linears` replaces linear_weights(config, weights) in float32, e.g. with
        dequantized matrices; the embedding still comes from `weights`."""
        self.config = config
        self.max_len = max_len
        self.embed = weights["model.embed_tokens.weight"]
        self.linears = linears if linears is not None else linear_weights(config, weights, np.float32)
        self.inv_freq = rope_inv_freq(config)
        shape = (config.layers, config.kv_heads, max_len, config.head_dim)
        self.k_cache = np.zeros(shape, np.float32)
        self.v_cache = np.zeros(shape, np.float32)

    def step(self, token, position, stats=None):
        """Run one token at `position` and return float32 logits over the vocab.

        If `stats` is a dict, it is updated with the largest |output| of each
        matmul, under the names the device graph gives them.
        """
        c, L = self.config, self.linears

        def seen(name, output):
            if stats is not None:
                stats[name] = max(stats.get(name, 0.0), float(np.abs(output).max()))

        if position >= self.max_len:
            raise ValueError(f"position {position} is past max_len {self.max_len}")
        rep, d = c.heads // c.kv_heads, c.head_dim
        cos, sin = rope_cos_sin(position, self.inv_freq)
        h = self.embed[token].astype(np.float32)
        for i in range(c.layers):
            qkv = L[f"l{i}_qkv"] @ rms_norm(h, c.eps)  # q already carries 1/sqrt(head_dim)
            seen(f"l{i}_qkv", qkv)
            q, k, v = np.split(qkv.reshape(-1, d), [c.heads, c.heads + c.kv_heads])
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            self.k_cache[i, :, position] = k
            self.v_cache[i, :, position] = v
            keys = self.k_cache[i, :, : position + 1]
            values = self.v_cache[i, :, : position + 1]
            scores = q.reshape(c.kv_heads, rep, d) @ keys.transpose(0, 2, 1)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            probs = scores / scores.sum(-1, keepdims=True)
            o = L[f"l{i}_o"] @ (probs @ values).reshape(-1)
            seen(f"l{i}_o", o)
            h = h + o
            gate, up = np.split(L[f"l{i}_gate_up"] @ rms_norm(h, c.eps), 2)
            seen(f"l{i}_gate_up", np.concatenate([gate, up]))
            silu = 0.5 * gate * (1 + np.tanh(0.5 * gate))  # gate * sigmoid(gate), without exp overflow
            down = L[f"l{i}_down"] @ (silu * up)
            seen(f"l{i}_down", down)
            h = h + down
        logits = L["lm_head"] @ rms_norm(h, c.eps)
        seen("lm_head", logits)
        return logits
