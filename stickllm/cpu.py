"""Float32 numpy implementation of one Llama decode step: the reference the
stick is checked against, and the CPU side of the demo's race."""

import numpy as np

from .weights import rope_cos_sin


def rms_norm(x, weight, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * weight


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class CpuLlama:
    def __init__(self, config, weights, max_len):
        self.config = config
        self.max_len = max_len
        self.w = weights
        shape = (config.layers, config.kv_heads, max_len, config.head_dim)
        self.k_cache = np.zeros(shape, np.float32)
        self.v_cache = np.zeros(shape, np.float32)

    def step(self, token, position, stats=None):
        """Run one token at `position` and return float32 logits over the vocab.

        If `stats` is a dict, it is updated with the largest |output| of each
        matmul, under the names graph.py gives them.
        """
        c, w = self.config, self.w

        def seen(name, *outputs):
            if stats is not None:
                stats[name] = max(stats.get(name, 0.0), *(float(np.abs(o).max()) for o in outputs))

        if position >= self.max_len:
            raise ValueError(f"position {position} is past max_len {self.max_len}")
        rep = c.heads // c.kv_heads
        cos, sin = rope_cos_sin(position, c.head_dim, c.rope_theta)
        h = w["model.embed_tokens.weight"][token]
        for i in range(c.layers):
            p = f"model.layers.{i}."
            n = rms_norm(h, w[p + "input_layernorm.weight"], c.eps)
            q = (w[p + "self_attn.q_proj.weight"] @ n).reshape(c.heads, c.head_dim)
            k = (w[p + "self_attn.k_proj.weight"] @ n).reshape(c.kv_heads, c.head_dim)
            v = (w[p + "self_attn.v_proj.weight"] @ n).reshape(c.kv_heads, c.head_dim)
            seen(f"l{i}_qkv", q / np.sqrt(c.head_dim), k, v)  # graph folds the scale into Wq
            q = q * cos + rotate_half(q) * sin
            k = k * cos + rotate_half(k) * sin
            self.k_cache[i, :, position] = k
            self.v_cache[i, :, position] = v
            keys = self.k_cache[i, :, : position + 1]
            values = self.v_cache[i, :, : position + 1]
            scores = q.reshape(c.kv_heads, rep, c.head_dim) @ keys.transpose(0, 2, 1)
            scores /= np.sqrt(c.head_dim)
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            probs = scores / scores.sum(-1, keepdims=True)
            attn = (probs @ values).reshape(c.hidden)
            o = w[p + "self_attn.o_proj.weight"] @ attn
            seen(f"l{i}_o", o)
            h = h + o
            n = rms_norm(h, w[p + "post_attention_layernorm.weight"], c.eps)
            gate = w[p + "mlp.gate_proj.weight"] @ n
            up = w[p + "mlp.up_proj.weight"] @ n
            down = w[p + "mlp.down_proj.weight"] @ (gate / (1 + np.exp(-gate)) * up)
            seen(f"l{i}_gate_up", gate, up)
            seen(f"l{i}_down", down)
            h = h + down
        logits = w["lm_head.weight"] @ rms_norm(h, w["model.norm.weight"], c.eps)
        seen("lm_head", logits)
        return logits
