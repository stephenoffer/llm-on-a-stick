"""Tiny random-weight checkpoints of every supported family, written by
transformers itself, so each family's numerics can be checked against Hugging
Face without downloading a real model. They borrow SmolLM2's tokenizer and chat
template (vocab 49152) so the engines' calibration chats run on them."""

import json
import shutil
from pathlib import Path

import numpy as np

SMALL = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=49152, max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=False)
LONGROPE = {"type": "longrope", "short_factor": [1.0 + 0.1 * i for i in range(6)],
            "long_factor": [2.0 + 0.1 * i for i in range(6)]}  # one per rotated pair: 0.75 * 16 / 2

FAMILIES = {
    "llama": ("LlamaConfig", "LlamaForCausalLM",
              dict(rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                 "high_freq_factor": 4.0, "original_max_position_embeddings": 64})),
    "granite": ("GraniteConfig", "GraniteForCausalLM",
                dict(embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0078125,
                     logits_scaling=8.0)),
    "granite4": ("GraniteMoeHybridConfig", "GraniteMoeHybridForCausalLM",
                 dict(layer_types=["attention"] * 3, num_local_experts=0, shared_intermediate_size=96,
                      position_embedding_type="rope", embedding_multiplier=12.0, residual_multiplier=0.263,
                      attention_multiplier=0.015625, logits_scaling=4.0, tie_word_embeddings=True)),
    "smollm3": ("SmolLM3Config", "SmolLM3ForCausalLM", dict(no_rope_layers=[1, 1, 0], tie_word_embeddings=True, pad_token_id=0)),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", dict(tie_word_embeddings=True)),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", dict(head_dim=32, tie_word_embeddings=True)),  # heads * d != hidden
    "phi3": ("Phi3Config", "Phi3ForCausalLM", dict(sliding_window=1024)),
    "phi4": ("Phi3Config", "Phi3ForCausalLM",
             dict(partial_rotary_factor=0.75, rope_scaling=LONGROPE, original_max_position_embeddings=128,
                  max_position_embeddings=4096, tie_word_embeddings=True)),
    "gemma2": ("Gemma2Config", "Gemma2ForCausalLM",
               dict(head_dim=32, query_pre_attn_scalar=24, attn_logit_softcapping=2.0, final_logit_softcapping=30.0,
                    sliding_window=512, hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True)),
    "gemma3": ("Gemma3TextConfig", "Gemma3ForCausalLM",
               dict(head_dim=32, query_pre_attn_scalar=32, sliding_window=512, rope_local_base_freq=10000.0,
                    rope_theta=1e6, rope_scaling={"rope_type": "linear", "factor": 8.0},
                    layer_types=["sliding_attention", "full_attention", "sliding_attention"],
                    hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True)),
}


def build(family, out_dir, tokenizer_dir, seed=0):
    """Write a tiny `family` checkpoint to out_dir (float32 safetensors) and
    return the transformers model, in float32 eval mode."""
    import torch
    import transformers

    config_name, model_name, extra = FAMILIES[family]
    config = getattr(transformers, config_name)(**dict(SMALL, **extra))
    torch.manual_seed(seed)
    model = getattr(transformers, model_name)(config).float().eval()
    rng = np.random.default_rng(seed)
    gemma = family.startswith("gemma")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim == 2:  # matrices, embedding included: big enough that every family's quirks show
                value = rng.standard_normal(param.shape) / np.sqrt(param.shape[1] if "embed" not in name else 1)
            elif "norm" in name:  # gains; Gemma stores them minus 1
                value = (0.0 if gemma else 1.0) + 0.3 * rng.standard_normal(param.shape)
            else:  # biases
                value = 0.3 * rng.standard_normal(param.shape)
            param.copy_(torch.from_numpy(value.astype(np.float32)))
    out_dir = Path(out_dir)
    model.save_pretrained(out_dir, safe_serialization=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        if (Path(tokenizer_dir) / name).exists():
            shutil.copy(Path(tokenizer_dir) / name, out_dir / name)
    return model


def as_vision_language(out_dir):
    """Rewrite a tiny Gemma 3 checkpoint the way Gemma 3 4B ships: the text model's
    config under text_config and its weights under language_model.model."""
    from safetensors.numpy import load_file, save_file

    out_dir = Path(out_dir)
    config = json.loads((out_dir / "config.json").read_text())
    (out_dir / "config.json").write_text(json.dumps({"model_type": "gemma3", "text_config": config}))
    path = out_dir / "model.safetensors"
    tensors = load_file(path)
    save_file({"language_model." + k: v for k, v in tensors.items()}, path)
