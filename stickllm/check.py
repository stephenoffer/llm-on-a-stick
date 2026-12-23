"""Check a backend against the float32 reference: what `stickllm --check` runs.

A backend is correct when it computes what reference.py computes. check_backend
loads a checkpoint through Backend.load, the way the terminal chat and the demo
do, and compares logits; run_checks does that on a tiny random checkpoint of
every supported architecture, written here with numpy so that no torch is
needed, and optionally on a real model too. tests/test_backends.py runs the
same check on every backend that can run, so a backend in another package
passes exactly the test the built-in ones pass.
"""

import json
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from . import backends
from .reference import ReferenceEngine
from .weights import load_model

# The tiny checkpoints borrow SmolLM2's tokenizer and chat template (vocab 49152),
# so engines that calibrate on chats can run them.
TOKENIZER_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"]

SMALL = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=49152, max_position_embeddings=512, rms_norm_eps=1e-6, rope_theta=10000.0,
             tie_word_embeddings=False)
LONGROPE = {"type": "longrope", "short_factor": [1.0 + 0.1 * i for i in range(6)],
            "long_factor": [2.0 + 0.1 * i for i in range(6)]}  # one per rotated pair: 0.75 * 16 / 2

# name: (model_type, transformers class, config fields), each exercising what sets that architecture apart
FAMILIES = {
    "llama": ("llama", "LlamaForCausalLM",
              dict(rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                 "high_freq_factor": 4.0, "original_max_position_embeddings": 64})),
    "granite": ("granite", "GraniteForCausalLM",
                dict(embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0078125,
                     logits_scaling=8.0)),
    "granite4": ("granitemoehybrid", "GraniteMoeHybridForCausalLM",
                 dict(layer_types=["attention"] * 3, num_local_experts=0, shared_intermediate_size=96,
                      position_embedding_type="rope", embedding_multiplier=12.0, residual_multiplier=0.263,
                      attention_multiplier=0.015625, logits_scaling=4.0, tie_word_embeddings=True)),
    "smollm3": ("smollm3", "SmolLM3ForCausalLM", dict(no_rope_layers=[1, 1, 0], tie_word_embeddings=True, pad_token_id=0)),
    "qwen2": ("qwen2", "Qwen2ForCausalLM", dict(tie_word_embeddings=True)),
    "qwen3": ("qwen3", "Qwen3ForCausalLM", dict(head_dim=32, tie_word_embeddings=True)),  # heads * d != hidden
    "phi3": ("phi3", "Phi3ForCausalLM", dict(sliding_window=1024)),
    "phi4": ("phi3", "Phi3ForCausalLM",
             dict(partial_rotary_factor=0.75, rope_scaling=LONGROPE, original_max_position_embeddings=128,
                  max_position_embeddings=4096, tie_word_embeddings=True)),
    "gemma2": ("gemma2", "Gemma2ForCausalLM",
               dict(head_dim=32, query_pre_attn_scalar=24, attn_logit_softcapping=2.0, final_logit_softcapping=30.0,
                    sliding_window=512, hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True)),
    "gemma3": ("gemma3_text", "Gemma3ForCausalLM",
               dict(head_dim=32, query_pre_attn_scalar=32, sliding_window=512, rope_local_base_freq=10000.0,
                    rope_theta=1e6, rope_scaling={"rope_type": "linear", "factor": 8.0},
                    layer_types=["sliding_attention", "full_attention", "sliding_attention"],
                    hidden_activation="gelu_pytorch_tanh", tie_word_embeddings=True)),
}


def tensor_shapes(config):
    """{name: shape} of the tensors a Hugging Face checkpoint with this config.json holds."""
    c, kind = config, config["model_type"]
    hidden, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    d, ffn = c.get("head_dim") or hidden // heads, c.get("shared_intermediate_size") or c["intermediate_size"]
    shapes = {"model.embed_tokens.weight": (c["vocab_size"], hidden), "model.norm.weight": (hidden,)}
    if not c["tie_word_embeddings"]:
        shapes["lm_head.weight"] = (c["vocab_size"], hidden)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        norms = ["input_layernorm", "post_attention_layernorm"]
        if kind.startswith("gemma"):
            norms += ["pre_feedforward_layernorm", "post_feedforward_layernorm"]
        shapes.update({f"{p}{n}.weight": (hidden,) for n in norms})
        if kind == "phi3":
            shapes[p + "self_attn.qkv_proj.weight"] = ((heads + 2 * kv) * d, hidden)
        else:
            for name, rows in (("q", heads), ("k", kv), ("v", kv)):
                shapes[f"{p}self_attn.{name}_proj.weight"] = (rows * d, hidden)
                if kind == "qwen2":
                    shapes[f"{p}self_attn.{name}_proj.bias"] = (rows * d,)
        shapes[p + "self_attn.o_proj.weight"] = (hidden, heads * d)
        if kind in ("qwen3", "gemma3_text"):
            shapes[p + "self_attn.q_norm.weight"] = shapes[p + "self_attn.k_norm.weight"] = (d,)
        if kind == "phi3":
            shapes.update({p + "mlp.gate_up_proj.weight": (2 * ffn, hidden), p + "mlp.down_proj.weight": (hidden, ffn)})
        elif kind == "granitemoehybrid":
            shapes.update({p + "shared_mlp.input_linear.weight": (2 * ffn, hidden),
                           p + "shared_mlp.output_linear.weight": (hidden, ffn)})
        else:
            shapes.update({p + "mlp.gate_proj.weight": (ffn, hidden), p + "mlp.up_proj.weight": (ffn, hidden),
                           p + "mlp.down_proj.weight": (hidden, ffn)})
    return shapes


def write_safetensors(path, tensors):
    """Write {name: float32 array} as a .safetensors file."""
    header, offset = {}, 0
    for name, array in tensors.items():
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [offset, offset + array.nbytes]}
        offset += array.nbytes
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)  # the format pads the header to 8 bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for array in tensors.values():
            f.write(np.ascontiguousarray(array, np.float32).tobytes())


def tiny_checkpoint(family, out_dir, tokenizer_dir, seed=0):
    """Write a tiny random checkpoint of `family` (a FAMILIES key) to `out_dir`,
    with the tokenizer files from `tokenizer_dir`; return out_dir.

    The weights are large enough that every architecture's quirks show in the
    logits: matrices ~ N(0, 1/inputs) (the embedding N(0, 1)), norm gains near 1
    (near 0 for Gemma, which stores them minus 1), biases ~ N(0, 0.09)."""
    model_type, cls, extra = FAMILIES[family]
    config = dict(SMALL, **extra, model_type=model_type, architectures=[cls])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(config, indent=1))
    rng = np.random.default_rng(seed)
    tensors = {}
    for name, shape in sorted(tensor_shapes(config).items()):
        value = rng.standard_normal(shape)
        if len(shape) == 2:
            value /= 1.0 if "embed" in name else np.sqrt(shape[1])
        elif "norm" in name:
            value = (0.0 if model_type.startswith("gemma") else 1.0) + 0.3 * value
        else:
            value *= 0.3
        tensors[name] = value.astype(np.float32)
    write_safetensors(out_dir / "model.safetensors", tensors)
    for name in TOKENIZER_FILES:
        if (Path(tokenizer_dir) / name).exists():
            (out_dir / name).write_bytes((Path(tokenizer_dir) / name).read_bytes())
    return out_dir


def tokenizer_dir():
    """SmolLM2's tokenizer files, downloaded once (about 3 MB)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(TOKENIZER_REPO, allow_patterns=TOKENIZER_FILES)


# What check_backend runs: a prompt, then positions REWIND.. again with OTHER
# tokens, the way chat.Conversation reuses a cached prefix and drops rejected guesses.
TOKENS = [1, 504, 3967, 12, 9100, 216, 46, 30, 2807, 655, 32, 44, 71]
REWIND, OTHER = 6, [77, 1203, 9, 4410]
CONTEXT, BLOCK = 64, 4
# FP16 arithmetic costs about 1e-3 relative error per op, which leaves the logits'
# direction intact; a real mistake (a wrong mask, rotation or cache slot) costs far more.
COSINE_FLOOR = 0.999
MAX_STAGES = 5  # the demo has a color for five device stages, plus the host


def cosine(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def feed(engine, tokens, start):
    """Logits after each of `tokens` at positions start.., in the largest blocks the engine takes."""
    out = []
    for i in range(0, len(tokens), engine.block):
        chunk = tokens[i:i + engine.block]
        out.extend(engine.run(chunk, start + i, all_logits=True) if engine.block > 1 else [engine.step(chunk[0], start + i)])
    return out


def reference_for(engine, model_dir, context):
    """The float32 reference, multiplying by the weights the engine really uses
    (Engine.effective_linears), so that what is left is the engine's arithmetic."""
    config, weights = load_model(model_dir)
    if not hasattr(engine, "effective_linears"):
        return ReferenceEngine(config, weights, context)
    return ReferenceEngine(engine.config, weights, context, engine.effective_linears())  # its residual scale too


def check_backend(backend, model_dir):
    """Load the checkpoint in `model_dir` on `backend` and compare it with the
    reference; return (worst logit cosine, [what breaks the contract]). Exceptions
    from the backend propagate."""
    engine = backend.load(model_dir, context=CONTEXT, weights="int8", block=BLOCK, profile=True, log=lambda _: None)
    problems = []
    if engine.max_len != CONTEXT or engine.block < 1:
        problems.append(f"max_len {engine.max_len} and block {engine.block}: want {CONTEXT} and at least 1")
    reference = reference_for(engine, model_dir, CONTEXT)
    got = feed(engine, TOKENS, 0) + feed(engine, OTHER, REWIND)
    want = [reference.step(t, p) for p, t in enumerate(TOKENS)] + [reference.step(t, REWIND + i)
                                                                    for i, t in enumerate(OTHER)]
    for logits in got:
        if logits.dtype != np.float32 or logits.shape != (engine.config.vocab,):
            problems.append(f"logits are {logits.dtype} {logits.shape}: want float32 ({engine.config.vocab},)")
            break
    cosines = [cosine(g.astype(np.float32), w) for g, w in zip(got, want)]
    worst = min(cosines)
    if worst <= COSINE_FLOOR:
        at = int(np.argmin(cosines))
        where = f"position {at}" if at < len(TOKENS) else f"position {REWIND + at - len(TOKENS)}, run again"
        problems.append(f"logits drift from the reference: cosine {worst:.5f} at {where}")

    info = engine.describe()
    if info.get("mode") not in backends.MODES:
        problems.append(f"describe()['mode'] is {info.get('mode')!r}: want one of {', '.join(backends.MODES)}")
    elif info["mode"] != backend.mode(0.001):
        problems.append(f"describe()['mode'] is {info['mode']!r} but mode() promised {backend.mode(0.001)!r}")
    if not isinstance(info.get("weights"), str):
        problems.append("describe()['weights'] should name the weight format, e.g. 'FP16'")
    stages = set(backend.stage_labels) - {"host"}
    if len(stages) > MAX_STAGES:
        problems.append(f"stage_labels names {len(stages)} device stages: the demo colors at most {MAX_STAGES}")
    if not set(engine.last_pass.get("stages") or {}) <= stages:
        problems.append(f"last_pass['stages'] has {sorted(set(engine.last_pass['stages']) - stages)}, "
                        "which stage_labels doesn't name")
    for key, value in (info.get("layer_map") or {}).get("legend", {}).items():
        if key not in stages:
            problems.append(f"layer_map's legend has {key!r} ({value}), which stage_labels doesn't name")
    temperature = engine.temperature()
    if backend.sensor and not isinstance(temperature, float):
        problems.append(f"temperature() returned {temperature!r} although sensor is set: want degrees as a float")
    if not backend.sensor and temperature is not None:
        problems.append("temperature() returned a value: set sensor to say what it reads")
    return worst, problems


PROMPT = "Write a haiku about a tiny computer that lives inside a USB stick."


def check_model(backend, model_dir, weights="int4", context=256, block=8, new_tokens=24, log=print, qat=False):
    """Run a real checkpoint on `backend`: a chat prompt, then the float32 model's
    greedy continuation. Returns cosines and top-1 agreement against the reference
    with the engine's own weights ("same_*"), and with the float32 checkpoint
    ("full_*", what quantization costs on top; the same unless changes_weights),
    plus median seconds per pass.
    `qat` as in Backend.load."""
    from .chat import encode, load_chat

    engine = backend.load(model_dir, context=context, weights=weights, block=block, log=log, qat=qat)
    reference = reference_for(engine, model_dir, context)
    full = ReferenceEngine(*load_model(model_dir), context) if hasattr(engine, "effective_linears") else reference
    tokenizer, template = load_chat(model_dir)
    tokens = encode(tokenizer, template.format([("user", PROMPT)]))
    prompt_length = len(tokens)
    got, seconds = [], []
    for start in range(0, len(tokens), engine.block):
        chunk = tokens[start:start + engine.block]
        began = time.perf_counter()
        got.extend(feed(engine, chunk, start))
        seconds.append(time.perf_counter() - began)
    best = [full.step(t, p) for p, t in enumerate(tokens)]
    want = best if full is reference else [reference.step(t, p) for p, t in enumerate(tokens)]
    for position in range(len(tokens), min(len(tokens) + new_tokens, context)):
        token = int(best[-1].argmax())
        tokens.append(token)
        began = time.perf_counter()
        got.append(engine.step(token, position))
        seconds.append(time.perf_counter() - began)
        best.append(full.step(token, position))
        if full is not reference:
            want.append(reference.step(token, position))
    result = {"weights": engine.describe().get("weights"), "seconds_per_pass": float(np.median(seconds)),
              "changes_weights": full is not reference,
              "reply": tokenizer.decode(tokens[prompt_length:])}
    for label, against in (("same", want), ("full", best)):
        cosines = [cosine(g.astype(np.float32), w) for g, w in zip(got, against)]
        result[f"{label}_worst_cosine"] = min(cosines)
        result[f"{label}_mean_cosine"] = float(np.mean(cosines))
        result[f"{label}_top1"] = float(np.mean([g.argmax() == w.argmax() for g, w in zip(got, against)]))
    return result


def run_checks(console, backend, families=None, model=None, weights="int4"):
    """`stickllm --check`: check_backend on the tiny checkpoints of `families`
    (default all), then check_model on MODELS[model] if given. Prints a table;
    returns True if everything passed."""
    from rich.markup import escape
    from rich.table import Table

    families = families or list(FAMILIES)
    console.print(f"Checking the {backend.label} against the float32 reference")
    table = Table()
    for column in ("architecture", "worst cosine", "seconds", "result"):
        table.add_column(column, justify="right" if column in ("worst cosine", "seconds") else "left")
    passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        saved, backends.CACHE_DIR = backends.CACHE_DIR, Path(tmp) / "cache"  # nothing tiny lands in the real cache
        try:
            with console.status("downloading SmolLM2's tokenizer for the tiny checkpoints"):
                tokenizers = tokenizer_dir()
            for family in families:
                with console.status(f"checking {family}"):
                    began = time.perf_counter()
                    try:
                        worst, problems = check_backend(backend, tiny_checkpoint(family, Path(tmp) / family, tokenizers))
                    except Exception as error:  # a crash is a result too: report it and check the next one
                        worst, problems = None, [f"{type(error).__name__}: {error}"]
                    seconds = time.perf_counter() - began
                passed += not problems
                table.add_row(family, "-" if worst is None else f"{worst:.5f}", f"{seconds:.1f}",
                              f"[red]{escape('; '.join(problems))}[/]" if problems else "[green]pass[/]")
        finally:
            backends.CACHE_DIR = saved
    console.print(table)
    console.print(f"{passed} of {len(families)} architectures pass (tiny random checkpoints; "
                  f"cosine above {COSINE_FLOOR} against the reference with the backend's own weights)")
    ok = passed == len(families)
    if model:
        from .models import MODELS, download

        with console.status(f"running {MODELS[model]['name']} on the {backend.label}"):
            r = check_model(backend, download(model), weights, log=lambda m: console.log(m),
                            qat=MODELS[model].get("qat", False))
        console.print(f"{MODELS[model]['name']} ({r['weights']}): {r['seconds_per_pass']:.3f} s per pass")
        console.print(f"  against the same weights in float32: worst cosine {r['same_worst_cosine']:.5f}, "
                      f"top-1 agrees {r['same_top1']:.1%}")
        if r["changes_weights"]:
            console.print(f"  against the float32 checkpoint: mean cosine {r['full_mean_cosine']:.4f}, "
                          f"worst {r['full_worst_cosine']:.4f}, top-1 agrees {r['full_top1']:.1%}")
        console.print(f"  float32 model's reply: {r['reply']!r}", markup=False)
        if r["same_worst_cosine"] <= COSINE_FLOOR:
            console.print(f"[red]worst cosine against the same weights is at or below {COSINE_FLOOR}[/]")
            ok = False
    return ok
