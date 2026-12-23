"""Chat formatting, sampling and a multi-turn conversation over a decode engine.

The engine comes from a backend (backends.Engine): anything with `max_len` and
`step(token, position) -> logits`, so the chat runs the same on every device. An
engine with a `block` above 1 also has `run(tokens, start, all_logits=False)` for
up to `block` tokens at once: prompts are fed in chunks of that size, and with a
drafter (speculate.py) each decode pass checks several guessed tokens at once.
"""

import datetime
import json
import time
from pathlib import Path

import numpy as np
from jinja2 import nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment


class _Generation(Extension):
    """{% generation %}...{% endgeneration %} marks the assistant's tokens for
    training (SmolLM3); rendering keeps the body as it is, as transformers does."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


def _jinja():
    """The environment transformers renders chat templates in: sandboxed, since
    the template comes from the downloaded checkpoint."""
    def raise_exception(message):
        raise TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, _Generation])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
    return env


class ChatTemplate:
    """A model's own chat template (the Jinja in its tokenizer_config.json or
    chat_template.jinja), rendered as transformers' apply_chat_template does,
    with thinking turned off for the models that have it.

    end_ids are the tokens that end a reply (generation_config.json's eos ids
    and the tokenizer's eos); end_of_turn is the one the template closes an
    assistant turn with.
    """

    def __init__(self, source, tokenizer, bos_token="", eos_token="", end_ids=()):
        self.template = _jinja().from_string(source)
        self.bos_token, self.eos_token = bos_token, eos_token
        self.end_ids = frozenset(end_ids) | ({tokenizer.token_to_id(eos_token)} - {None})
        if not self.end_ids:
            raise ValueError("the model names no end-of-sequence token")
        closing = self.render([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "XYZZY"}], False)
        after = encode(tokenizer, closing[closing.rindex("XYZZY") + 5:])
        self.end_of_turn = next((t for t in after if t in self.end_ids), min(self.end_ids))

    @classmethod
    def from_model(cls, model_dir, tokenizer):
        d = Path(model_dir)

        def read(name):
            return json.loads((d / name).read_text()) if (d / name).exists() else {}

        config = read("tokenizer_config.json")
        source = config.get("chat_template")
        if (d / "chat_template.jinja").exists():
            source = (d / "chat_template.jinja").read_text()
        elif (d / "chat_template.json").exists():
            source = read("chat_template.json")["chat_template"]
        if isinstance(source, list):  # named templates
            source = {t["name"]: t["template"] for t in source}.get("default")
        if not source:
            raise ValueError(f"{d} has no chat template")

        def token(value):
            return (value.get("content") if isinstance(value, dict) else value) or ""

        eos = read("generation_config.json").get("eos_token_id")
        end_ids = eos if isinstance(eos, list) else [eos] if eos is not None else []
        return cls(source, tokenizer, token(config.get("bos_token")), token(config.get("eos_token")), end_ids)

    def render(self, messages, add_generation_prompt=True):
        return self.template.render(messages=messages, add_generation_prompt=add_generation_prompt,
                                    bos_token=self.bos_token, eos_token=self.eos_token, enable_thinking=False)

    def format(self, turns, system=None):
        """The prompt for (role, text) turns, ending where the assistant speaks next.
        With no `system`, the template's own default (if any) applies. A template
        that refuses a system turn (Gemma 2) gets it at the top of the first user turn."""
        messages = [{"role": role, "content": text} for role, text in turns]
        if system is None:
            return self.render(messages)
        try:
            return self.render([{"role": "system", "content": system}] + messages)
        except TemplateError:
            first = dict(messages[0], content=f"{system}\n\n{messages[0]['content']}")
            return self.render([first] + messages[1:])


def load_chat(model_dir):
    """(tokenizer, ChatTemplate) for a checkpoint directory."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    return tokenizer, ChatTemplate.from_model(model_dir, tokenizer)


def encode(tokenizer, text):
    """Token ids of `text`; templates spell out their own special tokens."""
    return tokenizer.encode(text, add_special_tokens=False).ids


def token_probs(logits, temperature, top_p, history=(), repetition_penalty=1.0):
    """(tokens, probs) that sampling draws from: repetition penalty, then
    temperature and nucleus. Greedy (temperature 0) gives the argmax alone."""
    logits = logits.astype(np.float64)
    if repetition_penalty != 1.0 and len(history):
        seen = np.unique(np.asarray(history))
        logits[seen] = np.where(logits[seen] > 0, logits[seen] / repetition_penalty,
                                logits[seen] * repetition_penalty)
    if temperature <= 0:
        return np.array([logits.argmax()]), np.ones(1)
    probs = np.exp((logits - logits.max()) / temperature)
    probs /= probs.sum()
    order = np.argsort(-probs)
    keep = order[: int(np.searchsorted(np.cumsum(probs[order]), top_p)) + 1]
    return keep, probs[keep] / probs[keep].sum()


def sample(logits, rng, temperature, top_p, history=(), repetition_penalty=1.0, draft=None):
    """Pick the next token. With a `draft` token, return it with the probability
    sampling would have picked it, else sample from the rest (speculative
    sampling: the result is distributed exactly as without a draft)."""
    tokens, probs = token_probs(logits, temperature, top_p, history, repetition_penalty)
    if temperature <= 0:
        return int(tokens[0])
    if draft is not None:
        hit = tokens == draft
        if rng.random() < probs[hit].sum():
            return int(draft)
        if hit.any():
            probs = np.where(hit, 0.0, probs) / (1.0 - probs[hit].sum())
    return int(rng.choice(tokens, p=probs))


class Conversation:
    """A chat whose KV cache carries over between turns.

    Every turn the whole conversation is re-tokenized and only the tokens past
    the longest prefix already in the cache are run, which also covers dropping
    the oldest turns once the context is full.
    """

    def __init__(self, engine, tokenizer, template, system=None, temperature=0.3,
                 top_p=0.9, repetition_penalty=1.1, seed=None, drafter=None):
        """`drafter` (see speculate.py) turns on speculative decoding for engines
        that run blocks of tokens; speculation then holds the last turn's counts."""
        self.engine = engine
        self.tokenizer = tokenizer
        self.template = template
        self.system = system
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.rng = np.random.default_rng(seed)
        self.end_ids = template.end_ids
        self.turns = []
        self.cached = []  # tokens whose K/V sit in the engine's cache, in order
        self.drafter = drafter
        self.speculation = {"passes": 0, "drafted": 0, "accepted": 0}

    def _encode(self, turns):
        return encode(self.tokenizer, self.template.format(turns, self.system))

    def ask(self, text, max_new_tokens=200):
        """Answer `text`, yielding ("prefill", done, total, seconds) per prompt
        chunk run and ("token", new_text, seconds, detail) per decode pass that
        finished a character: `seconds` that pass (and any before it that did not)
        took, detail["tokens"] how many tokens they emitted, detail["pieces"] the
        text as (piece, drafted) per token, drafted meaning a guess the model kept,
        and detail["guesses"], detail["kept"] the last pass's guessed token ids and
        how many of them it kept.
        Closing the generator mid-reply keeps the reply so far as the assistant's turn."""
        turns = self.turns + [("user", text)]
        prompt = self._encode(turns)
        while len(prompt) + max_new_tokens > self.engine.max_len and len(turns) > 1:
            turns = turns[2:]  # oldest user/assistant pair
            prompt = self._encode(turns)
        if len(prompt) >= self.engine.max_len:
            raise ValueError(f"message is too long for a {self.engine.max_len}-token context")
        max_new_tokens = min(max_new_tokens, self.engine.max_len - len(prompt))

        reuse = 0
        while reuse < min(len(prompt) - 1, len(self.cached)) and prompt[reuse] == self.cached[reuse]:
            reuse += 1
        self.cached = prompt[:reuse]
        block = getattr(self.engine, "block", 1)
        for position in range(reuse, len(prompt), block):
            chunk = prompt[position:position + block]
            start = time.perf_counter()
            logits = self.engine.run(chunk, position) if block > 1 else self.engine.step(chunk[0], position)
            self.cached.extend(chunk)
            yield "prefill", position + len(chunk) - reuse, len(prompt) - reuse, time.perf_counter() - start

        reply, shown = [], ""
        block = getattr(self.engine, "block", 1)
        speculate = self.drafter is not None and block > 1
        if speculate and hasattr(self.drafter, "begin"):
            self.drafter.begin(turns, self.template.end_of_turn)
        self.speculation = {"passes": 0, "drafted": 0, "accepted": 0}

        def choose(logits, draft=None):
            return sample(logits, self.rng, self.temperature, self.top_p, reply[-64:],
                          self.repetition_penalty, draft)

        pending = {"seconds": 0.0, "tokens": 0, "pieces": []}
        try:
            token = choose(logits)
            while token not in self.end_ids and len(reply) < max_new_tokens:
                before = len(reply)
                reply.append(token)
                room = min(block - 1, max_new_tokens - len(reply), self.engine.max_len - len(self.cached) - 1)
                drafts = self.drafter(self.cached + [token], reply, room)[:room] if speculate and room > 0 else []
                start = time.perf_counter()
                if drafts:
                    passed = self.engine.run([token] + drafts, len(self.cached), all_logits=True)
                else:
                    passed = [self.engine.step(token, len(self.cached))]
                self.cached.append(token)
                emitted, accepted, token = 1, 0, None
                for i, draft in enumerate(drafts):
                    choice = choose(passed[i], draft)
                    if choice != draft:
                        token = choice
                        break
                    accepted += 1
                    if draft in self.end_ids:
                        token = draft
                        break
                    reply.append(draft)
                    self.cached.append(draft)
                    emitted += 1
                if token is None:
                    token = choose(passed[emitted - 1])
                self.speculation["passes"] += 1
                self.speculation["drafted"] += len(drafts)
                self.speculation["accepted"] += accepted
                pending["seconds"] += time.perf_counter() - start
                pending["tokens"] += emitted
                pending["guesses"], pending["kept"] = drafts, accepted
                for index in range(before, len(reply)):
                    text_so_far = self.tokenizer.decode(reply[:index + 1])
                    if not text_so_far.endswith("\ufffd"):  # wait for the rest of a multi-byte character
                        pending["pieces"].append((text_so_far[len(shown):], index > before))
                        shown = text_so_far
                if pending["pieces"]:
                    yield "token", "".join(p for p, _ in pending["pieces"]), pending["seconds"], pending
                    pending = {"seconds": 0.0, "tokens": 0, "pieces": []}
        finally:  # a reply cut short (the generator closed) still joins the conversation
            self.turns = turns + [("assistant", self.tokenizer.decode(reply))]
