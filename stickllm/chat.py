"""Chat formatting, sampling and a multi-turn conversation over a decode engine.

An engine is anything with `max_len` and `step(token, position) -> logits`:
StickLlama on the Neural Compute Stick 2, or CpuLlama.
"""

import time

import numpy as np

DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
END_OF_TURN = "<|im_end|>"


def format_prompt(turns, system=DEFAULT_SYSTEM):
    """SmolLM2's ChatML template for (role, text) turns, ready for the assistant."""
    text = f"<|im_start|>system\n{system}{END_OF_TURN}\n"
    for role, content in turns:
        text += f"<|im_start|>{role}\n{content}{END_OF_TURN}\n"
    return text + "<|im_start|>assistant\n"


def sample(logits, rng, temperature, top_p, history=(), repetition_penalty=1.0):
    """Pick the next token: repetition penalty, then temperature and nucleus sampling."""
    logits = logits.astype(np.float64)
    if repetition_penalty != 1.0 and len(history):
        seen = np.unique(np.asarray(history))
        logits[seen] = np.where(logits[seen] > 0, logits[seen] / repetition_penalty,
                                logits[seen] * repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax())
    probs = np.exp((logits - logits.max()) / temperature)
    probs /= probs.sum()
    order = np.argsort(-probs)
    keep = order[: int(np.searchsorted(np.cumsum(probs[order]), top_p)) + 1]
    return int(rng.choice(keep, p=probs[keep] / probs[keep].sum()))


class Conversation:
    """A chat whose KV cache carries over between turns.

    Every turn the whole conversation is re-tokenized and only the tokens past
    the longest prefix already in the cache are run, which also covers dropping
    the oldest turns once the context is full.
    """

    def __init__(self, engine, tokenizer, system=DEFAULT_SYSTEM, temperature=0.3,
                 top_p=0.9, repetition_penalty=1.1, seed=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.system = system
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.rng = np.random.default_rng(seed)
        self.end_id = tokenizer.token_to_id(END_OF_TURN)
        self.turns = []
        self.cached = []  # tokens whose K/V sit in the engine's cache, in order

    def _encode(self, turns):
        return self.tokenizer.encode(format_prompt(turns, self.system)).ids

    def ask(self, text, max_new_tokens=200):
        """Answer `text`, yielding ("prefill", done, total, seconds) per prompt
        token run and ("token", new_text, seconds) per generated token."""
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
        for position in range(reuse, len(prompt)):
            start = time.perf_counter()
            logits = self.engine.step(prompt[position], position)
            self.cached.append(prompt[position])
            yield "prefill", position - reuse + 1, len(prompt) - reuse, time.perf_counter() - start

        reply, shown = [], ""
        for _ in range(max_new_tokens):
            token = sample(logits, self.rng, self.temperature, self.top_p,
                           reply[-64:], self.repetition_penalty)
            if token == self.end_id:
                break
            reply.append(token)
            start = time.perf_counter()
            logits = self.engine.step(token, len(self.cached))
            self.cached.append(token)
            seconds = time.perf_counter() - start
            text_so_far = self.tokenizer.decode(reply)
            if not text_so_far.endswith("\ufffd"):  # wait for the rest of a multi-byte character
                yield "token", text_so_far[len(shown):], seconds
                shown = text_so_far
        self.turns = turns + [("assistant", self.tokenizer.decode(reply))]
