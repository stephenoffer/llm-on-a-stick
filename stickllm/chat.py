"""Chat formatting, sampling and a multi-turn conversation over a decode engine.

An engine is anything with `max_len` and `step(token, position) -> logits`:
StickLlama on the Neural Compute Stick 2, or CpuLlama. An engine with a `block`
above 1 (StreamedLlama) also has `run(tokens, start) -> logits` for up to
`block` tokens at once, and the prompt is fed to it in chunks of that size.
"""

import datetime
import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChatTemplate:
    """A model's chat format: `turn` has {role} and {content} placeholders."""

    begin: str
    turn: str
    reply: str  # opens the assistant's turn
    end_of_turn: str  # the token the model emits when its turn is over
    system: str  # default system prompt
    system_header: str = ""  # put before every system prompt
    assistant_prefix: str = ""  # put before every earlier assistant turn

    def format(self, turns, system=None):
        """The prompt for (role, text) turns, ending where the assistant speaks next."""
        content = self.system_header + (self.system if system is None else system)
        text = self.begin + self.turn.format(role="system", content=content)
        for role, message in turns:
            prefix = self.assistant_prefix if role == "assistant" else ""
            text += self.turn.format(role=role, content=prefix + message)
        return text + self.reply


CHATML = ChatTemplate(  # SmolLM2
    begin="",
    turn="<|im_start|>{role}\n{content}<|im_end|>\n",
    reply="<|im_start|>assistant\n",
    end_of_turn="<|im_end|>",
    system="You are a helpful AI assistant named SmolLM, trained by Hugging Face",
)
LLAMA3 = ChatTemplate(  # Llama 3.x Instruct, as its tokenizer_config.json template renders it
    begin="<|begin_of_text|>",
    turn="<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>",
    reply="<|start_header_id|>assistant<|end_header_id|>\n\n",
    end_of_turn="<|eot_id|>",
    system="You are a helpful assistant.",
    system_header=f"Cutting Knowledge Date: December 2023\nToday Date: {datetime.date.today():%d %b %Y}\n\n",
)
GRANITE4 = ChatTemplate(  # Granite 4.x with thinking off: ChatML plus an empty <think></think>
    begin="",
    turn=CHATML.turn,
    reply="<|im_start|>assistant\n<think></think>",
    end_of_turn="<|im_end|>",
    system="",
    assistant_prefix="<think></think>",
)


def template_for(tokenizer):
    """The chat template that matches a tokenizer's special tokens."""
    def has(token):
        return tokenizer.token_to_id(token) is not None

    if has("<|eot_id|>"):
        return LLAMA3
    if has("<|im_end|>"):
        return GRANITE4 if has("<think>") else CHATML
    raise ValueError("unknown chat format: the tokenizer has neither <|eot_id|> nor <|im_end|>")


def encode(tokenizer, text):
    """Token ids of `text`; templates spell out their own special tokens."""
    return tokenizer.encode(text, add_special_tokens=False).ids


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

    def __init__(self, engine, tokenizer, system=None, temperature=0.3,
                 top_p=0.9, repetition_penalty=1.1, seed=None, template=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.template = template or template_for(tokenizer)
        self.system = system
        self.temperature = temperature
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.rng = np.random.default_rng(seed)
        self.end_id = tokenizer.token_to_id(self.template.end_of_turn)
        self.turns = []
        self.cached = []  # tokens whose K/V sit in the engine's cache, in order

    def _encode(self, turns):
        return encode(self.tokenizer, self.template.format(turns, self.system))

    def ask(self, text, max_new_tokens=200):
        """Answer `text`, yielding ("prefill", done, total, seconds) per prompt
        chunk run and ("token", new_text, seconds) per generated token. Closing
        the generator mid-reply keeps the reply so far as the assistant's turn."""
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
        try:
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
        finally:  # a reply cut short (the generator closed) still joins the conversation
            self.turns = turns + [("assistant", self.tokenizer.decode(reply))]
