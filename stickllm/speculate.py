"""Speculative decoding: guess a few tokens cheaply, check them in one pass.

A streamed pass costs about the same for one token as for a block of eight:
the time goes into uploading every layer's weights. So a drafter proposes the
next few tokens, the model runs them as one block, and the reply keeps the
longest prefix the model agrees with plus the model's own next token. Greedy
output is exactly what plain decoding gives. With sampling, a drafted token is
accepted with the model's probability for it and otherwise resampled without
it (speculative sampling for a deterministic draft), so the output
distribution is unchanged too.

Drafters take (context, reply, k): the token ids so far, the reply's ids, and
how many tokens to propose. They return up to k token ids.
"""

import numpy as np

from .chat import encode


def ngram_draft(context, k, max_n=3):
    """Prompt lookup: the tokens that followed the latest earlier occurrence of
    the context's last n tokens, longest n first."""
    for n in range(min(max_n, len(context) - 1), 0, -1):
        tail = context[-n:]
        for start in range(len(context) - n - 1, -1, -1):
            if context[start:start + n] == tail:
                return context[start + n:start + n + k]
    return []


class NgramDrafter:
    """Drafts by prompt lookup. Free, and good wherever replies repeat their context."""

    name = "prompt lookup"

    def __call__(self, context, reply, k):
        return ngram_draft(context, k)


class ModelDrafter:
    """Drafts greedily with a small model on the host CPU that shares the target's
    ordinary tokens (its special tokens and chat format may differ).

    It prompts itself with its own chat template, then follows the reply. Its
    cache keeps the longest prefix it has already run, so a rejected guess costs
    nothing to undo.
    """

    def __init__(self, engine, tokenizer, template, name, system=None):
        self.engine, self.tokenizer, self.template, self.name, self.system = engine, tokenizer, template, name, system
        self.turns, self.cached, self.logits = [], [], None

    def begin(self, turns, target_end_id):
        """Start drafting a reply to `turns`; `target_end_id` is the target's end-of-turn id."""
        self.turns, self.target_end_id = turns, target_end_id

    def _run(self, tokens):
        reuse = 0
        while reuse < min(len(tokens) - 1, len(self.cached)) and tokens[reuse] == self.cached[reuse]:
            reuse += 1
        self.cached = tokens[:reuse]
        for token in tokens[reuse:]:
            self.logits = self.engine.step(token, len(self.cached))
            self.cached.append(token)

    def __call__(self, context, reply, k):
        prompt = encode(self.tokenizer, self.template.format(self.turns, self.system))
        tokens = prompt + list(reply)
        k = min(k, self.engine.max_len - len(tokens))
        if k <= 0:
            return []
        self._run(tokens)
        draft = []
        for _ in range(k):
            token = int(np.argmax(self.logits))
            if token in self.template.end_ids:
                draft.append(self.target_end_id)
                break
            draft.append(token)
            self.logits = self.engine.step(token, len(self.cached))
            self.cached.append(token)
        return draft
