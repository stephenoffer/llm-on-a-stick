"""Speculative decoding may change how many passes a reply takes, never the reply."""

import numpy as np
import pytest
from stickllm.chat import Conversation, load_chat, sample, token_probs
from stickllm.reference import ReferenceEngine
from stickllm.speculate import ModelDrafter, NgramDrafter, ngram_draft
from stickllm.weights import load_model

PROMPT = "Repeat this sentence twice: the quick brown fox jumps over the lazy dog."


def test_ngram_draft_follows_the_latest_match():
    assert ngram_draft([1, 2, 3, 9, 1, 2, 3, 7, 5, 1, 2, 3], 3) == [7, 5, 1]
    assert ngram_draft([8, 1, 2, 8], 4) == [1, 2, 8]  # falls back to the last token alone
    assert ngram_draft([4, 5, 6], 2) == []


def test_sampling_with_a_draft_keeps_the_distribution():
    rng = np.random.default_rng(0)
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    tokens, probs = token_probs(logits, 1.0, 1.0)
    want = np.zeros(4)
    want[tokens] = probs
    trials = 20000
    for draft in (None, 0, 2, 3):
        got = np.bincount([sample(logits, rng, 1.0, 1.0, draft=draft) for _ in range(trials)], minlength=4)
        np.testing.assert_allclose(got / trials, want, atol=0.015, err_msg=f"draft {draft}")


class BlockReference:
    """The float32 reference, run a block at a time like the streamed engine."""

    def __init__(self, model, block):
        self.model, self.block, self.max_len, self.passes = model, block, model.max_len, 0

    def step(self, token, position):
        return self.run([token], position)

    def run(self, tokens, start, all_logits=False):
        self.passes += 1
        logits = np.stack([self.model.step(t, start + i) for i, t in enumerate(tokens)])
        return logits if all_logits else logits[-1]


@pytest.fixture(scope="module")
def smollm(model_dir):
    config, weights = load_model(model_dir)
    return (config, weights) + load_chat(model_dir)


def chat(smollm, block, drafter=None):
    config, weights, tokenizer, template = smollm
    engine = BlockReference(ReferenceEngine(config, weights, 256), block)
    conversation = Conversation(engine, tokenizer, template, temperature=0, drafter=drafter)
    details = [data[2] for event, *data in conversation.ask(PROMPT, 48) if event == "token"]
    reply = "".join(piece for detail in details for piece, _ in detail["pieces"])
    counts = conversation.speculation  # each pass emits its first token plus the guesses it kept,
    emitted = sum(d["tokens"] for d in details)  # except a kept end-of-turn guess, which ends the reply
    assert counts["passes"] + counts["accepted"] - 1 <= emitted <= counts["passes"] + counts["accepted"]
    assert sum(kept for d in details for _, kept in d["pieces"]) <= counts["accepted"]
    return reply, conversation.speculation


@pytest.fixture(scope="module")
def plain(smollm):
    return chat(smollm, block=1)[0]


def test_prompt_lookup_says_exactly_the_same(smollm, plain):
    reply, counts = chat(smollm, 8, NgramDrafter())
    assert reply == plain
    assert counts["accepted"] > 0 and counts["passes"] < len(plain.split())


def test_a_draft_model_says_exactly_the_same(smollm, plain):
    config, weights, tokenizer, template = smollm
    drafter = ModelDrafter(ReferenceEngine(config, weights, 256), tokenizer, template, "the same model")
    reply, counts = chat(smollm, 8, drafter)
    assert reply == plain
    assert counts["accepted"] >= 0.9 * counts["drafted"]  # the target itself guessing: nearly always right
