"""Conversation bookkeeping: what runs on the engine, at which positions."""

import numpy as np
import pytest
from stickllm.chat import Conversation, encode, load_chat, sample


class ScriptedEngine:
    """Always answers with `reply_ids`, and logs every step it runs.

    The next token is the one after however much of the reply the engine has
    just been fed, so the logits after the last prompt token pick reply[0].
    """

    def __init__(self, reply_ids, vocab, max_len):
        self.reply_ids, self.vocab, self.max_len = reply_ids, vocab, max_len
        self.calls = []

    def step(self, token, position):
        assert 0 <= position < self.max_len
        self.calls.append((token, position))
        fed = [t for t, _ in self.calls]
        done = max(k for k in range(len(self.reply_ids)) if k == 0 or fed[-k:] == self.reply_ids[:k])
        logits = np.zeros(self.vocab, np.float32)
        logits[self.reply_ids[done]] = 1.0
        return logits


@pytest.fixture(scope="module")
def chat(model_dir):
    return load_chat(model_dir)


@pytest.fixture(scope="module")
def tokenizer(chat):
    return chat[0]


@pytest.fixture(scope="module")
def template(chat):
    return chat[1]


def run(conversation, text):
    """Ask `text`; return the reply text and the engine steps this turn ran."""
    start = len(conversation.engine.calls)
    pieces = [data[0] for event, *data in conversation.ask(text, max_new_tokens=16) if event == "token"]
    return "".join(pieces), conversation.engine.calls[start:]


def make(tokenizer, template, max_len):
    reply = encode(tokenizer, "Paris.") + [template.end_of_turn]
    engine = ScriptedEngine(reply, tokenizer.get_vocab_size(), max_len)
    return Conversation(engine, tokenizer, template, temperature=0)


def test_first_turn_runs_prompt_then_reply(tokenizer, template):
    conversation = make(tokenizer, template, max_len=256)
    text, calls = run(conversation, "What is the capital of France?")
    prompt = encode(tokenizer, template.format([("user", "What is the capital of France?")]))
    assert text == "Paris."
    assert [p for _, p in calls] == list(range(len(calls)))
    assert [t for t, _ in calls[: len(prompt)]] == prompt
    assert conversation.turns[-1] == ("assistant", "Paris.")


def test_second_turn_reuses_the_cache(tokenizer, template):
    conversation = make(tokenizer, template, max_len=256)
    _, first = run(conversation, "What is the capital of France?")
    _, second = run(conversation, "And of Spain?")
    prompt = encode(tokenizer, template.format(conversation.turns[:-1]))
    start = second[0][1]
    assert start == len(first)  # nothing already in the cache runs again
    assert [p for _, p in second] == list(range(start, start + len(second)))
    assert [t for t, _ in second[: len(prompt) - start]] == prompt[start:]


def test_full_context_drops_oldest_turns(tokenizer, template):
    conversation = make(tokenizer, template, max_len=80)
    for question in ["What is the capital of France?", "And of Spain?", "And of Italy?", "And of Peru?"]:
        text, calls = run(conversation, question)
        assert text == "Paris."
        assert max(p for _, p in calls) < 80
    assert ("user", "What is the capital of France?") not in conversation.turns
    assert conversation.turns[-2] == ("user", "And of Peru?")


class BlockEngine(ScriptedEngine):
    """A ScriptedEngine that also takes the prompt `block` tokens at a time."""

    block = 4

    def __init__(self, *args):
        super().__init__(*args)
        self.runs = []

    def run(self, tokens, start):
        assert 0 < len(tokens) <= self.block
        self.runs.append((start, len(tokens)))
        for offset, token in enumerate(tokens):
            logits = self.step(token, start + offset)
        return logits


def test_block_engine_gets_the_prompt_in_chunks(tokenizer, template):
    reply = encode(tokenizer, "Paris.") + [template.end_of_turn]
    conversation = Conversation(BlockEngine(reply, tokenizer.get_vocab_size(), 256), tokenizer, template, temperature=0)
    text, calls = run(conversation, "What is the capital of France?")
    prompt = encode(tokenizer, template.format([("user", "What is the capital of France?")]))
    assert text == "Paris."
    assert conversation.engine.runs == [(p, min(4, len(prompt) - p)) for p in range(0, len(prompt), 4)]
    assert [p for _, p in calls] == list(range(len(calls)))


def test_sample_is_greedy_at_zero_temperature():
    logits = np.array([0.1, 3.0, 2.9, -1.0])
    assert sample(logits, np.random.default_rng(0), temperature=0, top_p=0.9) == 1


def test_top_p_keeps_only_the_nucleus():
    logits = np.log(np.array([0.6, 0.3, 0.05, 0.05]))
    rng = np.random.default_rng(0)
    picks = {sample(logits, rng, temperature=1.0, top_p=0.8) for _ in range(200)}
    assert picks == {0, 1}


def test_repetition_penalty_demotes_seen_tokens():
    logits = np.array([2.0, 1.9])
    assert sample(logits, None, 0, 0.9, history=[0], repetition_penalty=1.2) == 1
