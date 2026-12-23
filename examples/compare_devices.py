"""One prompt on every backend that can run here: how fast each decodes it, and
whether its greedy reply matches the float32 reference's on the host CPU.

    python examples/compare_devices.py [MODEL]     # default smollm2-135m
"""

import sys

from stickllm import backends
from stickllm.chat import Conversation, load_chat
from stickllm.models import download, load_engine

key = sys.argv[1] if len(sys.argv) > 1 else "smollm2-135m"
model_dir = download(key)
tokenizer, template = load_chat(model_dir)

replies = {}
for name, backend in backends.backends().items():
    reason = backend.unavailable()
    if reason:
        print(f"{name:14} skipped: {reason}")
        continue
    _, engine = load_engine(key, backend, model_dir, context=128, log=lambda message: None)
    conversation = Conversation(engine, tokenizer, template, temperature=0)
    tokens = seconds = 0
    pieces = []
    for event, *data in conversation.ask("Why is the sky blue?", max_new_tokens=48):
        if event == "token":
            pieces.append(data[0])
            seconds += data[1]
            tokens += data[2]["tokens"]
    replies[name] = "".join(pieces)
    print(f"{name:14} {tokens / seconds:6.1f} tokens/s  {engine.describe().get('weights', '')}")

reference = replies.pop("cpu")
for name, reply in replies.items():
    print(f"{name}: {'the same reply as' if reply == reference else 'a different reply from'} the reference")
print(f"\nthe reference's reply: {reference}")
