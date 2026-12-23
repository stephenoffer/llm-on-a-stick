"""The decode loop with nothing in between: format a prompt with the model's chat
template, run it through engine.step one token at a time, then pick each next
token greedily. This is the whole contract between stickllm and a backend's
engine, the same on every device.

    python examples/decode_loop.py [MODEL] [DEVICE]     # default smollm2-135m on auto
"""

import sys

import numpy as np

from stickllm.chat import encode, load_chat
from stickllm.models import download, load_engine

key = sys.argv[1] if len(sys.argv) > 1 else "smollm2-135m"
device = sys.argv[2] if len(sys.argv) > 2 else "auto"
model_dir = download(key)
tokenizer, template = load_chat(model_dir)
backend, engine = load_engine(key, device, model_dir, context=128)

prompt = encode(tokenizer, template.format([("user", "Name the three largest planets.")]))
for position, token in enumerate(prompt):
    logits = engine.step(token, position)  # float32 [vocab]; the token's K/V go to cache slot `position`

reply = []
while len(prompt) + len(reply) < engine.max_len:
    token = int(np.argmax(logits))
    if token in template.end_ids:
        break
    reply.append(token)
    logits = engine.step(token, len(prompt) + len(reply) - 1)

print(f"{len(prompt)} prompt tokens and {len(reply)} reply tokens on the {backend.label}:")
print(tokenizer.decode(reply))
