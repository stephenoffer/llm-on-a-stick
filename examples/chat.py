"""Chat with a model from Python: two questions in one conversation, each reply
printed as the model writes it. The second turn reuses the first's KV cache.

    python examples/chat.py [MODEL]     # default smollm2-135m; `stickllm --list` has the rest
"""

import sys

from stickllm.chat import Conversation, load_chat
from stickllm.models import download, load_engine

key = sys.argv[1] if len(sys.argv) > 1 else "smollm2-135m"
model_dir = download(key)
backend, engine = load_engine(key, "auto", model_dir)  # the first accelerator that can run, else the host CPU
print(f"{key} on the {backend.label}")

conversation = Conversation(engine, *load_chat(model_dir), temperature=0)
for question in ("In two sentences, what is a USB stick?", "And what is a neural processing unit?"):
    print(f"\n> {question}")
    for event, *data in conversation.ask(question, max_new_tokens=120):
        if event == "token":
            print(data[0], end="", flush=True)
    print()
