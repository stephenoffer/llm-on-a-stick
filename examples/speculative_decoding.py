"""Speculative decoding: the same reply in fewer passes.

On the stick, a streamed pass costs about the same for one token as for eight,
because uploading the weights dominates. So stickllm fills the spare slots with
guesses and keeps the ones the model agrees with. This runs one question three
times at temperature 0: without guesses, guessing from the conversation (prompt
lookup), and guessing with a small draft model on the host CPU. The replies
come out identical; the pass counts don't.

It needs an engine that runs several tokens per pass: a streamed model on the
stick (DEVICE myriad) or on OpenVINO's CPU plugin (the default; pip install openvino).

    python examples/speculative_decoding.py [MODEL] [DEVICE]     # default smollm2-360m on openvino-cpu
"""

import sys
import time

from stickllm.chat import Conversation, load_chat
from stickllm.models import download, load_drafter, load_engine

key = sys.argv[1] if len(sys.argv) > 1 else "smollm2-360m"
device = sys.argv[2] if len(sys.argv) > 2 else "openvino-cpu"
model_dir = download(key)
tokenizer, template = load_chat(model_dir)
backend, engine = load_engine(key, device, model_dir)
if engine.block == 1:
    sys.exit(f"the {backend.label} runs {key} one token per pass, which leaves no slots for guesses")

question = ("Write a Python function that returns the planets of the solar system "
            "as a list of strings, in order from the Sun.")
replies = []
for drafter in ("off", "lookup", "model"):
    conversation = Conversation(engine, tokenizer, template, temperature=0, drafter=load_drafter(key, drafter))
    start = time.perf_counter()
    replies.append("".join(data[0] for event, *data in conversation.ask(question, 150) if event == "token"))
    passes = conversation.speculation["passes"]
    print(f"guesses {drafter:6}  {passes:3} passes  {time.perf_counter() - start:5.1f} s")

print(replies[0])
print("all three replies are the same" if len(set(replies)) == 1 else "the replies differ")
