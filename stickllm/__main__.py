"""Chat with an LLM running on an Intel Neural Compute Stick 2.

    python -m stickllm                        SmolLM2-135M, resident on the stick
    python -m stickllm --model qwen3-0.6b     any model in --list, int4 weights streamed per layer
    python -m stickllm --model granite4.2-3b  Granite 4.2 3B, LMArena's best at 3B parameters or fewer
    python -m stickllm --draft lookup         speculative decoding: guess tokens from the chat so far
    python -m stickllm --draft model          ... or with the model's small sibling on the host CPU
    python -m stickllm --list                 the models, with their LMArena ratings
    stickllm-demo                             pop-up window: switch models, watch the hardware
    python -m stickllm --prompt "..."         answer one prompt and exit
    python -m stickllm --cpu                  same chat on the float32 numpy reference
"""

import argparse
import time
from collections import deque

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .chat import Conversation, load_chat
from .models import ARENA_SNAPSHOT, DRAFTERS, MODELS, download, load_drafter, load_engine

BARS = "▁▂▃▄▅▆▇█"


def sparkline(values):
    if not values:
        return ""
    lo, hi = min(values), max(values)
    return "".join(BARS[int((v - lo) / ((hi - lo) or 1) * 7.999)] for v in values)


class Telemetry:
    """Rolling numbers for the panel under each reply."""

    def __init__(self, engine, on_stick):
        self.engine = engine
        self.on_stick = on_stick
        self.latency_ms = deque(maxlen=48)
        self.temps = deque(maxlen=48)
        self.temp_read_at = 0.0
        self.reset()

    def reset(self):
        self.prefill_done = self.prefill_total = 0
        self.prefill_seconds = self.decode_seconds = 0.0
        self.decoded = 0
        self.speculation = None

    def read_temperature(self):
        if self.on_stick and time.monotonic() - self.temp_read_at > 0.5:
            self.temps.append(self.engine.temperature())
            self.temp_read_at = time.monotonic()

    def render(self, cached):
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column()
        if self.on_stick and self.temps:
            grid.add_row("VPU die", f"{self.temps[-1]:5.1f} °C  [magenta]{sparkline(self.temps)}[/]")
        if self.prefill_total:
            rate = self.prefill_done / self.prefill_seconds if self.prefill_seconds else 0
            grid.add_row("prompt", f"{self.prefill_done}/{self.prefill_total} tokens  {rate:5.1f} tok/s")
        if self.decoded:
            grid.add_row("decode", f"{self.decoded / self.decode_seconds:5.1f} tok/s  "
                                   f"{self.latency_ms[-1]:5.1f} ms/token  [green]{sparkline(self.latency_ms)}[/]")
        s = self.speculation
        if s and s["passes"]:
            grid.add_row("speculation", f"{(self.decoded or 0) / s['passes']:4.2f} tokens per pass  "
                                        f"{s['accepted']}/{s['drafted']} guesses kept")
        fill = int(24 * cached / self.engine.max_len)
        grid.add_row("context", f"[yellow]{'█' * fill}{'░' * (24 - fill)}[/] {cached}/{self.engine.max_len}")
        if self.on_stick:
            what = "weights and KV cache" if hasattr(self.engine, "weight_format") else "the whole KV cache"
            grid.add_row("USB", f"{self.engine.usb_bytes_per_step / 1e6:.1f} MB per pass ({what} ride along)")
        return grid


def banner(engine, on_stick, model_name):
    lines = Text()
    lines.append(model_name, style="bold")
    lines.append(f"  ·  {engine.config.layers} layers  ·  {engine.max_len}-token context\n")
    if on_stick:
        name = engine.core.get_property(engine.device, "FULL_DEVICE_NAME")
        lines.append(f"{name}", style="bold magenta")
        if hasattr(engine, "weight_format"):
            lines.append(f"  ·  {engine.weight_format} weights  ·  {engine.temperature():.1f} °C  ·  "
                         f"ready in {engine.load_seconds:.1f}s\n")
            lines.append(f"one layer graph, run {engine.config.layers}x per pass, {engine.block} tokens per pass; "
                         f"{engine.weight_bytes_per_pass / 1e6:.0f} MB of weights uploaded per pass", style="dim")
        else:
            hw = engine.total_matmuls - len(engine.shave_matmuls)
            lines.append(f"  ·  FP16  ·  {engine.temperature():.1f} °C  ·  ready in {engine.load_seconds:.1f}s\n")
            lines.append(f"{hw} matmuls on the neural compute engine, {len(engine.shave_matmuls)} on SHAVE cores "
                         f"({', '.join(engine.shave_matmuls)})", style="dim")
    else:
        lines.append("float32 numpy reference on the host CPU", style="bold yellow")
    return Panel(lines, title="LLM on a Stick", border_style="magenta" if on_stick else "yellow")


def run_turn(console, conversation, telemetry, prompt, max_new_tokens):
    telemetry.reset()
    reply = Text()

    def frame():
        title = "stick" if telemetry.on_stick else "cpu"
        return Group(Panel(reply, title=title, title_align="left", border_style="magenta"),
                     telemetry.render(len(conversation.cached)))

    with Live(frame(), console=console, refresh_per_second=12) as live:
        for event, *data in conversation.ask(prompt, max_new_tokens):
            if event == "prefill":
                telemetry.prefill_done, telemetry.prefill_total, seconds = data
                telemetry.prefill_seconds += seconds
            else:
                piece, seconds, detail = data
                reply.append(piece)
                telemetry.decoded += detail["tokens"]
                telemetry.decode_seconds += seconds
                telemetry.latency_ms.append(seconds / detail["tokens"] * 1000)
            telemetry.speculation = conversation.speculation
            telemetry.read_temperature()
            live.update(frame())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="smollm2-135m", metavar="MODEL",
                        help="one of --list (default smollm2-135m)")
    parser.add_argument("--list", action="store_true", help="list the models and exit")
    parser.add_argument("--draft", choices=DRAFTERS, default="off",
                        help="streamed models: speculative decoding with prompt lookup or a draft model")
    parser.add_argument("--weights", default="int4", help="streamed models: int4 (default), int4g<group> or int8")
    parser.add_argument("--block", type=int, default=8, help="streamed models: prompt tokens per weight upload")
    parser.add_argument("--prompt", help="answer this one prompt and exit")
    parser.add_argument("--cpu", action="store_true", help="run on the numpy reference instead of the stick")
    parser.add_argument("--context", type=int, default=256, help="KV cache slots (fixed when compiling)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--system", help="system prompt (default: the model's own)")
    parser.add_argument("--model-dir", help="local checkpoint directory (default: download from the Hub)")
    parser.add_argument("--save-svg", metavar="PATH", help="save the session as an SVG screenshot on exit")
    args = parser.parse_args()

    console = Console(record=bool(args.save_svg))
    if args.list:
        console.print(model_table())
        return
    try:
        chat(console, args)
    finally:
        if args.save_svg:
            console.save_svg(args.save_svg, title="LLM on a Stick")


def model_table():
    table = Table(title=f"models (LMArena text ratings as of {ARENA_SNAPSHOT})")
    for column in ("model", "name", "params", "on the stick", "LMArena", "draft model"):
        table.add_column(column, justify="right" if column in ("params", "LMArena") else "left")
    for key, m in MODELS.items():
        arena = f"{m['arena']['rating']:.0f}  #{m['arena']['rank']}" if m["arena"] else "-"
        table.add_row(key, m["name"], f"{m['params']:.2f} B", "streamed int4" if m["streamed"] else "resident FP16",
                      arena, m["draft"] or "-")
    return table


def chat(console, args):
    model = MODELS[args.model]
    model_dir = args.model_dir or download(args.model)
    tokenizer, template = load_chat(model_dir)
    with console.status("waking up the stick..." if not args.cpu else "loading weights..."):
        engine = load_engine(args.model, "numpy" if args.cpu else "MYRIAD", model_dir, context=args.context,
                             weights=args.weights, block=args.block, log=lambda m: console.log(m))
        drafter = load_drafter(args.model, args.draft, args.context)
    on_stick = not args.cpu
    console.print(banner(engine, on_stick, model["name"]))
    if drafter and getattr(engine, "block", 1) == 1:
        console.print("[yellow]speculative decoding needs a streamed model; --draft ignored[/]")

    conversation = Conversation(engine, tokenizer, template, system=args.system, temperature=args.temperature,
                                top_p=args.top_p, seed=args.seed, drafter=drafter)
    telemetry = Telemetry(engine, on_stick)
    if args.prompt:
        console.print(Text("you› ", style="bold green") + Text(args.prompt))
        run_turn(console, conversation, telemetry, args.prompt, args.max_new_tokens)
        return
    console.print("[dim]Ctrl-D or /quit to leave, /reset for a fresh conversation[/]")
    while True:
        try:
            prompt = console.input("[bold green]you› [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt in ("/quit", "/exit"):
            break
        if prompt == "/reset":
            conversation.turns = []
            console.print("[dim]conversation cleared[/]")
            continue
        if prompt:
            run_turn(console, conversation, telemetry, prompt, args.max_new_tokens)


if __name__ == "__main__":
    main()
