"""Chat with SmolLM2-135M running on an Intel Neural Compute Stick 2.

    python -m stickllm                    interactive chat with live telemetry
    python -m stickllm --prompt "..."     answer one prompt and exit
    python -m stickllm --cpu              same chat on the float32 numpy reference
"""

import argparse
import time
from collections import deque
from pathlib import Path

from huggingface_hub import snapshot_download
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from tokenizers import Tokenizer

from .chat import DEFAULT_SYSTEM, Conversation

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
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
        fill = int(24 * cached / self.engine.max_len)
        grid.add_row("context", f"[yellow]{'█' * fill}{'░' * (24 - fill)}[/] {cached}/{self.engine.max_len}")
        if self.on_stick:
            grid.add_row("USB", f"{self.engine.usb_bytes_per_step / 1e6:.1f} MB per token "
                                f"(the whole KV cache rides along every step)")
        return grid


def banner(engine, on_stick):
    lines = Text()
    lines.append("SmolLM2-135M-Instruct", style="bold")
    lines.append(f"  ·  {engine.config.layers} layers  ·  {engine.max_len}-token context\n")
    if on_stick:
        name = engine.core.get_property(engine.device, "FULL_DEVICE_NAME")
        hw = engine.total_matmuls - len(engine.shave_matmuls)
        lines.append(f"{name}", style="bold magenta")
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
                piece, seconds = data
                reply.append(piece)
                telemetry.decoded += 1
                telemetry.decode_seconds += seconds
                telemetry.latency_ms.append(seconds * 1000)
            telemetry.read_temperature()
            live.update(frame())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", help="answer this one prompt and exit")
    parser.add_argument("--cpu", action="store_true", help="run on the numpy reference instead of the stick")
    parser.add_argument("--context", type=int, default=256, help="KV cache slots (fixed when compiling)")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--system", default=DEFAULT_SYSTEM)
    parser.add_argument("--model-dir", help="local checkpoint directory (default: download from the Hub)")
    parser.add_argument("--save-svg", metavar="PATH", help="save the session as an SVG screenshot on exit")
    args = parser.parse_args()

    console = Console(record=bool(args.save_svg))
    try:
        chat(console, args)
    finally:
        if args.save_svg:
            console.save_svg(args.save_svg, title="LLM on a Stick")


def chat(console, args):
    model_dir = args.model_dir or snapshot_download(MODEL_ID, allow_patterns=["*.json", "*.safetensors"])
    tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    with console.status("waking up the stick..." if not args.cpu else "loading weights..."):
        if args.cpu:
            from .cpu import CpuLlama
            from .weights import load_model

            engine = CpuLlama(*load_model(model_dir), max_len=args.context)
        else:
            from .stick import StickLlama

            engine = StickLlama(model_dir, max_len=args.context, log=lambda m: console.log(m))
    on_stick = not args.cpu
    console.print(banner(engine, on_stick))

    conversation = Conversation(engine, tokenizer, system=args.system, temperature=args.temperature,
                                top_p=args.top_p, seed=args.seed)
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
