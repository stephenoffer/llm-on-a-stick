"""Chat with a small LLM on whatever hardware a backend drives: the Intel Neural
Compute Stick 2, OpenVINO's CPU plugin, the host CPU, or one you add.

    stickllm                                  SmolLM2 135M, on the first accelerator that can run
    stickllm --model qwen3-0.6b               any model in --list
    stickllm --model granite4.2-3b            Granite 4.2 3B, LMArena's best at 3B parameters or fewer
    stickllm --draft lookup                   speculative decoding: guess tokens from the chat so far
    stickllm --draft model                    ... or with the model's small sibling on the host CPU
    stickllm --list                           the models, with their LMArena ratings
    stickllm --devices                        the backends, and whether each can run here
    stickllm --device cpu                     on the host CPU: the float32 numpy reference
    stickllm --prompt "..."                   answer one prompt and exit
    stickllm --check --device NAME            check a backend against the float32 reference on
                                              tiny models of every supported architecture
    stickllm --check --model qwen3-0.6b       ... and on a real model: accuracy and seconds per pass
    stickllm-demo                             pop-up window: switch models, watch the hardware
"""

import argparse
import sys
import time
from collections import deque

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import backends
from .chat import Conversation, load_chat
from .check import FAMILIES, run_checks
from .models import ARENA_SNAPSHOT, DRAFTERS, MODELS, download, load_drafter, load_engine

BARS = "▁▂▃▄▅▆▇█"
DEFAULT_MODEL = "smollm2-135m"


def sparkline(values):
    if not values:
        return ""
    lo, hi = min(values), max(values)
    return "".join(BARS[int((v - lo) / ((hi - lo) or 1) * 7.999)] for v in values)


class Telemetry:
    """Rolling numbers for the panel under each reply."""

    def __init__(self, engine, backend, speculating):
        self.engine, self.backend, self.info, self.speculating = engine, backend, engine.describe(), speculating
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
        if self.backend.sensor and time.monotonic() - self.temp_read_at > 0.5:
            self.temps.append(self.engine.temperature())
            self.temp_read_at = time.monotonic()

    def render(self, cached):
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan", justify="right")
        grid.add_column()
        if self.temps:
            grid.add_row(self.backend.sensor, f"{self.temps[-1]:5.1f} °C  [magenta]{sparkline(self.temps)}[/]")
        if self.prefill_total:
            rate = self.prefill_done / self.prefill_seconds if self.prefill_seconds else 0
            grid.add_row("prompt", f"{self.prefill_done}/{self.prefill_total} tokens  {rate:5.1f} tok/s")
        if self.decoded:
            grid.add_row("decode", f"{self.decoded / self.decode_seconds:5.1f} tok/s  "
                                   f"{self.latency_ms[-1]:5.1f} ms/token  [green]{sparkline(self.latency_ms)}[/]")
        s = self.speculation
        if self.speculating and s and s["passes"]:
            grid.add_row("speculation", f"{(self.decoded or 0) / s['passes']:4.2f} tokens per pass  "
                                        f"{s['accepted']}/{s['drafted']} guesses kept")
        fill = int(24 * cached / self.engine.max_len)
        grid.add_row("context", f"[yellow]{'█' * fill}{'░' * (24 - fill)}[/] {cached}/{self.engine.max_len}")
        if self.backend.link and self.info.get("link_bytes"):
            detail = f"{self.info['link_bytes'] / 1e6:.1f} MB per pass"
            if self.info.get("mode") == "streamed" and self.info.get("weight_bytes"):
                detail += f", {self.info['weight_bytes'] / 1e6:.0f} MB of it weights"
            grid.add_row(self.backend.link, detail)
        return grid


def banner(engine, backend, model_name):
    info = engine.describe()
    lines = Text()
    lines.append(model_name, style="bold")
    lines.append(f"  ·  {engine.config.layers} layers  ·  {engine.max_len}-token context\n")
    lines.append(backend.label, style="bold magenta")
    details = [info.get("device_name"), info.get("weights")]
    if backend.sensor:
        details.append(f"{engine.temperature():.1f} °C")
    if info.get("load_seconds") is not None:
        details.append(f"ready in {info['load_seconds']:.1f}s")
    lines.append("".join(f"  ·  {d}" for d in details if d))
    for note in info.get("notes", []):
        lines.append("\n" + note, style="dim")
    return Panel(lines, title="LLM on a Stick", border_style="magenta" if backend.accelerator else "yellow")


def run_turn(console, conversation, telemetry, prompt, max_new_tokens):
    telemetry.reset()
    reply = Text()

    def frame():
        return Group(Panel(reply, title=telemetry.backend.short, title_align="left", border_style="magenta"),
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
    parser.add_argument("--model", choices=MODELS, metavar="MODEL", help=f"one of --list (default {DEFAULT_MODEL})")
    parser.add_argument("--list", action="store_true", help="list the models and exit")
    parser.add_argument("--device", default="auto", help="a backend from --devices; auto (the default) picks the "
                                                         "first accelerator that can run, else the host CPU")
    parser.add_argument("--devices", action="store_true", help="list the backends and exit")
    parser.add_argument("--check", action="store_true",
                        help="check --device against the float32 reference and exit: tiny models of every "
                             "architecture, then --model if given (with --weights)")
    parser.add_argument("--family", choices=FAMILIES, action="append",
                        help="with --check: only this architecture (repeat for more)")
    parser.add_argument("--draft", choices=DRAFTERS, default="off",
                        help="speculative decoding with prompt lookup or a draft model, on engines that run "
                             "several tokens per pass")
    parser.add_argument("--weights", default="int4", help="streamed models: int4 (default), int4g<group> or int8")
    parser.add_argument("--block", type=int, default=8, help="streamed models: prompt tokens per weight upload")
    parser.add_argument("--prompt", help="answer this one prompt and exit")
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
    if args.devices:
        console.print(device_table())
        return
    try:
        backend = backends.get(args.device)
    except ValueError as error:
        console.print(f"[red]{error}[/]  (stickllm --devices lists what can run here)")
        sys.exit(1)
    if args.check:
        sys.exit(0 if run_checks(console, backend, args.family, args.model, args.weights) else 1)
    args.model = args.model or DEFAULT_MODEL
    try:
        chat(console, args, backend)
    finally:
        if args.save_svg:
            console.save_svg(args.save_svg, title="LLM on a Stick")


def model_table():
    """The models, with how each accelerator backend would hold them (Backend.mode)."""
    holders = [b for b in backends.backends().values() if b.accelerator and b.mode(1.0) is not None]
    table = Table(title=f"models (LMArena text ratings as of {ARENA_SNAPSHOT})")
    for column in ("model", "name", "params", *(f"on the {b.short}" for b in holders), "LMArena", "draft model"):
        table.add_column(column, justify="right" if column in ("params", "LMArena") else "left")
    for key, m in MODELS.items():
        arena = f"{m['arena']['rating']:.0f}  #{m['arena']['rank']}" if m["arena"] else "-"
        modes = (b.mode(m["params"]) for b in holders)
        table.add_row(key, m["name"], f"{m['params']:.2f} B", *modes, arena, m["draft"] or "-")
    return table


def device_table():
    table = Table(title="backends (stickllm --device NAME)")
    for column in ("name", "hardware", "status"):
        table.add_column(column)
    for name, backend in backends.backends().items():
        reason = backend.unavailable()
        table.add_row(name, backend.label, f"[red]{reason}[/]" if reason else "[green]ready[/]")
    return table


def chat(console, args, backend):
    if args.device == "auto" and not backend.accelerator:
        for other in backends.backends().values():
            reason = other.accelerator and other.unavailable()
            if reason:
                console.print(f"[dim]{other.label}: {reason}[/]")
        console.print(f"[dim]running on the {backend.label}[/]")
    model = MODELS[args.model]
    model_dir = args.model_dir or download(args.model)
    tokenizer, template = load_chat(model_dir)
    with console.status(f"loading {model['name']} on the {backend.label}..."):
        _, engine = load_engine(args.model, backend, model_dir, context=args.context, weights=args.weights,
                                block=args.block, log=lambda m: console.log(m))
        drafter = load_drafter(args.model, args.draft, args.context) if engine.block > 1 else None
    console.print(banner(engine, backend, model["name"]))
    if args.draft != "off" and drafter is None:
        console.print("[yellow]speculative decoding needs an engine that runs blocks of tokens; --draft ignored[/]")

    conversation = Conversation(engine, tokenizer, template, system=args.system, temperature=args.temperature,
                                top_p=args.top_p, seed=args.seed, drafter=drafter)
    telemetry = Telemetry(engine, backend, speculating=drafter is not None)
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
