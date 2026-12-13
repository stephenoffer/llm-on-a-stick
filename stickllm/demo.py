"""A pop-up window for LLM on a Stick: switch models, chat, watch the hardware.

    stickllm-demo                 opens the window
    stickllm-demo --no-window     prints the link instead

A small HTTP server on 127.0.0.1 serves one page (demo.html) and streams events
to it. The window opens on a one-time link that sets a session cookie
(HttpOnly, SameSite=Strict). Every other request needs that cookie and a
127.0.0.1 Host header, and POSTs need a same-origin Origin, so other pages in
the browser can't drive the stick.

One worker thread owns the engine: the stick takes one caller at a time, and a
process killed mid-inference can hang its firmware, so quitting waits for the
pass in flight to finish.
"""

import argparse
import gc
import http.server
import json
import os
import queue
import resource
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from http import cookies
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from huggingface_hub.errors import LocalEntryNotFoundError

from .chat import Conversation, load_chat
from .graph import ov
from .models import ARENA_SNAPSHOT, DEVICE_LABELS, DRAFTERS, MODELS, download, load_drafter, load_engine
from .quant import parse_format
from .stream import MATMULS
from .weights import Checkpoint, ModelConfig

PAGE = Path(__file__).with_name("demo.html")
CONTEXTS = (128, 256, 512, 1024)
BLOCKS = (1, 4, 8, 16)
COOKIE = "stick_session"


class Hub:
    """Fans events out to every open page; a page that connects gets the latest state first."""

    def __init__(self):
        self._lock = threading.Lock()
        self._clients = []
        self._state = None

    def publish(self, kind, **data):
        event = dict(data, type=kind)
        with self._lock:
            if kind == "state":
                self._state = event
            for client in self._clients:
                client.put(event)

    def subscribe(self):
        client = queue.Queue()
        with self._lock:
            self._clients.append(client)
            if self._state:
                client.put(self._state)
        return client

    def unsubscribe(self, client):
        with self._lock:
            self._clients.remove(client)


def features(config, qat=False):
    """How a model departs from a plain Llama layer, in words, for the page."""
    c, notes = config, []
    if qat:
        notes.append("trained for 4-bit weights (QAT), quantized on its Q4_0 grid")
    if c.kv_heads < c.heads:
        notes.append(f"{c.heads} query heads share {c.kv_heads} key/value heads")
    notes.append("GELU-gated MLP" if c.activation == "gelu_tanh" else "SiLU-gated MLP")
    if c.qkv_bias:
        notes.append("biases on Q, K and V")
    if c.qk_norm:
        notes.append("RMSNorm on every query and key head")
    if c.post_norms:
        notes.append("extra norms after attention and the MLP")
    if c.attn_softcap:
        notes.append(f"scores soft-capped at {c.attn_softcap:g}, logits at {c.final_softcap:g}")
    if c.rotary_dim:
        notes.append(f"RoPE turns {c.rotary_dim} of {c.head_dim} head dims")
    kind = dict(c.rope_scaling).get("rope_type")
    if kind:
        notes.append({"llama3": "Llama 3 RoPE scaling", "linear": "linear RoPE scaling",
                      "longrope": "LongRoPE (short factors)"}[kind])
    if c.rope_local_theta:
        notes.append(f"{sum(1 for k in c.layer_rope if k == 1)} local layers with their own RoPE")
    if c.layer_rope and -1 in c.layer_rope:
        notes.append(f"no RoPE on {c.layer_rope.count(-1)} layers")
    if c.sliding_window:
        notes.append(f"{c.sliding_window}-token attention window")
    if c.embedding_multiplier != 1.0 and not c.post_norms:
        notes.append("Granite's four multipliers, folded into the weights")
    return notes


def has_weights(model_dir):
    """Whether every safetensors shard of the checkpoint at model_dir is on disk."""
    if model_dir is None or not (model_dir / "config.json").exists():
        return False
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        return all((model_dir / shard).exists() for shard in set(json.loads(index.read_text())["weight_map"].values()))
    return (model_dir / "model.safetensors").exists()


def model_cards():
    """What the page shows for each model; its shape and size once it is downloaded."""
    cards = []
    for key, model in MODELS.items():
        card = {"key": key, **{k: model[k] for k in ("name", "family", "params", "streamed", "arena", "draft")}}
        try:
            model_dir = Path(download(key, local_only=True))
        except LocalEntryNotFoundError:
            model_dir = None
        if not has_weights(model_dir):  # a snapshot may hold only the config and tokenizer
            card["downloaded"] = False
        else:
            config = ModelConfig.from_json(model_dir / "config.json")
            shards = sorted(model_dir.glob("*.safetensors"))
            card.update(downloaded=True, params=Checkpoint(shards, config.prefix).parameter_count / 1e9,
                        disk_bytes=sum(p.stat().st_size for p in shards), layers=config.layers,
                        hidden=config.hidden, heads=config.heads, kv_heads=config.kv_heads, vocab=config.vocab,
                        features=features(config, model.get("qat", False)))
        cards.append(card)
    return cards


def matmul_map(engine, streamed):
    """Per layer and matmul: on resident models, which engine runs it ("NCE" or
    "SHAVE"); on streamed ones, the k of its 2**k output shift (calibrate.output_shift)."""
    if streamed:
        return {"kind": "shift", "columns": list(MATMULS),
                "rows": [[int(round(-np.log2(float(layer[f"{m}_unscale"][0])))) for m in MATMULS]
                         for layer in engine.layers]}
    off = set(engine.shave_matmuls)
    return {"kind": "route", "columns": list(MATMULS),
            "rows": [["SHAVE" if f"l{i}_{m}" in off else "NCE" for m in MATMULS] for i in range(engine.config.layers)],
            "lm_head": "SHAVE" if "lm_head" in off else "NCE"}


def resident_weight_bytes(config):
    """FP16 bytes of every matmul compiled into the resident blob (the embedding stays on the host)."""
    c = config
    per_layer = ((c.heads + 2 * c.kv_heads) * c.head_dim * c.hidden + c.hidden * c.heads * c.head_dim
                 + 3 * c.ffn * c.hidden)
    return 2 * (c.layers * per_layer + c.vocab * c.hidden)


class Worker(threading.Thread):
    """Owns the engine and runs the page's commands one at a time."""

    COMMANDS = ("load", "ask", "reset", "rescan")

    def __init__(self, hub):
        super().__init__(name="stick-worker")
        self.hub = hub
        self.commands = queue.Queue()
        self.stop_generating = threading.Event()
        self.engine = self.conversation = self.loaded = self.tokenizer = None
        self.devices = ["numpy"]
        self.cards = model_cards()
        self.busy = "idle"
        self._cpu_mark = (time.monotonic(), time.process_time())
        self._temperature_at = 0.0

    def submit(self, command, args):
        self.commands.put((command, args))

    def run(self):
        self.rescan()
        while True:
            try:
                command, args = self.commands.get(timeout=1.0)
            except queue.Empty:
                self.hub.publish("host", **self.host())
                continue
            if command == "quit":
                break
            try:
                getattr(self, command)(**args)
            except Exception as error:  # show it on the page and keep serving
                self.hub.publish("error", text=f"{type(error).__name__}: {error}")
                self.set_busy("idle")
        self.release()

    def set_busy(self, busy):
        self.busy = busy
        self.publish_state()

    def publish_state(self):
        # the turns the model still has in context, so a reloaded page can show them
        transcript = [{"role": role, "text": text} for role, text in self.conversation.turns] if self.conversation else []
        self.hub.publish("state", models=self.cards, loaded=self.loaded, busy=self.busy, transcript=transcript,
                         context_used=len(self.conversation.cached) if self.conversation else 0,
                         devices=[{"id": d, "label": DEVICE_LABELS[d]} for d in self.devices],
                         arena_snapshot=ARENA_SNAPSHOT, contexts=CONTEXTS, blocks=BLOCKS, drafters=DRAFTERS)

    def rescan(self):
        """Look for the stick again (after plugging it in), unless a model is using it."""
        if not (self.loaded and self.loaded["device"] == "MYRIAD"):
            available = ov.Core().available_devices
            self.devices = [d for d in ("MYRIAD", "CPU") if d in available] + ["numpy"]
        self.publish_state()

    def release(self):
        self.engine = self.conversation = self.loaded = None
        gc.collect()  # closes the stick before the next model opens it

    def load(self, model, device, weights, context, block, drafter):
        self.release()
        self.publish_state()
        self.set_busy("loading")

        def log(text):
            self.hub.publish("log", text=text)

        log(f"loading {MODELS[model]['name']} on the {DEVICE_LABELS[device]}")
        model_dir = download(model)
        engine = load_engine(model, device, model_dir, context=context, weights=weights, block=block,
                             profile=device != "numpy", log=log)
        streamed = MODELS[model]["streamed"] and device != "numpy"
        if streamed:
            engine.on_layer = lambda index, seconds: self.hub.publish("layer", index=index, seconds=seconds)
        guesser = load_drafter(model, drafter, context) if streamed else None
        if guesser is not None and drafter == "model":
            log(f"draft model {guesser.name} loaded on the host CPU")
        c = engine.config
        info = {"model": model, "name": MODELS[model]["name"], "family": MODELS[model]["family"], "device": device,
                "context": context, "device_label": DEVICE_LABELS[device], "layers": c.layers,
                "kind": "reference" if device == "numpy" else "streamed" if streamed else "resident",
                "features": features(c, MODELS[model].get("qat", False)), "drafter": guesser.name if guesser else None,
                "guesses": drafter if guesser else "off",
                "shape": {"hidden": c.hidden, "heads": c.heads, "kv_heads": c.kv_heads, "head_dim": c.head_dim,
                          "ffn": c.ffn, "vocab": c.vocab}}
        if device != "numpy":
            info.update(device_name=engine.core.get_property(device, "FULL_DEVICE_NAME"),
                        load_seconds=engine.load_seconds, usb_bytes=engine.usb_bytes_per_step)
        if streamed:
            info.update(weights=weights, block=block, weight_bytes=engine.weight_bytes_per_pass,
                        matmuls=matmul_map(engine, True))
        elif device != "numpy":
            info.update(weight_bytes=resident_weight_bytes(engine.config), shave_matmuls=engine.shave_matmuls,
                        total_matmuls=engine.total_matmuls, matmuls=matmul_map(engine, False))
        tokenizer, template = load_chat(model_dir)
        self.tokenizer = tokenizer
        self.engine, self.loaded = engine, info
        self.conversation = Conversation(engine, tokenizer, template, drafter=guesser)
        self.cards = model_cards()  # it is downloaded now
        log("ready")
        self.set_busy("idle")

    def ask(self, text, temperature, max_new_tokens):
        if self.conversation is None:
            raise RuntimeError("load a model first")
        self.stop_generating.clear()
        self.set_busy("generating")
        self.conversation.temperature = temperature
        self.hub.publish("user", text=text)
        start, pieces = time.perf_counter(), 0
        events = self.conversation.ask(text, max_new_tokens)
        for event, *data in events:
            if event == "prefill":
                done, total, seconds = data
                self.publish_pass("prefill", seconds, done=done, total=total)
            else:
                piece, seconds, detail = data
                pieces += detail["tokens"]
                guesses = [self.tokenizer.decode([t]) for t in detail.get("guesses", [])]
                self.hub.publish("token", text=piece, pieces=detail["pieces"], guesses=guesses,
                                 kept=detail.get("kept", 0))
                self.publish_pass("decode", seconds, emitted=detail["tokens"],
                                  speculation=self.conversation.speculation)
            if self.stop_generating.is_set():
                events.close()
                break
        self.hub.publish("turn", tokens=pieces, seconds=time.perf_counter() - start,
                         stopped=self.stop_generating.is_set(), speculation=self.conversation.speculation)
        self.set_busy("idle")

    def reset(self):
        if self.conversation is not None:
            self.conversation.turns = []
        self.hub.publish("reset")

    def publish_pass(self, phase, seconds, **extra):
        last = getattr(self.engine, "last_pass", None) or {}
        self.hub.publish("pass", phase=phase, seconds=seconds, tokens=last.get("tokens", 1),
                         usb_bytes=last.get("usb_bytes"), device_seconds=last.get("device_seconds"),
                         stages=last.get("stages", {}), layer_seconds=last.get("layer_seconds"),
                         context_used=len(self.conversation.cached), context=self.engine.max_len,
                         **extra, **self.host())

    def host(self):
        """Process CPU use since the last call, peak memory, and the VPU temperature."""
        now, cpu = time.monotonic(), time.process_time()
        then, cpu_then = self._cpu_mark
        self._cpu_mark = (now, cpu)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        temperature = None
        if self.loaded and self.loaded["device"] == "MYRIAD" and now - self._temperature_at > 0.5:
            temperature, self._temperature_at = self.engine.temperature(), now
        return {"cpu_percent": 100 * (cpu - cpu_then) / max(now - then, 1e-6) / os.cpu_count(),
                "peak_rss": peak, "temperature": temperature}


def parse_load(body, devices):
    """Checked arguments for Worker.load; ValueError explains what is wrong."""
    if body.get("model") not in MODELS:
        raise ValueError("unknown model")
    if body.get("device") not in devices:
        raise ValueError("that device is not available")
    weights = str(body.get("weights", "int4"))
    parse_format(weights)
    context, block = int(body.get("context", 256)), int(body.get("block", 8))
    if context not in CONTEXTS or block not in BLOCKS:
        raise ValueError(f"context must be one of {CONTEXTS} and block one of {BLOCKS}")
    drafter = body.get("drafter", "off")
    if drafter not in DRAFTERS:
        raise ValueError(f"drafter must be one of {DRAFTERS}")
    if drafter == "model" and not MODELS[body["model"]]["draft"]:
        raise ValueError(f"{MODELS[body['model']]['name']} has no draft model")
    return {"model": body["model"], "device": body["device"], "weights": weights, "context": context,
            "block": block, "drafter": drafter}


def parse_ask(body):
    """Checked arguments for Worker.ask."""
    text = body.get("text")
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 4000:
        raise ValueError("text must be 1 to 4000 characters")
    temperature, max_new = float(body.get("temperature", 0.3)), int(body.get("max_new_tokens", 200))
    if not (0 <= temperature <= 2 and 1 <= max_new <= 1024):
        raise ValueError("temperature must be 0-2 and max_new_tokens 1-1024")
    return {"text": text.strip(), "temperature": temperature, "max_new_tokens": max_new}


def make_handler(hub, worker, session, launch_code, done, port):
    origins = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
    hosts = tuple(o.split("//")[1] for o in origins)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code, body=b"", content_type="text/plain; charset=utf-8", headers=()):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _trusted(self):
            jar = cookies.SimpleCookie(self.headers.get("Cookie", ""))
            return (self.headers.get("Host") in hosts and COOKIE in jar
                    and secrets.compare_digest(jar[COOKIE].value, session))

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self._send(403, b"forbidden")
            url = urlparse(self.path)
            if url.path == "/":
                code = parse_qs(url.query).get("code", [""])[0]
                if code and launch_code and secrets.compare_digest(code, launch_code[0]):
                    launch_code.clear()  # the link works once; the cookie carries the session after that
                    cookie = f"{COOKIE}={session}; HttpOnly; SameSite=Strict; Path=/"
                    return self._send(303, headers=[("Location", "/"), ("Set-Cookie", cookie)])
                if not self._trusted():
                    return self._send(403, b"Open the link that stickllm-demo printed in the terminal.")
                csp = "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8",
                                  [("Content-Security-Policy", csp)])
            if url.path == "/events" and self._trusted():
                return self._events()
            self._send(404 if self._trusted() else 403, b"not found")

        def _events(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            client = hub.subscribe()
            try:
                while not done.is_set():
                    try:
                        event = client.get(timeout=10)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                hub.unsubscribe(client)

        def do_POST(self):
            if not (self._trusted() and self.headers.get("Origin") in origins):
                return self._send(403, b"forbidden")
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._send(400, b"bad Content-Length")
            if not 0 <= length <= 65536:
                return self._send(413, b"Content-Length must be 0 to 65536")
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                path = urlparse(self.path).path
                if path == "/api/load":
                    worker.submit("load", parse_load(body, worker.devices))
                elif path == "/api/ask":
                    worker.submit("ask", parse_ask(body))
                elif path == "/api/stop":
                    worker.stop_generating.set()
                elif path in ("/api/reset", "/api/rescan"):
                    worker.submit(path.rsplit("/", 1)[1], {})
                elif path == "/api/quit":
                    done.set()
                else:
                    return self._send(404, b"not found")
            except (ValueError, TypeError, AttributeError) as error:
                return self._send(400, str(error).encode())
            self._send(204)

    return Handler


def open_window(url):
    """A chromeless app window if Chrome is installed, else a browser tab."""
    chrome = Path("/Applications/Google Chrome.app")
    if sys.platform == "darwin" and chrome.exists():
        subprocess.Popen(["open", "-na", str(chrome), "--args", f"--app={url}", "--window-size=1480,920"])
    else:
        webbrowser.open(url)


def serve(port=0):
    """Start the worker and server; return (url, done event, shutdown function)."""
    hub, done = Hub(), threading.Event()
    worker = Worker(hub)
    session, launch_code = secrets.token_urlsafe(32), [secrets.token_urlsafe(16)]
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), http.server.BaseHTTPRequestHandler)
    port = server.server_address[1]
    server.RequestHandlerClass = make_handler(hub, worker, session, launch_code, done, port)
    worker.start()
    threading.Thread(target=server.serve_forever, name="stick-http", daemon=True).start()

    def shutdown():
        done.set()
        worker.stop_generating.set()
        worker.submit("quit", {})
        worker.join()  # lets the pass in flight finish: killing it can hang the stick
        server.shutdown()
        server.server_close()

    return f"http://127.0.0.1:{port}/?code={launch_code[0]}", done, shutdown


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-window", action="store_true", help="print the link instead of opening a window")
    args = parser.parse_args()
    url, done, shutdown = serve(args.port)
    base = url.split("?")[0]
    print(f"LLM on a Stick demo: {url}\n"
          f"  (the link works once; afterwards {base} opens it again in the same browser)\n"
          f"  Ctrl-C or the Quit button stops it.")
    if not args.no_window:
        open_window(url)
    try:
        while not done.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    print("finishing the pass in flight, then letting go of the stick...")
    shutdown()


if __name__ == "__main__":
    main()
