"""The demo server: who may talk to it, and a chat turn through it."""

import http.client
import json
from urllib.parse import urlparse

import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from stickllm import demo
from stickllm.models import download


@pytest.fixture(scope="module")
def server():
    url, _, shutdown = demo.serve()
    parsed = urlparse(url)
    yield parsed.port, f"/?{parsed.query}"
    shutdown()


def request(port, method, path, host=None, cookie=None, origin=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    if cookie:
        headers["Cookie"] = cookie
    if origin:
        headers["Origin"] = origin
    if body is not None:
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
    response = conn.getresponse()
    return response, conn


@pytest.fixture(scope="module")
def cookie(server):
    port, launch = server
    response, conn = request(port, "GET", launch)
    assert response.status == 303
    cookie = response.getheader("Set-Cookie")
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
    conn.close()
    return cookie.split(";")[0]


def status(*args, **kwargs):
    response, conn = request(*args, **kwargs)
    response.read()
    conn.close()
    return response.status


def test_page_needs_the_session(server, cookie):
    port, launch = server
    assert status(port, "GET", "/") == 403
    assert status(port, "GET", "/events") == 403
    assert status(port, "GET", "/", cookie="stick_session=guess") == 403
    assert status(port, "GET", launch) == 403  # the launch link works once
    assert status(port, "GET", "/", cookie=cookie) == 200


def test_other_hosts_are_refused(server, cookie):
    port, _ = server
    # DNS rebinding: a page on evil.example resolved to 127.0.0.1 sends its own Host
    assert status(port, "GET", "/", host="evil.example", cookie=cookie) == 403


def test_posts_need_the_session_and_same_origin(server, cookie):
    port, _ = server
    origin = f"http://127.0.0.1:{port}"
    assert status(port, "POST", "/api/stop", origin=origin, body={}) == 403
    assert status(port, "POST", "/api/stop", cookie=cookie, body={}) == 403
    assert status(port, "POST", "/api/stop", cookie=cookie, origin="http://evil.example", body={}) == 403
    assert status(port, "POST", "/api/stop", cookie=cookie, origin=origin, body={}) == 204


def test_bad_requests_are_rejected(server, cookie):
    port, _ = server
    origin = f"http://127.0.0.1:{port}"
    bad = [
        ("/api/load", {"model": "nope", "device": "numpy"}),
        ("/api/load", {"model": "smollm2-135m", "device": "GPU"}),
        ("/api/load", {"model": "smollm2-135m", "device": "numpy", "context": 100000}),
        ("/api/load", {"model": "smollm2-135m", "device": "numpy", "weights": "int3"}),
        ("/api/load", {"model": "qwen3-4b", "device": "numpy", "drafter": "oracle"}),
        ("/api/load", {"model": "smollm2-135m", "device": "numpy", "drafter": "model"}),  # it has no draft model
        ("/api/ask", {"text": ""}),
        ("/api/ask", {"text": "hi", "temperature": 9}),
    ]
    for path, body in bad:
        assert status(port, "POST", path, cookie=cookie, origin=origin, body=body) == 400, (path, body)


def test_body_length_is_bounded(server, cookie):
    port, _ = server
    for length in ("-1", "70000", "lots"):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.putrequest("POST", "/api/stop", skip_host=True)
        for name, value in (("Host", f"127.0.0.1:{port}"), ("Cookie", cookie),
                            ("Origin", f"http://127.0.0.1:{port}"), ("Content-Length", length)):
            conn.putheader(name, value)
        conn.endheaders()
        response = conn.getresponse()
        assert response.status in (400, 413), length
        conn.close()


class Events:
    """Reads the server-sent event stream."""

    def __init__(self, port, cookie):
        self.response, self.conn = request(port, "GET", "/events", cookie=cookie)
        assert self.response.status == 200

    def until(self, kind, limit=5000):
        for _ in range(limit):
            line = self.response.readline().decode().strip()
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if event["type"] == "error":
                    raise AssertionError(event["text"])
                if event["type"] == kind:
                    return event
        raise AssertionError(f"no {kind} event")


def test_chat_turn_on_the_reference(server, cookie):
    try:
        download("smollm2-135m", local_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("SmolLM2-135M is not downloaded")
    port, _ = server
    origin = f"http://127.0.0.1:{port}"
    events = Events(port, cookie)
    state = events.until("state")
    assert {d["id"] for d in state["devices"]} >= {"numpy"}
    assert state["models"][0]["key"] == "smollm2-135m"

    load = {"model": "smollm2-135m", "device": "numpy", "context": 128}
    assert status(port, "POST", "/api/load", cookie=cookie, origin=origin, body=load) == 204
    while not (state := events.until("state"))["loaded"] or state["busy"] != "idle":
        pass
    assert state["loaded"]["kind"] == "reference"

    ask = {"text": "What is the capital of France?", "temperature": 0, "max_new_tokens": 12}
    assert status(port, "POST", "/api/ask", cookie=cookie, origin=origin, body=ask) == 204
    passed = events.until("pass")
    assert passed["phase"] == "prefill" and passed["seconds"] > 0
    pieces = []
    while (event := events.until("token")):
        pieces.append(event["text"])
        assert event["text"] == "".join(piece for piece, _ in event["pieces"])
        if "Paris" in "".join(pieces) or len(pieces) == 12:
            break
    assert "Paris" in "".join(pieces)
    while events.until("state")["busy"] != "idle":
        pass
    events.conn.close()

    # a page opened now (or reloaded) gets the conversation so far
    events = Events(port, cookie)
    transcript = events.until("state")["transcript"]
    assert [turn["role"] for turn in transcript] == ["user", "assistant"]
    assert transcript[0]["text"] == ask["text"] and "Paris" in transcript[1]["text"]
    events.conn.close()


def test_has_weights_needs_every_shard(tmp_path):
    from stickllm.demo import has_weights

    assert not has_weights(None)
    (tmp_path / "config.json").write_text("{}")
    assert not has_weights(tmp_path)  # config and tokenizer only, as a template check leaves it
    (tmp_path / "model-1.safetensors").write_bytes(b"")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}))
    assert not has_weights(tmp_path)
    (tmp_path / "model-2.safetensors").write_bytes(b"")
    assert has_weights(tmp_path)
