"""Ollama VRAM handoff against a mock HTTP server."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from opsis.vram import restore_ollama_models, unload_ollama_models, vram_handoff


class Handler(BaseHTTPRequestHandler):
    loaded = ["demo-model:latest"]
    posts: list[dict] = []

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/api/ps":
            self.send_response(404)
            self.end_headers()
            return
        body = json.dumps({"models": [{"name": name} for name in Handler.loaded]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode())
        Handler.posts.append(payload)
        if payload.get("keep_alive") == 0 and payload.get("model") in Handler.loaded:
            Handler.loaded = [m for m in Handler.loaded if m != payload["model"]]
        body = b"{}"
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _server():
    Handler.loaded = ["demo-model:latest"]
    Handler.posts = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_unload_sends_keep_alive_zero() -> None:
    server = _server()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        report = unload_ollama_models(base_url=url)
        assert report["reachable"] is True
        assert report["unloaded"] == ["demo-model:latest"]
        assert any(p.get("keep_alive") == 0 and p.get("model") == "demo-model:latest" for p in Handler.posts)
    finally:
        server.shutdown()


def test_handoff_restores_unloaded_model() -> None:
    server = _server()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with vram_handoff(enabled=True, base_url=url, restore=True) as report:
            assert report["unloaded"] == ["demo-model:latest"]
        assert any(p.get("model") == "demo-model:latest" and p.get("keep_alive") == "5m" for p in Handler.posts)
        restored = restore_ollama_models(["demo-model:latest"], base_url=url)
        assert restored["restored"] == ["demo-model:latest"]
    finally:
        server.shutdown()
