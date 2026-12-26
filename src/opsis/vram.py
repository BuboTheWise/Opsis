"""Automatic Ollama VRAM handoff before heavy video renders.

Lists loaded models with GET /api/ps and unloads each one with
POST /api/generate and keep_alive: 0. Works against a local Ollama
or a remote GPU host via --ollama-url / OLLAMA_HOST.

After the render, previously unloaded models can be warmed again.
Ollama also reloads lazily on the next chat if restore is skipped.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def _ollama_url(base_url: str | None = None) -> str:
    return (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL).rstrip("/")


def list_loaded_ollama_models(
    base_url: str | None = None,
    timeout: float = 3.0,
) -> tuple[bool, list[str]]:
    url = f"{_ollama_url(base_url)}/api/ps"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False, []
    models = [
        str(m["name"])
        for m in payload.get("models", [])
        if isinstance(m, dict) and m.get("name")
    ]
    return True, models


def unload_ollama_models(
    base_url: str | None = None,
    models: list[str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    url_root = _ollama_url(base_url)
    if models is None:
        reachable, active = list_loaded_ollama_models(url_root, timeout=timeout)
        if not reachable:
            return {
                "reachable": False,
                "unloaded": [],
                "failed": [],
                "note": "Ollama endpoint not reachable; skipped VRAM handoff.",
            }
    else:
        reachable = True
        active = list(models)

    unloaded: list[str] = []
    failed: list[dict[str, str]] = []
    for name in active:
        body = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{url_root}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            unloaded.append(name)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            failed.append({"model": name, "error": str(exc)})

    return {"reachable": reachable, "unloaded": unloaded, "failed": failed}


def restore_ollama_models(
    models: list[str],
    base_url: str | None = None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Warm previously unloaded models again with an empty prompt."""
    url_root = _ollama_url(base_url)
    restored: list[str] = []
    failed: list[dict[str, str]] = []
    for name in models:
        body = json.dumps({"model": name, "prompt": "", "keep_alive": "5m", "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{url_root}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                resp.read()
            restored.append(name)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            failed.append({"model": name, "error": str(exc)})
    return {"restored": restored, "failed": failed}


def run_service_hook(command: str | None, phase: str) -> dict[str, Any] | None:
    """Run an optional local hook command. The command is split, not passed to a shell."""
    if not command:
        return None
    try:
        proc = subprocess.run(
            shlex.split(command),
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return {"phase": phase, "returncode": proc.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"phase": phase, "returncode": None, "error": str(exc)}


@contextmanager
def vram_handoff(
    enabled: bool = True,
    base_url: str | None = None,
    restore: bool = True,
    pre_hook: str | None = None,
    post_hook: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Free Ollama VRAM before a video pass and restore models afterward."""
    report: dict[str, Any]
    if enabled:
        report = unload_ollama_models(base_url=base_url)
        hook = run_service_hook(pre_hook or os.environ.get("OPSIS_PRE_RENDER_HOOK"), "before")
        if hook is not None:
            report["pre_hook"] = hook
    else:
        report = {"reachable": None, "unloaded": [], "failed": [], "skipped": True}
    try:
        yield report
    finally:
        if enabled and restore and report.get("unloaded"):
            report["restore"] = restore_ollama_models(list(report["unloaded"]), base_url=base_url)
        if enabled:
            hook = run_service_hook(post_hook or os.environ.get("OPSIS_POST_RENDER_HOOK"), "after")
            if hook is not None:
                report["post_hook"] = hook
