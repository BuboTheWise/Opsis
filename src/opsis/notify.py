"""Optional job notifications. Off unless paths.toml or notify.toml enables them."""

from __future__ import annotations

import json
import os
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from opsis.paths import config_path, _read_toml


def notify_config_path() -> Path:
    return config_path().with_name("notify.toml")


def load_notify_config() -> dict[str, Any]:
    cfg = _read_toml(config_path())
    block = cfg.get("notify") if isinstance(cfg.get("notify"), dict) else {}
    sibling = _read_toml(notify_config_path())
    merged = {**block, **sibling}
    enabled = bool(merged.get("enabled"))
    webhook = str(merged.get("webhook_url") or "").strip() or None
    command = str(merged.get("command") or "").strip() or None
    return {
        "enabled": enabled and bool(webhook or command),
        "webhook_url": webhook,
        "command": command,
    }


def fire_notification(event: str, summary: dict[str, Any]) -> dict[str, Any]:
    cfg = load_notify_config()
    payload = {
        "event": event,
        "summary": summary,
    }
    result = {"ok": True, "fired": False, "event": event, "enabled": cfg["enabled"]}
    if not cfg["enabled"]:
        return result
    if cfg.get("webhook_url"):
        try:
            req = urllib.request.Request(
                cfg["webhook_url"],
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                result["webhook_status"] = getattr(resp, "status", 200)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            result["ok"] = False
            result["webhook_error"] = str(exc)
    if cfg.get("command"):
        env = os.environ.copy()
        env["OPSIS_NOTIFY_EVENT"] = event
        env["OPSIS_NOTIFY_PAYLOAD"] = json.dumps(payload)
        try:
            proc = subprocess.run(
                cfg["command"],
                shell=True,
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
                env=env,
            )
            result["command_exit"] = proc.returncode
            if proc.returncode != 0:
                result["ok"] = False
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["ok"] = False
            result["command_error"] = str(exc)
    result["fired"] = True
    return result
