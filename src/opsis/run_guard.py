"""Detect a live render worker for one output directory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PRODUCE_LOCK = ".produce.lock"
TUI_JOB = ".tui-job.json"
MULTI_GPU_LOCK = ".multi-gpu.lock"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _read_json(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def write_produce_lock(out_dir: str | Path) -> Path:
    path = Path(out_dir) / PRODUCE_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pid": os.getpid()}) + "\n", encoding="utf-8")
    return path


def clear_produce_lock(out_dir: str | Path) -> None:
    path = Path(out_dir) / PRODUCE_LOCK
    try:
        if path.is_file():
            doc = _read_json(path)
            if int(doc.get("pid") or 0) in {0, os.getpid()}:
                path.unlink()
    except OSError:
        pass


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "ignore")


def _proc_targets_out_dir(pid: int, out_dir: Path) -> bool:
    text = _cmdline(pid)
    if not text:
        return False
    resolved = str(out_dir.resolve())
    if resolved not in text and out_dir.name not in text:
        return False
    lowered = text.lower()
    return any(token in lowered for token in ("opsis", "produce", "worker", "wgp.py"))


def live_render_worker(out_dir: str | Path) -> str | None:
    """Return a short reason if a render worker for this out-dir is alive."""
    root = Path(out_dir)
    lock = root / PRODUCE_LOCK
    if lock.is_file():
        pid = int(_read_json(lock).get("pid") or 0)
        if _pid_alive(pid):
            return f"a produce worker is still running for {root.name} (pid {pid})"
    job = root / TUI_JOB
    if job.is_file():
        pid = int(_read_json(job).get("pid") or 0)
        if _pid_alive(pid):
            return f"a dashboard render worker is still running for {root.name} (pid {pid})"
    gpu_lock = root / MULTI_GPU_LOCK
    if gpu_lock.is_file():
        try:
            pid = int(gpu_lock.read_text(encoding="utf-8").strip() or "0")
        except (OSError, ValueError):
            pid = 0
        if _pid_alive(pid):
            return f"a multi-GPU render worker is still running for {root.name} (pid {pid})"
    proc_root = Path("/proc")
    if proc_root.is_dir():
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == os.getpid():
                continue
            if _pid_alive(pid) and _proc_targets_out_dir(pid, root):
                return f"a render worker is still running for {root.name} (pid {pid})"
    return None
