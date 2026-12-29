"""OPSEC-clean provenance helpers for opsis-manifest/1 sidecars."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsis.schema import MANIFEST_SCHEMA

_HOME_RE = re.compile(r"/home/(?!<user>)[^/\s]+")
_IP_RE = re.compile(r"\b(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+)\b")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_relpath(path: str | Path, base: str | Path | None) -> str:
    """Return a relative path, or just the filename if the path escapes base."""
    p = Path(path)
    if base is not None:
        try:
            rel = p.resolve().relative_to(Path(base).resolve()).as_posix()
            return redact_text(rel)
        except ValueError:
            pass
    return redact_text(p.name)


def redact_text(text: str) -> str:
    text = _HOME_RE.sub("/home/<user>", text)
    text = _IP_RE.sub("<redacted-ip>", text)
    return text


def hardware_fingerprint(backend: str | None = None, node_class: str | None = None) -> dict[str, Any]:
    ram_gb: float | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram_gb = round(int(line.split()[1]) / (1024 * 1024), 1)
                    break
    except OSError:
        pass
    return {
        "os": platform.system().lower(),
        "arch": platform.machine().lower(),
        "python": platform.python_version(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_gb": ram_gb,
        "backend": backend or "cpu",
        "node_class": node_class,
    }


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_manifest(
    *,
    status: str,
    shipped: bool,
    attempts: list[dict[str, Any]],
    outputs: dict[str, dict[str, Any]] | None = None,
    next_actions: list[str] | None = None,
    backend: str = "mock",
    profile: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "created_utc": utc_now(),
        "watermark": "none",
        "status": status,
        "shipped": shipped,
        "backend": backend,
        "profile": profile,
        "attempts": attempts,
        "outputs": outputs or {},
        "next_actions": next_actions or [],
        "hardware": hardware_fingerprint(backend=backend, node_class=profile),
    }
    if extra:
        manifest.update(extra)
    return json.loads(redact_text(json.dumps(manifest)))


def write_manifest(manifest: dict[str, Any], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p
