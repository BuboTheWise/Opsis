"""Environment health checks for Opsis."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from opsis.vram import list_loaded_ollama_models


def _which(name: str) -> str | None:
    return shutil.which(name)


def _nvidia() -> dict[str, Any]:
    exe = _which("nvidia-smi")
    if not exe:
        return {"ok": False, "present": False, "note": "nvidia-smi not found; GPU renders need an NVIDIA driver."}
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "present": True, "note": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "present": True, "note": (proc.stderr or "nvidia-smi failed").strip()[:200]}
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                mem_gb = round(float(parts[1]) / 1024, 1)
            except ValueError:
                mem_gb = None
            gpus.append({"name": parts[0], "memory_gb": mem_gb, "driver": parts[2]})
    return {"ok": bool(gpus), "present": True, "gpus": gpus}


def _disk(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    free_gb = round(usage.free / (1024 ** 3), 1)
    return {"path": ".", "free_gb": free_gb, "ok": free_gb >= 5}


def find_wangp(install_dir: str | Path | None = None) -> Path | None:
    candidates = []
    if install_dir:
        candidates.append(Path(install_dir) / "engines" / "Wan2GP" / "wgp.py")
    env = os.environ.get("OPSIS_WANGP_DIR")
    if env:
        candidates.append(Path(env) / "wgp.py")
    here = Path(__file__).resolve()
    for parent in [Path.cwd(), *here.parents]:
        candidates.append(parent / "engines" / "Wan2GP" / "wgp.py")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def run_doctor(install_dir: str | Path | None = None, ollama_url: str | None = None) -> dict[str, Any]:
    root = Path(install_dir) if install_dir else Path.cwd()
    ffmpeg = _which("ffmpeg")
    ffprobe = _which("ffprobe")
    wangp = find_wangp(root)
    reachable, models = list_loaded_ollama_models(ollama_url)
    nvidia = _nvidia()
    disk = _disk(root if root.exists() else Path.cwd())
    checks = {
        "ffmpeg": {"ok": bool(ffmpeg), "found": bool(ffmpeg)},
        "ffprobe": {"ok": bool(ffprobe), "found": bool(ffprobe)},
        "nvidia": nvidia,
        "wangp": {"ok": wangp is not None, "found": wangp is not None},
        "ollama": {"ok": True, "reachable": reachable, "loaded_models": len(models)},
        "disk": disk,
    }
    # GPU and WanGP are warnings on a planning host, not hard failures for the CLI itself.
    required_ok = bool(ffmpeg and ffprobe and disk["ok"])
    warnings = []
    if not nvidia.get("ok"):
        warnings.append("No NVIDIA GPU detected. Use the mock backend, or install on a 24 GB GPU host.")
    if wangp is None:
        warnings.append("WanGP is not installed yet. Run ./bootstrap.sh --profile 24gb-3090.")
    if not reachable:
        warnings.append("Ollama is not reachable. VRAM handoff will be skipped.")
    return {
        "ok": required_ok,
        "checks": checks,
        "warnings": warnings,
    }


def format_doctor(report: dict[str, Any]) -> str:
    lines = ["Opsis doctor"]
    for name, check in report["checks"].items():
        mark = "ok" if check.get("ok") else "--"
        lines.append(f"[{mark}] {name}")
    for warning in report.get("warnings") or []:
        lines.append(f"[!!] {warning}")
    lines.append("healthy" if report.get("ok") else "missing required tools")
    return "\n".join(lines)
