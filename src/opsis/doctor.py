"""Environment health checks for Opsis."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from opsis.hardware import HardwareError, resolve_selection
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


def run_doctor(
    install_dir: str | Path | None = None,
    ollama_url: str | None = None,
    profile: str | None = None,
    gpu: str | int | None = None,
) -> dict[str, Any]:
    root = Path(install_dir) if install_dir else Path.cwd()
    ffmpeg = _which("ffmpeg")
    ffprobe = _which("ffprobe")
    wangp = find_wangp(root)
    reachable, models = list_loaded_ollama_models(ollama_url)
    nvidia = _nvidia()
    disk = _disk(root if root.exists() else Path.cwd())
    try:
        selection = resolve_selection(profile=profile, gpu=gpu, use_config=True)
        hardware = {
            "ok": True,
            "profile": selection["profile"],
            "gpu_index": selection["gpu_index"],
            "backend": selection["backend"],
            "device_env": selection["device_env"],
            "source": selection["source"],
            "gpus": selection["gpus"],
            "override_hint": selection["override_hint"],
        }
    except HardwareError as exc:
        hardware = {"ok": False, "error": str(exc), "gpus": []}
        selection = {"profile": None, "backend": None}
    checks = {
        "ffmpeg": {"ok": bool(ffmpeg), "found": bool(ffmpeg)},
        "ffprobe": {"ok": bool(ffprobe), "found": bool(ffprobe)},
        "nvidia": nvidia,
        "hardware": hardware,
        "wangp": {"ok": wangp is not None, "found": wangp is not None},
        "ollama": {"ok": True, "reachable": reachable, "loaded_models": len(models)},
        "disk": disk,
    }
    # GPU and WanGP are warnings on a planning host, not hard failures for the CLI itself.
    required_ok = bool(ffmpeg and ffprobe and disk["ok"])
    warnings = []
    if hardware.get("profile") == "cpu-orchestrator":
        warnings.append("No supported CUDA or ROCm GPU detected. Profile cpu-orchestrator can storyboard, QA, assemble, and hand off renders.")
    elif not hardware.get("ok"):
        warnings.append(str(hardware.get("error") or "Hardware selection failed."))
    if wangp is None and hardware.get("profile") != "cpu-orchestrator":
        warnings.append("WanGP is not installed yet. Run ./bootstrap.sh to autodetect a hardware profile.")
    if not reachable:
        warnings.append("Ollama is not reachable. VRAM handoff will be skipped.")
    return {
        "ok": required_ok and bool(hardware.get("ok", True)),
        "checks": checks,
        "warnings": warnings,
        "profile": hardware.get("profile"),
        "gpu_index": hardware.get("gpu_index"),
        "backend": hardware.get("backend"),
        "device_env": hardware.get("device_env") or {},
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
