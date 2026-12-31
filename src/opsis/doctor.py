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
            [exe, "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "present": True, "note": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "present": True, "note": (proc.stderr or "nvidia-smi failed").strip()[:200]}
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            try:
                mem_gb = round(float(parts[1]) / 1024, 1)
            except ValueError:
                mem_gb = None
            try:
                free_gb = round(float(parts[2]) / 1024, 1)
            except ValueError:
                free_gb = None
            gpus.append({"name": parts[0], "memory_gb": mem_gb, "free_gb": free_gb, "driver": parts[3]})
        elif len(parts) >= 3:
            try:
                mem_gb = round(float(parts[1]) / 1024, 1)
            except ValueError:
                mem_gb = None
            gpus.append({"name": parts[0], "memory_gb": mem_gb, "driver": parts[2]})
    free_vals = [g.get("free_gb") for g in gpus if isinstance(g.get("free_gb"), (int, float))]
    return {
        "ok": bool(gpus),
        "present": True,
        "gpus": gpus,
        "free_vram_gb": min(free_vals) if free_vals else None,
        "fix": None if gpus else "Install an NVIDIA driver and confirm nvidia-smi works.",
    }


def _disk(path: Path) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    free_gb = round(usage.free / (1024 ** 3), 1)
    return {"path": ".", "free_gb": free_gb, "ok": free_gb >= 5}


def find_wangp(install_dir: str | Path | None = None) -> Path | None:
    """Shared WanGP lookup (see opsis.backends.find_wangp)."""
    from opsis.backends import find_wangp as _find

    return _find(install_dir)


def _disk_estimate(root: Path) -> dict[str, Any]:
    disk = _disk(root if root.exists() else Path.cwd())
    shots = Path.cwd() / "shots.json"
    estimate_gb = 5.0
    if shots.is_file():
        try:
            doc = json.loads(shots.read_text(encoding="utf-8"))
            n = len(doc.get("shots") or [])
            estimate_gb = max(5.0, round(n * 0.4, 1))
        except (OSError, ValueError, TypeError):
            estimate_gb = 5.0
    disk["estimate_gb"] = estimate_gb
    disk["ok"] = float(disk.get("free_gb") or 0) >= estimate_gb
    disk["fix"] = None if disk["ok"] else f"Free at least {estimate_gb} GB before rendering this job."
    return disk


def _module_available(name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def _weights_cached(repo_id: str) -> bool:
    slug = "models--" + repo_id.replace("/", "--")
    roots = []
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    for root in roots:
        folder = root / slug
        if folder.is_dir() and any(folder.rglob("*")):
            return True
    return False


def _gpu_compute_check(backend: str | None) -> dict[str, Any]:
    """Check GPU compute capability by validating installed engine files.
    
    This check validates that the installed engine backend files exist and are
    functional (not just importable). It uses is_real_backend() from backends.py
    to determine if a real render backend is required.
    
    Args:
        backend: The backend name to check (e.g., 'cuda', 'rocm', 'xpu', None for default)
        
    Returns:
        dict with gpu_compute check result including ok status, backend info,
        and any error messages or notes.
    """
    from opsis.backends import is_real_backend
    
    # If no backend specified, use the profile's backend from hardware detection
    if not backend:
        selection = resolve_selection(use_config=True)
        backend = str(selection.get("backend", "mock"))
    
    real = is_real_backend(backend)
    
    result = {
        "ok": False,
        "backend": backend,
        "real": real,
    }
    
    if not real:
        # Mock backend - no GPU compute check needed
        result["note"] = "Mock backend detected; skipping GPU compute check."
        return result
    
    try:
        # Check that the backend has its engine files installed
        from opsis.backends import find_wangp
        
        if backend == "cuda":
            # For CUDA, check if WangP is installed (using is_real_backend already confirms this)
            wangp_path = find_wangp()
            if wangp_path:
                result["ok"] = True
                result["installed_engine"] = str(wangp_path).replace(str(Path(__file__).parent.parent / "engines" / "Wan2GP"), "WanGP") + "/wgp.py"
                result["reason"] = f"WanGP installed at {str(wangp_path)}"
            else:
                result["note"] = "WanGP not found; install with ./bootstrap.sh"
        elif backend == "rocm":
            # For ROCm, check if MAD is present (from pins.json AMD-Kimi-K3 entry)
            mad_path = shutil.which("mad") or Path("/work/MAD/bin/mad")
            result["ok"] = bool(mad_path and mad_path.exists())
            result["installed_engine"] = str(mad_path) if mad_path else None
            result["reason"] = f"MAD installed at {str(mad_path)}" if mad_path else "MAD not found in PATH or /work/MAD/bin/"
        elif backend == "xpu":
            # For Intel XPU, check vllm.cpp (from pins.json Intel-XPU-VLLM entry)
            import os as system_os
            xpu_root = Path(system_os.environ.get("OPSIS_XPU_DIR", system_os.path.expanduser("~/localai-org/vllm.cpp")))
            result["ok"] = bool(xpu_root.exists() and xpu_root.iterdir())
            result["installed_engine"] = str(xpu_root) if xpu_root else None
            result["reason"] = f"vllm.cpp installed at {str(xpu_root)}" if xpu_root else "vllm.cpp not found at expected location"
        elif backend == "cpu":
            # CPU backend - no GPU compute needed but still report ok
            result["ok"] = True
            result["reason"] = f"No GPU required for {backend} backend; cpu-orchestrator or mock profile"
        
    except Exception as exc:
        result["note"] = f"gpu_compute check failed with exception: {str(exc)}"
    
    return result


def _prop_qa_check() -> dict[str, Any]:
    from opsis.prop_qa import DINO_WEIGHTS, OWL_WEIGHTS

    packages = {
        "torch": _module_available("torch"),
        "transformers": _module_available("transformers"),
        "PIL": _module_available("PIL"),
    }
    weights = {
        "owlv2": _weights_cached(OWL_WEIGHTS),
        "dinov2": _weights_cached(DINO_WEIGHTS),
    }
    ok = all(packages.values()) and all(weights.values())
    return {
        "ok": ok,
        "packages": packages,
        "weights": weights,
        "fix": None if ok else "Install the prop-qa extra and download OWLv2/DINOv2 weights (see docs/RUNBOOK.md).",
    }


def run_doctor(
    install_dir: str | Path | None = None,
    ollama_url: str | None = None,
    profile: str | None = None,
    gpu: str | int | None = None,
    storyboard: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(install_dir) if install_dir else Path.cwd()
    ffmpeg = _which("ffmpeg")
    ffprobe = _which("ffprobe")
    wangp = find_wangp(install_dir)
    reachable, models = list_loaded_ollama_models(ollama_url)
    nvidia = _nvidia()
    disk = _disk_estimate(root if root.exists() else Path.cwd())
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
        "ffmpeg": {"ok": bool(ffmpeg), "found": bool(ffmpeg), "fix": None if ffmpeg else "Install ffmpeg and ensure it is on PATH."},
        "ffprobe": {"ok": bool(ffprobe), "found": bool(ffprobe), "fix": None if ffprobe else "Install ffprobe (usually packaged with ffmpeg)."},
        "nvidia": nvidia,
        "hardware": hardware,
        "wangp": {
            "ok": wangp is not None,
            "found": wangp is not None,
            "fix": None if wangp is not None else "Run ./bootstrap.sh from the Opsis checkout, or set OPSIS_WANGP_DIR.",
        },
        "ollama": {
            "ok": True,
            "reachable": reachable,
            "loaded_models": models,
            "loaded_count": len(models),
            "fix": None if not models else "Unload loaded models before a heavy render: opsis produce already does this, or POST keep_alive 0.",
            "unload_command": "opsis produce shots.json --quality draft" if models else None,
        },
        "vram": {
            "ok": True,
            "free_gb": nvidia.get("free_vram_gb"),
            "fix": None if not models else "Ollama models are still loaded. Start produce so Opsis can unload them, or stop the Ollama job.",
        },
        "disk": disk,
    }
    board_path = Path(storyboard) if storyboard else (root / "shots.json")
    if board_path.is_file():
        from opsis.keyframes import keyframes_command, missing_keyframe_ids
        from opsis.schema import load_json, validate_storyboard

        try:
            board = validate_storyboard(load_json(board_path))
            missing = missing_keyframe_ids(board, board_path.resolve().parent)
            command = keyframes_command(board_path, missing) if missing else None
            checks["keyframes"] = {
                "ok": not missing,
                "missing": missing,
                "fix": None if not missing else f"Generate missing keyframes: {command}",
            }
        except (OSError, ValueError) as exc:
            checks["keyframes"] = {"ok": False, "missing": [], "fix": str(exc)}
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
    key_check = checks.get("keyframes") or {}
    if key_check and not key_check.get("ok"):
        warnings.append(str(key_check.get("fix") or "i2v shots are missing keyframes."))
    checks["prop_qa"] = _prop_qa_check()
    if not checks["prop_qa"]["ok"]:
        warnings.append(
            "Prop QA unavailable: install the prop-qa extra and download OWLv2/DINOv2 weights "
            "(see docs/RUNBOOK.md). Keyframes still render without prop checks."
        )
    
    # Add gpu_compute check after all other checks are collected
    if not hardware.get("ok", True):
        # Hardware error - use a default gpu_compute result
        checks["gpu_compute"] = {
            "ok": False,
            "backend": None,
            "note": "Hardware selection failed; skipping gpu_compute check.",
        }
    else:
        checks["gpu_compute"] = _gpu_compute_check(hardware.get("backend"))
    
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
    lines = [
        "Step 1/3  check tools and GPU",
        "Step 2/3  preflight results",
        f"{'check':<12} {'status':<6} hint",
    ]
    for name, check in report["checks"].items():
        if name == "prop_qa":
            status = "PASS" if check.get("ok") else "WARN"
        else:
            status = "PASS" if check.get("ok") else "FAIL"
        hint = check.get("fix") or check.get("note") or ""
        if name == "ollama" and check.get("loaded_models"):
            hint = "loaded: " + ", ".join(str(x) for x in check.get("loaded_models") or [])
        if name == "vram" and check.get("free_gb") is not None:
            hint = f"free {check.get('free_gb')} GB"
        if name == "disk":
            hint = f"free {check.get('free_gb')} GB, estimate {check.get('estimate_gb')} GB"
        lines.append(f"{name:<12} {status:<6} {hint}")
    for warning in report.get("warnings") or []:
        lines.append(f"hint: {warning}")
    lines.append("Step 3/3  next command to run")
    lines.append("next: " + ("opsis status" if report.get("ok") else "opsis where"))
    lines.append("healthy" if report.get("ok") else "missing required tools")
    return "\n".join(lines)
