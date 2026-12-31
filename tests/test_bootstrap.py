"""Bootstrap script checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bootstrap_syntax() -> None:
    proc = subprocess.run(["bash", "-n", str(ROOT / "bootstrap.sh")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_bootstrap_dry_run() -> None:
    proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--dry-run", "--skip-models", "--profile", "24gb-3090"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "dry-run complete" in proc.stdout
    assert "Wan2GP" in proc.stdout


def test_bootstrap_plan_only() -> None:
    proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--profile", "plan-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "plan-only" in proc.stdout


def test_bootstrap_rocm() -> None:
    """Test bootstrap.sh --rocm flag for AMD ROCm profile."""
    proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--rocm", "--profile", "test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,  # Allow model prefetch time
    )
    assert proc.returncode == 0, (proc.stdout + proc.stderr)
    assert "ROCM" in proc.stdout or "rocm" in proc.stdout.lower()
