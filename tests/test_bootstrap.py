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


def test_bootstrap_runs_gpu_smoke_after_wangp() -> None:
    text = (ROOT / "bootstrap.sh").read_text(encoding="utf-8")
    wangp = text.find("WanGP requirements installed")
    smoke = text.find("python -m opsis.gpu_smoke")
    if smoke < 0:
        smoke = text.find("-m opsis.gpu_smoke")
    failures = text.find('FAILURES+=("GPU smoke test")')
    assert wangp != -1
    assert smoke != -1
    assert failures != -1
    assert wangp < smoke


def test_bootstrap_plan_only() -> None:
    proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--profile", "plan-only"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "plan-only" in proc.stdout
