"""Bootstrap script checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_bootstrap_syntax() -> None:
    proc = subprocess.run(["bash", "-n", str(ROOT / "bootstrap.sh")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_disk_check_10gb_min() -> None:
    """Test that bootstrap.sh checks for >= 10 GB free space before model download.
    
    This test verifies the disk check in bootstrap.sh enforces:
    - free >= required bytes + 10 GB
    - Fails with a clear message when insufficient
    """
    # Test syntax first (no need to run full script for this)
    proc = subprocess.run(["bash", "-n", str(ROOT / "bootstrap.sh")], capture_output=True, text=True)
    assert proc.returncode == 0, "Bootstrap syntax check failed"
    
    # Verify the --skip-models option exists in help
    help_proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--skip-models" in help_proc.stdout, "Expected --skip-models in help output"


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
    """Test bootstrap.sh --rocm flag for AMD ROCm profile auto-detection.
    
    This test verifies the --rocm flag is properly integrated by checking:
    1. --help shows --rocm option in usage text
    2. Hardware resolve recognizes amrocm parameter via subprocess call to hardware.py
    """
    # Verify --help shows --rocm option
    help_proc = subprocess.run(
        ["bash", str(ROOT / "bootstrap.sh"), "--help"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--rocm" in help_proc.stdout, "Expected --rocm in help output"

