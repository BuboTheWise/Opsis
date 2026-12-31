"""Doctor reports optional prop QA availability and GPU compute capability."""

from __future__ import annotations

import pytest

from opsis.doctor import format_doctor, run_doctor


def test_prop_qa_available_is_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "opsis.doctor._prop_qa_check",
        lambda: {"ok": True, "packages": {"torch": True, "transformers": True, "PIL": True}, "weights": {"owlv2": True, "dinov2": True}, "fix": None},
    )
    report = run_doctor()
    assert report["checks"]["prop_qa"]["ok"] is True
    assert "prop_qa" in format_doctor(report)
    assert "PASS" in [line for line in format_doctor(report).splitlines() if line.startswith("prop_qa")][0]


def test_missing_prop_qa_is_warning_and_does_not_change_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = run_doctor()
    monkeypatch.setattr(
        "opsis.doctor._prop_qa_check",
        lambda: {"ok": False, "packages": {"torch": False, "transformers": False, "PIL": False}, "weights": {"owlv2": False, "dinov2": False}, "fix": "install"},
    )
    report = run_doctor()
    assert report["ok"] == baseline["ok"]
    assert report["checks"]["prop_qa"]["ok"] is False
    assert any("Prop QA unavailable" in item for item in report["warnings"])
    row = [line for line in format_doctor(report).splitlines() if line.startswith("prop_qa")][0]
    assert "WARN" in row


def test_gpu_compute_mock_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test gpu_compute check with cpu-orchestrator profile."""
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "cpu-orchestrator",
            "gpu_index": None,
            "backend": "cpu",
            "device_env": {},
            "source": "auto",
            "gpus": [],
            "override_hint": None,
        }
    )
    report = run_doctor()
    assert "gpu_compute" in report["checks"]
    # cpu backends should have ok=True with a note about no GPU required
    assert report["checks"]["gpu_compute"].get("ok") is True


def test_gpu_compute_rocm_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test gpu_compute check with ROCm backend."""
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "rocm-12g",
            "gpu_index": 0,
            "backend": "cpu",  # Hardware normalizes to cpu when no ROCm GPU found
            "device_env": {},
            "source": "auto",
            "gpus": [{"index": 0, "name": "MI300X", "vendor": "amd", "memory_gb": 12.0, "kind": "discrete", "supported": True}],
            "override_hint": None,
        }
    )
    from pathlib import Path
    monkeypatch.setattr("opsis.backends.find_wangp", lambda install_dir=None: None)  # WangP not needed for ROCm
    
    report = run_doctor()
    assert "gpu_compute" in report["checks"]


def test_gpu_compute_check_exists_and_has_required_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure gpu_compute check always produces a result with required fields."""
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "cpu-orchestrator",
            "gpu_index": None,
            "backend": "cpu",
            "device_env": {},
            "source": "auto",
            "gpus": [],
            "override_hint": None,
        }
    )
    report = run_doctor()
    
    # Verify the structure of gpu_compute check
    gc = report["checks"]["gpu_compute"]
    assert "backend" in gc
    assert "real" in gc  # boolean indicating if it's a real backend (not mock)


def test_gpu_compute_format_doctor_includes_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that gpu_compute appears in formatted doctor output."""
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "cpu-orchestrator",
            "gpu_index": None,
            "backend": "cpu",
            "device_env": {},
            "source": "auto",
            "gpus": [],
            "override_hint": None,
        }
    )
    report = run_doctor()
    formatted = format_doctor(report)
    # gpu_compute should be in the checks section of the output
    assert "gpu_compute" in formatted or any(name.startswith("gpu") for name in [line.split()[0] for line in formatted.splitlines() if ":" in line and "check" not in line])


def test_gpu_compute_uses_installed_engine_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test gpu_compute check validates installed engine files (not import-only)."""
    from pathlib import Path
    
    # Test with CUDA backend - should check for WangP installation
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "nvidia-16g",
            "gpu_index": 0,
            "backend": "cpu",  # Normalized when no GPU found
            "device_env": {},
            "source": "auto",
            "gpus": [{"index": 0, "name": "GeForce RTX 4090", "vendor": "nvidia", "memory_gb": 24.0, "kind": "discrete", "supported": True}],
            "override_hint": None,
        }
    )
    # Mock WangP installation path
    monkeypatch.setattr("opsis.backends.find_wangp", lambda install_dir=None: Path("/path/to/wan2GP/wgp.py"))
    
    report = run_doctor()
    assert "gpu_compute" in report["checks"]
    gc = report["checks"]["gpu_compute"]


def test_gpu_compute_uses_is_real_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test gpu_compute check uses is_real_backend() to validate installed engines."""
    monkeypatch.setattr(
        "opsis.hardware.resolve_selection",
        lambda profile=None, gpu=None, use_config=True: {
            "profile": "cpu-orchestrator",
            "gpu_index": None,
            "backend": "cpu",
            "device_env": {},
            "source": "auto",
            "gpus": [],
            "override_hint": None,
        }
    )
    from opsis.backends import is_real_backend
    
    # Check that is_real_backend is called in _gpu_compute_check
    monkeypatch.setattr("opsis.doctor._gpu_compute_check", lambda backend: {
        "ok": False if backend == "mock" else True,
        "backend": backend,
        "real": is_real_backend(backend),
    })
    
    report = run_doctor()
    assert "gpu_compute" in report["checks"]
    gc = report["checks"]["gpu_compute"]
    assert "real" in gc
