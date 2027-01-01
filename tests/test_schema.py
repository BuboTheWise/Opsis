"""Test schema registration of new backends and profiles."""

from __future__ import annotations

import pytest
from opsis.schema import ALLOWED_BACKENDS, ALLOWED_PROFILES


def test_allowed_backends_includes_new_gpu_types():
    """Verify that the allowed backends include GPU compute backends."""
    assert "rocm" in ALLOWED_BACKENDS
    assert "xpu" in ALLOWED_BACKENDS
    assert "cuda" in ALLOWED_BACKENDS


def test_allowed_profiles_includes_amd_and_intel():
    """Verify that the allowed profiles include AMD ROCm and Intel XPU variants."""
    assert "amd-rocm-24g" in ALLOWED_PROFILES
    assert "amd-rocm-16g" in ALLOWED_PROFILES
    assert "intel-xpu" in ALLOWED_PROFILES


def test_nvidia_profiles_still_present():
    """Ensure NVIDIA profiles are still in the allowed set."""
    assert "nvidia-24g" in ALLOWED_PROFILES
    assert "nvidia-16g" in ALLOWED_PROFILES
    assert "nvidia-12g" in ALLOWED_PROFILES


def test_mock_backend_still_allowed():
    """Ensure mock backend is still available for testing."""
    assert "mock" in ALLOWED_BACKENDS


def test_wangp_backends_still_allowed():
    """Ensure WangP backends are still allowed."""
    assert "wangp-cli" in ALLOWED_BACKENDS
    assert "wangp-mcp" in ALLOWED_BACKENDS
    assert "comfyui" in ALLOWED_BACKENDS
