"""Doctor reports optional prop QA availability as a warning."""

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
