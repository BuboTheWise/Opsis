"""WanGP per-attempt timeout defaults and override."""

from __future__ import annotations

import pytest

from opsis.backends import shot_timeout_s


def test_timeout_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPSIS_SHOT_TIMEOUT_S", raising=False)
    assert shot_timeout_s("draft") == 3600
    assert shot_timeout_s("fast") == 3600
    assert shot_timeout_s("final") == 14400
    assert shot_timeout_s() == 3600


def test_explicit_override_applies_to_every_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPSIS_SHOT_TIMEOUT_S", "120")
    assert shot_timeout_s("draft") == 120
    assert shot_timeout_s("fast") == 120
    assert shot_timeout_s("final") == 120
    assert shot_timeout_s() == 120


def test_invalid_override_uses_quality_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPSIS_SHOT_TIMEOUT_S", "nope")
    assert shot_timeout_s("final") == 14400
    assert shot_timeout_s("draft") == 3600
    monkeypatch.setenv("OPSIS_SHOT_TIMEOUT_S", "0")
    assert shot_timeout_s("final") == 14400
    assert shot_timeout_s() == 3600
