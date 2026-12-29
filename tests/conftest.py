"""Shared test fixtures."""

from __future__ import annotations

import pytest

from opsis.qa import set_qa_cli_overrides


@pytest.fixture(autouse=True)
def _reset_qa_cli_overrides() -> None:
    set_qa_cli_overrides(None)
    yield
    set_qa_cli_overrides(None)
