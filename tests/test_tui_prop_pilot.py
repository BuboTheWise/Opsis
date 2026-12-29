"""TUI prop pilot launch, checkpoint resume, and verdict display."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.prop_pilot import format_verdict_table
from opsis.tui import OpsisApp
from opsis.ui_controller import build_command


def test_prop_pilot_command_uses_marked_shots(tmp_path: Path) -> None:
    board = tmp_path / "shots.json"
    board.write_text("{}", encoding="utf-8")
    config = {
        "input": str(board),
        "out_dir": str(tmp_path / "renders"),
        "backend": "mock",
        "prop_pilot_seeds": "11,22,33",
    }
    argv = build_command(config, {"active_step": "keyframes", "options": {}}, "prop-pilot", ["shot-001", "shot-002", "shot-003"])
    assert "prop-pilot" in argv
    assert "shot-001,shot-002,shot-003" in argv
    assert "11,22,33" in argv


def test_verdict_table_includes_report_path() -> None:
    text = format_verdict_table({
        "verdict": "incomplete",
        "report_path": "/tmp/prop-pilot-report.json",
        "rows": [{"shot": "shot-001", "arm": "new", "seed": 11, "detected": None, "similarity": None, "scale_ratio": None}],
    })
    assert "incomplete" in text
    assert "shot-001" in text
    assert "/tmp/prop-pilot-report.json" in text


def test_prop_pilot_key_requires_three_marked_shots(tmp_path: Path) -> None:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [{"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"}],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    config = {
        "input": str(path.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": None,
        "quality_changed": False,
    }

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("P")
            await pilot.pause()
            assert app._status_message == "Mark exactly three prop shots, then press P."
            report = tmp_path / "prop-pilot"
            report.mkdir()
            (report / "prop-pilot-report.json").write_text(json.dumps({
                "verdict": "incomplete",
                "rows": [],
            }), encoding="utf-8")
            app._status_message = None
            app.refresh_view()
            assert "Prop pilot verdict: incomplete" in str(app._status_message)
            assert "prop-pilot-report.json" in str(app._status_message)

    asyncio.run(run())
