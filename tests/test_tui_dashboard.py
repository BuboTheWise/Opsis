"""Headless Textual dashboard checks."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.tui import IDLE_HINT, HelpModal, OpsisApp
from opsis.ui_state import make_item


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 4.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "profile": "24gb-3090",
        "shots": [
            {"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"},
            {"id": "shot-002", "start_s": 2.0, "end_s": 4.0, "duration_s": 2.0, "seed": 2, "mode": "i2v"},
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _config(tmp_path: Path) -> dict:
    shots = _board(tmp_path)
    return {
        "input": str(shots.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }


def test_dashboard_widgets_and_health(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.query_one("#ui-header")
            assert app.query_one("#ui-steps")
            assert app.query_one("#ui-health")
            assert app.query_one("#ui-alert")
            assert app.query_one("#ui-items")
            assert app.query_one("#ui-progress")
            assert app.query_one("#ui-log")
            health = str(app.query_one("#ui-health").render())
            assert "Passed" in health
            assert "Failed" in health
            assert "Pending" in health
            await pilot.press("2")
            await pilot.pause()
            assert app.controller.state["active_step"] == "keyframes"
            await pilot.press("3")
            await pilot.press("space")
            await pilot.press("i")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.press("q")

    asyncio.run(run())


def test_anomaly_banner_and_failure_detail(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            items = app.controller.state["items"]
            items[0]["status"] = "failed"
            items[0]["error"] = "RESOLUTION_MISMATCH (got 832x464, expected 832x480)"
            items[1]["status"] = "failed"
            items[1]["error"] = "RESOLUTION_MISMATCH (got 832x464, expected 832x480)"
            app.refresh_view()
            alert = str(app.query_one("#ui-alert").render())
            assert "RESOLUTION_MISMATCH" in alert
            assert "consecutive" in alert
            inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "832x464" in inspector
            await pilot.press("q")

    asyncio.run(run())


def test_timing_columns_and_retry_qa(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            table = app.query_one("#ui-items")
            labels = [str(col.label) for col in table.columns.values()]
            assert labels[:6] == ["ID", "Section", "Status", "Exp/Meas", "Render", "Attempt"]
            items = app.controller.state["items"]
            items[0]["status"] = "passed"
            items[0]["expected_duration_s"] = 2.0
            items[0]["measured_duration_s"] = 2.0
            items[0]["render_s"] = 75
            items[1]["status"] = "running"
            items[1]["attempt"] = 2
            items[1]["error"] = "FROZEN_CLIP"
            items[1]["expected_duration_s"] = 2.0
            items[1]["measured_duration_s"] = 2.0
            items[1]["render_s"] = 20
            items[1]["render_started_elapsed_s"] = 0
            app.controller.state["run"]["elapsed_s"] = 80
            app.highlight_id = "shot-002"
            app.refresh_view()
            row = table.get_row("shot-001")
            assert "2.00s / 2.00s" in str(row[3])
            assert "1m 15s" in str(row[4])
            retry_row = table.get_row("shot-002")
            assert "FROZEN_CLIP" in str(retry_row[6])
            inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "FROZEN_CLIP" in inspector
            assert "Clip:" in inspector
            alert = str(app.query_one("#ui-alert").render())
            assert "Retrying shot-002 (attempt 2/3)" in alert
            assert "FROZEN_CLIP" in alert
            assert "systemic problem" not in alert
            await pilot.press("q")

    asyncio.run(run())


def _widget_text(widget) -> str:
    rendered = widget.render()
    plain = getattr(rendered, "plain", None)
    return str(plain if plain is not None else rendered)


def test_idle_hint_appears(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert not app.controller.running
            message = _widget_text(app.query_one("#ui-message"))
            assert message == IDLE_HINT
            assert "press s to start/resume" in message
            assert "? for help" in message
            await pilot.press("q")

    asyncio.run(run())


def test_help_modal_opens_and_closes(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("?")
            await pilot.pause()
            assert isinstance(app.screen, HelpModal)
            help_text = _widget_text(app.screen.query_one("#ui-help"))
            assert "Keyframes" in help_text
            assert "Produce" in help_text
            assert "Detach safely" in help_text
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, HelpModal)
            await pilot.press("?")
            await pilot.pause()
            assert isinstance(app.screen, HelpModal)
            await pilot.press("?")
            await pilot.pause()
            assert not isinstance(app.screen, HelpModal)
            message = _widget_text(app.query_one("#ui-message"))
            assert message == IDLE_HINT
            await pilot.press("q")

    asyncio.run(run())


def test_narrow_layout(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()
            body = app.query_one("#ui-body")
            assert body.styles.layout.name == "vertical" or str(body.styles.layout) == "vertical"
            await pilot.press("q")

    asyncio.run(run())
