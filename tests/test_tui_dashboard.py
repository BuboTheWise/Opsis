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
            table = app.query_one("#ui-items")
            labels = [str(col.label) for col in table.columns.values()]
            assert "Clip E/M" in labels
            assert "Render" in labels
            row = table.get_row_at(0)
            assert "2.00s / --" in str(row[3])
            assert str(row[4]) == "--"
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
            items[0]["status"] = "running"
            items[0]["attempt"] = 2
            items[1]["status"] = "passed"
            items[1]["error"] = None
            app.refresh_view()
            retry_alert = str(app.query_one("#ui-alert").render())
            assert "Retrying shot-001 (attempt 2/3)" in retry_alert
            assert "RESOLUTION_MISMATCH" in retry_alert
            retry_inspector = str(app.query_one("#ui-inspect-pane").render())
            assert "RESOLUTION_MISMATCH" in retry_inspector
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
            assert "You are on Step 2 Keyframes" in message
            assert "s starts stills" in message
            header = _widget_text(app.query_one("#ui-header"))
            assert "Step 2 Keyframes" in header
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
            assert "You are on Step 2 Keyframes" in message
            await pilot.press("q")

    asyncio.run(run())


def _long_board(tmp_path: Path, count: int = 46) -> Path:
    shots = []
    for i in range(count):
        start = float(i)
        shots.append({
            "id": f"shot-{i + 1:03d}",
            "start_s": start,
            "end_s": start + 1.0,
            "duration_s": 1.0,
            "seed": i + 1,
            "mode": "i2v",
        })
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": float(count),
        "fps": 24,
        "width": 832,
        "height": 480,
        "profile": "24gb-3090",
        "shots": shots,
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _long_config(tmp_path: Path) -> dict:
    shots = _long_board(tmp_path)
    return {
        "input": str(shots.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }


def test_refresh_keeps_scroll_and_cursor_past_first_page(tmp_path: Path) -> None:
    config = _long_config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 24)) as pilot:
            await pilot.pause()
            table = app.query_one("#ui-items")
            assert table.row_count == 46
            table.focus()
            await pilot.pause()
            assert table.max_scroll_y > 0
            target = 30
            table.move_cursor(row=target)
            await pilot.pause()
            assert table.cursor_row == target
            assert table.scroll_y > 0
            cursor_row = table.cursor_row
            scroll_y = table.scroll_y
            highlight = app.highlight_id
            inspector = _widget_text(app.query_one("#ui-inspect-pane"))
            assert f"shot-{target + 1:03d}" in inspector
            for _ in range(6):
                app.refresh_view()
                assert table.cursor_row == cursor_row
                assert table.scroll_y == scroll_y
                await pilot.pause()
                assert table.cursor_row == cursor_row
                assert table.scroll_y == scroll_y
            assert app.highlight_id == highlight
            inspector_after = _widget_text(app.query_one("#ui-inspect-pane"))
            assert f"shot-{target + 1:03d}" in inspector_after
            await pilot.press("q")

    asyncio.run(run())


def test_keyboard_and_wheel_scroll_all_rows(tmp_path: Path) -> None:
    config = _long_config(tmp_path)

    async def run() -> None:
        from textual import events

        app = OpsisApp(config)
        async with app.run_test(size=(120, 24)) as pilot:
            await pilot.pause()
            table = app.query_one("#ui-items")
            table.focus()
            await pilot.pause()
            for index in range(1, 46):
                await pilot.press("down")
                await pilot.pause()
                app.refresh_view()
                assert table.cursor_row == index
                inspector = _widget_text(app.query_one("#ui-inspect-pane"))
                assert f"shot-{index + 1:03d}" in inspector
            assert table.scroll_y > 0
            seen_scroll = table.scroll_y
            await pilot._post_mouse_events([events.MouseScrollUp], "#ui-items", times=8)
            await pilot.pause()
            app.refresh_view()
            await pilot.pause()
            inspector = _widget_text(app.query_one("#ui-inspect-pane"))
            row = table.cursor_row or 0
            assert f"shot-{row + 1:03d}" in inspector
            assert table.scroll_y <= seen_scroll
            await pilot.press("q")

    asyncio.run(run())


def test_inspect_shows_qa_stats_and_old_manifest_code(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    renders = tmp_path / "renders"
    clip_dir = renders / "shots"
    clip_dir.mkdir(parents=True)
    (clip_dir / "shot-001-a1.mp4").write_bytes(b"clip")
    (clip_dir / "shot-002-a1.mp4").write_bytes(b"clip")
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "failed",
        "backend": "mock",
        "attempts": [
            {
                "shot_id": "shot-001",
                "attempt": 1,
                "seed": 1,
                "status": "failed",
                "output": "shots/shot-001-a1.mp4",
                "failure_codes": ["FROZEN_CLIP"],
                "failure_details": ["FROZEN_CLIP"],
                "qa_stats": {
                    "motion": 0.52,
                    "black_ratio": 0.0,
                    "max_luma_jump": 1.2,
                    "mean_luma": 40.0,
                    "frame_count": 48,
                    "frozen_threshold": 0.8,
                    "duration_s": 2.0,
                    "fps": 24.0,
                    "width": 832,
                    "height": 480,
                },
            },
            {
                "shot_id": "shot-002",
                "attempt": 1,
                "seed": 2,
                "status": "failed",
                "output": "shots/shot-002-a1.mp4",
                "failure_codes": ["FROZEN_CLIP"],
                "failure_details": ["FROZEN_CLIP"],
                "qa_probe": {"duration_s": 1.5},
            },
        ],
        "selected_clips": {
            "shot-001": {"status": "failed", "output": "shots/shot-001-a1.mp4"},
            "shot-002": {"status": "failed", "output": "shots/shot-002-a1.mp4"},
        },
        "failed_shots": ["shot-001", "shot-002"],
    }
    (renders / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "input": str(shots.resolve()),
        "out_dir": str(renders.resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("3")
            await pilot.pause()
            inspector = _widget_text(app.query_one("#ui-inspect-pane"))
            assert "FROZEN_CLIP" in inspector
            assert "motion 0.52 (frozen below 0.80)" in inspector
            await pilot.press("i")
            await pilot.pause()
            modal = _widget_text(app.screen.query_one("#ui-inspect"))
            assert "motion 0.52 (frozen below 0.80)" in modal
            await pilot.press("escape")
            await pilot.press("down")
            await pilot.pause()
            old = _widget_text(app.query_one("#ui-inspect-pane"))
            assert "FROZEN_CLIP" in old
            assert "motion 0.52" not in old
            await pilot.press("q")

    asyncio.run(run())


def test_inspect_shows_low_motion_warning(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    renders = tmp_path / "renders"
    clip_dir = renders / "shots"
    clip_dir.mkdir(parents=True)
    (clip_dir / "shot-001-a1.mp4").write_bytes(b"clip")
    (clip_dir / "shot-002-a1.mp4").write_bytes(b"clip")
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "passed",
        "backend": "mock",
        "attempts": [
            {
                "shot_id": "shot-001",
                "attempt": 1,
                "seed": 1,
                "status": "passed",
                "output": "shots/shot-001-a1.mp4",
                "failure_codes": [],
                "warnings": ["LOW_MOTION"],
                "qa_stats": {
                    "motion": 0.58,
                    "black_ratio": 0.0,
                    "max_luma_jump": 1.2,
                    "mean_luma": 40.0,
                    "frame_count": 48,
                    "frozen_threshold": 0.3,
                    "low_motion_threshold": 0.8,
                    "warnings": ["LOW_MOTION"],
                    "duration_s": 2.0,
                    "fps": 24.0,
                    "width": 832,
                    "height": 480,
                },
            },
            {
                "shot_id": "shot-002",
                "attempt": 1,
                "seed": 2,
                "status": "passed",
                "output": "shots/shot-002-a1.mp4",
                "failure_codes": [],
            },
        ],
        "selected_clips": {
            "shot-001": {"status": "passed", "output": "shots/shot-001-a1.mp4"},
            "shot-002": {"status": "passed", "output": "shots/shot-002-a1.mp4"},
        },
        "failed_shots": [],
    }
    (renders / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "input": str(shots.resolve()),
        "out_dir": str(renders.resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await pilot.press("3")
            await pilot.pause()
            inspector = _widget_text(app.query_one("#ui-inspect-pane"))
            table = app.query_one("#ui-items")
            qa_cell = str(table.get_cell("shot-001", app._item_columns[-2]))
            assert "warn LOW_MOTION" in qa_cell
            assert "LOW_MOTION" in inspector
            assert "motion 0.58 low (warn below 0.80, frozen below 0.30)" in inspector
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
