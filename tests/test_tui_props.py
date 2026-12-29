"""TUI prop QA badges and prop review hotkey."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.tui import OpsisApp
from opsis.ui_manifest import load_state
from opsis.ui_progress import format_prop_badge


def test_prop_badges_map_each_status() -> None:
    assert format_prop_badge({"status": "passed", "results": [{"reason": "OK", "status": "passed"}]}) == "OK"
    assert format_prop_badge({"status": "failed", "results": [{"reason": "PROP_MISSING", "status": "failed"}]}) == "MISS"
    assert format_prop_badge({"status": "failed", "results": [{"reason": "PROP_OFF_MODEL", "status": "failed"}]}) == "OFF"
    assert format_prop_badge({
        "status": "passed",
        "results": [{"reason": "OK", "status": "passed", "warnings": ["PROP_SCALE_DRIFT"]}],
    }) == "SCALE"
    assert format_prop_badge({"status": "skipped", "results": [{"reason": "PROP_QA_UNAVAILABLE", "status": "skipped"}]}) == "SKIP"
    assert format_prop_badge(None) == ""


def _project(tmp_path: Path, *, prop_qa: dict | None) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 2.0,
            "duration_s": 2.0,
            "seed": 1,
            "mode": "i2v",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    keys = tmp_path / "keyframes"
    keys.mkdir()
    record = {"status": "passed", "output": "shot-001.png"}
    if prop_qa is not None:
        record["prop_qa"] = prop_qa
    (keys / "manifest.json").write_text(json.dumps({"keyframes": {"shot-001": record}}), encoding="utf-8")
    return path


def test_old_manifest_shows_blank_badge(tmp_path: Path) -> None:
    path = _project(tmp_path, prop_qa=None)
    state = load_state(path, tmp_path / "renders", step="keyframes")
    assert format_prop_badge(state["items"][0].get("prop_qa")) == ""


def test_prop_review_hotkey_messages(tmp_path: Path) -> None:
    path = _project(tmp_path, prop_qa={"status": "passed", "results": [{"reason": "OK", "status": "passed"}]})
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
            await pilot.press("p")
            await pilot.pause()
            assert app._status_message == "No prop-review.png yet. Run keyframes with prop QA first."
            review = tmp_path / "keyframes" / "prop-review.png"
            review.write_bytes(b"png")
            app.controller.refresh()
            await pilot.press("p")
            await pilot.pause()
            assert app._status_message == str(review.resolve())

    asyncio.run(run())
