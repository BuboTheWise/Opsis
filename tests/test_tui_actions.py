"""Interactive TUI actions with the mock backend."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.tui import OpsisApp


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "profile": "24gb-3090",
        "shots": [
            {
                "id": "shot-001",
                "start_s": 0.0,
                "end_s": 2.0,
                "duration_s": 2.0,
                "seed": 11,
                "mode": "i2v",
                "keyframe_prompt": "scene",
                "motion_prompt": "slow camera move",
            }
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    keys = tmp_path / "keyframes"
    keys.mkdir()
    keys.joinpath("shot-001.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
        )
    )
    return path


def _config(tmp_path: Path) -> dict:
    shots = _board(tmp_path)
    return {
        "input": str(shots.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": None,
        "quality_changed": False,
    }


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    return True


def test_start_produce_and_reroll(tmp_path: Path) -> None:
    config = _config(tmp_path)

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            await pilot.press("y")
            deadline = time.time() + 40
            while time.time() < deadline and (
                app.controller.running or app.controller.state["items"][0]["status"] not in {"passed", "reused"}
            ):
                await pilot.pause(0.25)
            assert app.controller.state["items"][0]["status"] in {"passed", "reused"}
            await pilot.press("r")
            deadline = time.time() + 40
            while time.time() < deadline and app.controller.running:
                await pilot.pause(0.25)
            await pilot.press("v")
            await pilot.press("b")
            await pilot.press("q")

    asyncio.run(run())


def test_quit_detaches_and_stop_cancels(tmp_path: Path, monkeypatch) -> None:
    config = _config(tmp_path)
    Path(config["out_dir"]).mkdir()
    monkeypatch.setattr(
        "opsis.ui_controller.build_command",
        lambda *a, **k: [__import__("sys").executable, "-c", "import time; time.sleep(30)"],
    )

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.press("3")
            await pilot.pause()
            await pilot.press("s")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause(0.3)
            pid = int(app.controller.job["pid"])
            await pilot.press("q")
        assert _alive(pid)
        app2 = OpsisApp(config)
        async with app2.run_test(size=(120, 40)) as pilot:
            await pilot.pause(0.3)
            assert app2.controller.running
            await pilot.press("x")
            await pilot.pause()
            await pilot.press("y")
            deadline = time.time() + 8
            while time.time() < deadline and _alive(pid):
                await pilot.pause(0.2)
            assert not _alive(pid)
            await pilot.press("q")

    asyncio.run(run())
