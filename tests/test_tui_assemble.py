"""Headless TUI assemble progress rows and completion banner."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.qa_loop import produce
from opsis.reuse import has_audio
from opsis.tui import OpsisApp
from opsis.ui_controller import build_command
from opsis.ui_manifest import load_state


def _widget_text(widget) -> str:
    rendered = widget.render()
    plain = getattr(rendered, "plain", None)
    return str(plain if plain is not None else rendered)


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    audio = tmp_path / "tracks" / "demo" / "audio" / "song.wav"
    audio.parent.mkdir(parents=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=4", str(audio)],
        check=True,
    )
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 4.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "audio": "tracks/demo/audio/song.wav",
        "source": {"kind": "audio", "path": "tracks/demo/audio/song.wav"},
        "shots": [
            {"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"},
            {"id": "shot-002", "start_s": 2.0, "end_s": 4.0, "duration_s": 2.0, "seed": 2, "mode": "i2v"},
        ],
    }
    nested = tmp_path / "video" / "v1"
    nested.mkdir(parents=True)
    shots = nested / "shots.json"
    shots.write_text(json.dumps(board), encoding="utf-8")
    out = nested / "renders"
    manifest, code = produce(shots, out, backend_name="mock", audio=audio, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0, manifest
    (out / "final.mp4").unlink(missing_ok=True)
    return shots, out, audio


def test_tui_assemble_command_uses_storyboard_audio(tmp_path: Path) -> None:
    shots, out, audio = _project(tmp_path)
    config = {
        "input": str(shots.resolve()),
        "out_dir": str(out.resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }
    state = load_state(shots, out, step="assemble", backend="mock")
    argv = build_command(config, {**state, "active_step": "assemble"}, "start")
    assert "--audio" in argv
    assert str(audio.resolve()) in argv


def test_tui_assemble_progress_rows_and_banner(tmp_path: Path) -> None:
    shots, out, _audio = _project(tmp_path)
    config = {
        "input": str(shots.resolve()),
        "out_dir": str(out.resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }

    async def run() -> None:
        app = OpsisApp(config)
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.pause()
            await pilot.press("4")
            await pilot.pause()
            table = app.query_one("#ui-items")
            scroll_y = table.scroll_y
            cursor_row = table.cursor_row
            await pilot.press("s")
            seen_assembling = False
            seen_assembled = False
            seen_status = False
            deadline = time.time() + 40
            while time.time() < deadline:
                app.controller.poll()
                app.refresh_view()
                message = _widget_text(app.query_one("#ui-message"))
                if "Assembling" in message:
                    seen_status = True
                statuses = [str(table.get_row_at(i)[2]) for i in range(table.row_count)]
                if "assembling" in statuses:
                    seen_assembling = True
                if "assembled" in statuses:
                    seen_assembled = True
                assert table.scroll_y == scroll_y
                if cursor_row is not None:
                    assert table.cursor_row == cursor_row
                if not app.controller.running and (out / "final.mp4").is_file():
                    break
                await pilot.pause(0.1)
            app.controller.poll()
            app.refresh_view()
            banner = _widget_text(app.query_one("#ui-alert"))
            idle = _widget_text(app.query_one("#ui-message"))
            assert seen_status, "status line never showed Assembling progress"
            assert seen_assembling or seen_assembled, statuses
            assert "Assemble complete:" in banner
            assert "audio muxed" in banner
            assert "audio stream present" in banner
            assert "exists" in idle and "ffplay" in idle
            assert (out / "final.mp4").is_file()
            assert has_audio(out / "final.mp4")
            # Produce QA text is still available on the row after assemble.
            assert table.get_row_at(0)[6] is not None
            await pilot.press("q")

    asyncio.run(run())
