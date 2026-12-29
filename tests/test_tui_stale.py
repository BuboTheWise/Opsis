"""TUI opening step, start confirmation, and stale keyframes or clips."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("textual")

from opsis.keyframes import generate_keyframes
from opsis.qa_loop import produce
from opsis.staleness import keyframe_input_hash, opening_step
from opsis.storyboard import prepare_board
from opsis.tui import HELP_TEXT, OpsisApp, StartModal
from opsis.ui_controller import Controller
from opsis.ui_manifest import load_state

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board(tmp_path: Path, shots: int = 1) -> Path:
    items = []
    for index in range(shots):
        start = float(index * 2)
        items.append({
            "id": f"shot-{index + 1:03d}",
            "start_s": start,
            "end_s": start + 2.0,
            "duration_s": 2.0,
            "seed": 11 + index,
            "mode": "i2v",
            "keyframe_prompt": "a lantern on the bench",
            "motion_prompt": "slow camera move",
        })
    path = tmp_path / "shots.json"
    path.write_text(json.dumps({
        "schema": "opsis-storyboard/1",
        "duration_s": float(shots * 2),
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": items,
    }), encoding="utf-8")
    return path


def _config(path: Path, tmp_path: Path) -> dict:
    return {
        "input": str(path.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
    }


def test_opening_step_prefers_missing_or_stale_keyframes() -> None:
    assert opening_step(
        [{"status": "queued"}],
        [{"status": "queued"}],
        "queued",
    ) == "keyframes"
    assert opening_step(
        [{"status": "stale"}],
        [{"status": "passed"}],
        "queued",
    ) == "keyframes"
    assert opening_step(
        [{"status": "passed"}],
        [{"status": "queued"}],
        "queued",
    ) == "produce"
    assert opening_step(
        [{"status": "passed"}],
        [{"status": "passed"}],
        "queued",
    ) == "assemble"


def test_launch_opens_on_keyframes_when_stills_are_missing(tmp_path: Path) -> None:
    path = _board(tmp_path)
    controller = Controller(_config(path, tmp_path))
    assert controller.state["active_step"] == "keyframes"


def test_changed_prompt_marks_keyframe_stale_and_regenerates(tmp_path: Path) -> None:
    path = _board(tmp_path)
    manifest, code = generate_keyframes(path, tmp_path / "keyframes", backend_name="mock", unload_ollama=False)
    assert code == 0, manifest
    assert manifest["keyframes"]["shot-001"]["prompt_hash"]
    board = json.loads(path.read_text(encoding="utf-8"))
    board["shots"][0]["keyframe_prompt"] = "a lantern and a closed door"
    path.write_text(json.dumps(board), encoding="utf-8")
    state = load_state(path, tmp_path / "renders", step="keyframes", backend="mock")
    assert state["items"][0]["status"] == "stale"
    again, code = generate_keyframes(path, tmp_path / "keyframes", backend_name="mock", unload_ollama=False)
    assert code == 0, again
    assert "shot-001" in again["generated"]
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path)
    assert again["keyframes"]["shot-001"]["prompt_hash"] == keyframe_input_hash(prepared["shots"][0], prepared)


def test_help_says_s_runs_only_the_current_step() -> None:
    assert "never chains through all four steps" in HELP_TEXT


def test_replaced_keyframe_marks_clip_stale_and_resume_rerenders(tmp_path: Path) -> None:
    path = _board(tmp_path)
    generate_keyframes(path, tmp_path / "keyframes", backend_name="mock", unload_ollama=False)
    out = tmp_path / "renders"
    first, code = produce(path, out, backend_name="mock", unload_ollama=False, no_audio=True, quality="draft")
    assert code == 0, first
    before_hash = first["selected_clips"]["shot-001"]["keyframe_sha256"]
    image = tmp_path / "keyframes" / "shot-001.png"
    alt = tmp_path / "alt.png"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1", str(alt)],
        check=True,
        capture_output=True,
    )
    image.write_bytes(alt.read_bytes())
    state = load_state(path, out, step="produce", backend="mock")
    assert state["items"][0]["status"] == "stale"
    second, code = produce(
        path, out, backend_name="mock", unload_ollama=False, no_audio=True, quality="draft", resume=True,
    )
    assert code == 0, second
    assert "shot-001" not in (second.get("incremental") or {}).get("reused", [])
    assert second["selected_clips"]["shot-001"]["keyframe_sha256"] != before_hash
    current = load_state(path, out, step="produce", backend="mock")
    assert current["items"][0]["status"] in {"passed", "reused"}


def test_changed_motion_prompt_marks_clip_stale(tmp_path: Path) -> None:
    path = _board(tmp_path)
    generate_keyframes(path, tmp_path / "keyframes", backend_name="mock", unload_ollama=False)
    out = tmp_path / "renders"
    first, code = produce(path, out, backend_name="mock", unload_ollama=False, no_audio=True, quality="draft")
    assert code == 0, first
    board = json.loads(path.read_text(encoding="utf-8"))
    board["shots"][0]["motion_prompt"] = "slow camera move and a pause"
    path.write_text(json.dumps(board), encoding="utf-8")
    state = load_state(path, out, step="produce", backend="mock")
    assert state["items"][0]["status"] == "stale"


def test_produce_start_asks_for_confirmation(tmp_path: Path) -> None:
    path = _board(tmp_path)
    generate_keyframes(path, tmp_path / "keyframes", backend_name="mock", unload_ollama=False)

    async def run() -> None:
        app = OpsisApp(_config(path, tmp_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.controller.state["active_step"] == "produce"
            await pilot.press("s")
            await pilot.pause()
            assert isinstance(app.screen, StartModal)
            await pilot.press("n")
            await pilot.pause()
            assert not app.controller.running
            await pilot.press("s")
            await pilot.pause()
            await pilot.press("y")
            await pilot.pause(0.2)
            assert app.controller.running or app.controller.state["items"][0]["status"] in {"passed", "reused", "running"}
            await pilot.press("q")

    asyncio.run(run())


def test_keyframes_confirm_only_when_more_than_three(tmp_path: Path) -> None:
    path = _board(tmp_path, shots=4)

    async def run() -> None:
        app = OpsisApp(_config(path, tmp_path))
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            assert app.controller.state["active_step"] == "keyframes"
            await pilot.press("s")
            await pilot.pause()
            assert isinstance(app.screen, StartModal)
            await pilot.press("escape")
            await pilot.pause()
            assert not app.controller.running
            await pilot.press("q")

    asyncio.run(run())
