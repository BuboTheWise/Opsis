"""Command mapping, detached jobs, and cancellation."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from opsis.ui_controller import Controller, build_command, job_path
from opsis.ui_manifest import load_state


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "profile": "24gb-3090",
        "shots": [
            {"id": "shot-001", "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "i2v"}
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _config(tmp_path: Path, shots: Path) -> dict:
    return {
        "input": str(shots.resolve()),
        "out_dir": str((tmp_path / "renders").resolve()),
        "backend": "mock",
        "profile": None,
        "audio": None,
        "quality": "draft",
        "quality_changed": False,
        "allow_t2v_fallback": True,
    }


def test_build_command_mappings(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    spaced = tmp_path / "out dir"
    config = _config(tmp_path, shots)
    config["out_dir"] = str(spaced.resolve())
    state = load_state(shots, spaced, backend="mock")
    state["options"]["backend"] = "mock"
    kf = build_command(config, {**state, "active_step": "keyframes"}, "start")
    assert kf[:3] == [sys.executable, "-m", "opsis"]
    assert "keyframes" in kf
    produce = build_command(config, {**state, "active_step": "produce"}, "start")
    assert "produce" in produce
    assert "--quality" in produce
    spaced.mkdir()
    (spaced / "manifest.json").write_text("{}", encoding="utf-8")
    resume = build_command(config, {**state, "active_step": "produce"}, "start")
    assert "--resume" in resume
    reroll_state = load_state(shots, spaced, backend="mock")
    reroll_state["active_step"] = "produce"
    reroll = build_command(config, reroll_state, "reroll", ["shot-001"])
    assert "--rerender" in reroll
    assemble = build_command(config, {**state, "active_step": "assemble"}, "start")
    assert "assemble" in assemble
    (spaced / "keyframes").mkdir()
    sheet = build_command(config, {**state, "active_step": "produce"}, "contact-sheet")
    assert "contact-sheet" in sheet
    assert str(spaced) in " ".join(sheet)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().split(")")[-1].split()[0] != "Z"
    return True


def test_detached_job_survives_close_and_cancel_stops(tmp_path: Path, monkeypatch) -> None:
    shots = _board(tmp_path)
    config = _config(tmp_path, shots)
    Path(config["out_dir"]).mkdir()

    def fake_command(cfg, state, action, item_ids=None):
        return [sys.executable, "-c", "import time; print('tick', flush=True); time.sleep(30)"]

    monkeypatch.setattr("opsis.ui_controller.build_command", fake_command)
    controller = Controller(config)
    controller.start("start")
    pid = int(controller.job["pid"])
    assert job_path(config).is_file()
    time.sleep(0.3)
    controller.poll()
    assert any("tick" in line for line in controller.logs)
    controller.close()
    assert _alive(pid)
    again = Controller(config)
    assert again.running
    assert again.worker_status()["alive"]
    again.cancel()
    deadline = time.time() + 5
    while time.time() < deadline and _alive(pid):
        time.sleep(0.1)
    assert not _alive(pid)


def test_second_start_rejected(tmp_path: Path, monkeypatch) -> None:
    shots = _board(tmp_path)
    config = _config(tmp_path, shots)
    Path(config["out_dir"]).mkdir()
    monkeypatch.setattr(
        "opsis.ui_controller.build_command",
        lambda *a, **k: [sys.executable, "-c", "import time; time.sleep(10)"],
    )
    controller = Controller(config)
    controller.start("start")
    try:
        try:
            controller.start("start")
            raise AssertionError("second start should fail")
        except ValueError as exc:
            assert "already running" in str(exc)
    finally:
        controller.cancel()
