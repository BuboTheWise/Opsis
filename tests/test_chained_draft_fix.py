"""Draft chained-scene model selection, fallback, segment display, and pilot."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.backends import MockVideoBackend, wangp_settings_for_shot
from opsis.cli import main
from opsis.qa_loop import produce
from opsis.scenes import plan_scene_segments
from opsis.ui_manifest import load_state


def _shot(sid: str, start: float, end: float, **extra) -> dict:
    shot = {
        "id": sid,
        "index": 0,
        "start_s": start,
        "end_s": end,
        "duration_s": round(end - start, 3),
        "seed": 11,
        "keyframe_prompt": "original scene",
        "motion_prompt": "slow camera move",
        "mode": "i2v",
        "lip_sync": False,
        "model": "wan2.2-i2v-a14b",
        "draft_model": "wan2.2-ti2v-5b",
    }
    shot.update(extra)
    return shot


def _board(shots: list[dict]) -> dict:
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": shots[-1]["end_s"],
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": shots,
    }


class VideoMock(MockVideoBackend):
    name = "mock"
    supports_video_continuation = True


def test_draft_continuation_keeps_5b_and_does_not_escalate() -> None:
    shot = _shot("shot-001", 0.0, 5.0)
    shot["_chained_scene"] = True
    shot["_window_frames"] = 81
    shot["_continuation"] = {"mode": "video", "video_source": "/tmp/prev.mp4"}
    settings = wangp_settings_for_shot(shot, _board([shot]), quality="draft")
    assert settings["model_type"] == "ti2v_2_2"
    assert settings["image_prompt_type"] == "V"
    assert "image_end" not in settings
    last = dict(shot)
    last["_continuation"] = {"mode": "last_frame", "image_start": "/tmp/last.png"}
    fallback = wangp_settings_for_shot(last, _board([last]), quality="draft")
    assert fallback["model_type"] == "ti2v_2_2"
    assert fallback["image_prompt_type"] == "S"
    final = wangp_settings_for_shot(shot, _board([shot]), quality="final")
    assert final["model_type"] == "i2v_2_2"


def test_black_continuation_switches_to_last_frame(tmp_path: Path) -> None:
    board = _board([
        _shot(
            "shot-001", 0.0, 5.0,
            mock_fail_video_continuation=True,
            mock_fail_mode="black",
        ),
        _shot("shot-002", 5.0, 10.0, continue_from="shot-001"),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(
        path, out, backend=VideoMock(), backend_name="mock",
        max_attempts=3, unload_ollama=False, no_audio=True, quality="draft",
        allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    attempts = [a for a in manifest["attempts"] if a.get("shot_id") == "shot-001" and a.get("segment") == 2]
    assert attempts[0]["status"] == "failed"
    assert "BLACK_FRAMES" in (attempts[0].get("failure_codes") or [])
    assert attempts[0]["continuation"] == "video_source"
    assert attempts[1]["status"] == "passed"
    assert attempts[1]["continuation"] == "last_frame"
    assert attempts[1]["model"] == "wan2.2-ti2v-5b"


def test_status_shows_planned_window_count(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 6.94),
        _shot("shot-002", 6.94, 14.88, continue_from="shot-001"),
        _shot("shot-003", 14.88, 16.88),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    scene = {
        "id": "shot-001",
        "chained": True,
        "start_s": 0.0,
        "end_s": 14.88,
        "duration_s": 14.88,
        "shots": board["shots"][:2],
    }
    plan = plan_scene_segments(scene, quality="draft", backend="wangp-cli")
    assert len(plan) == 3
    state = load_state(path, tmp_path / "renders", backend="wangp-cli")
    item = next(row for row in state["items"] if row["id"] == "shot-001")
    assert item["segment_count"] == 3
    assert item["segment_progress"] == "seg 1/3"


def test_pilot_renders_first_chained_scene_only(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
        _shot("shot-003", 4.0, 6.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(
        path, out, backend_name="mock", unload_ollama=False, no_audio=True,
        quality="draft", pilot=True, allow_t2v_fallback=True,
    )
    assert code == 0, manifest
    assert manifest["preview"]["mode"] == "pilot"
    assert manifest["preview"]["shot_ids"] == ["shot-001", "shot-002"]
    assert "shot-001" in manifest["scenes"]
    assert "shot-003" not in (manifest.get("selected_clips") or {})
    assert manifest["pilot"]["scene_id"] == "shot-001"
    assert manifest["pilot"]["projected_full_run_s"] is not None
    code = main(["produce", str(path), "--out-dir", str(tmp_path / "cli"), "--backend", "mock", "--no-audio", "--quality", "draft", "--pilot", "--json", "--allow-t2v-fallback"])
    assert code == 0
    cli_manifest = json.loads((tmp_path / "cli" / "manifest.json").read_text())
    assert cli_manifest["preview"]["mode"] == "pilot"
