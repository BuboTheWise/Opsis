"""Shot QA and closed-loop produce."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.backends import MockVideoBackend
from opsis.qa import evaluate_shot
from opsis.qa_loop import produce
from opsis.schema import validate_manifest


def _board(shots: list[dict]) -> dict:
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": sum(s["duration_s"] for s in shots),
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": shots,
    }


def _shot(sid: str, **extra) -> dict:
    shot = {
        "id": sid,
        "index": 0,
        "start_s": 0.0,
        "end_s": 2.0,
        "duration_s": 2.0,
        "seed": 11,
        "keyframe_prompt": "original scene",
        "motion_prompt": "slow camera move",
        "mode": "i2v",
        "lip_sync": False,
        "model": "wan2.2-ti2v-5b",
    }
    shot.update(extra)
    return shot


def _render(tmp_path: Path, mode: str, name: str) -> Path:
    board = _board([_shot("shot-001")])
    shot = _shot("shot-001")
    if mode != "moving":
        shot["mock_always_fail"] = True
        shot["mock_fail_mode"] = mode
    out = tmp_path / name
    result = MockVideoBackend().render_shot(shot, out, 1, board)
    assert result.ok, result.detail
    return out


def test_qa_rejects_black_and_frozen_and_accepts_moving(tmp_path: Path) -> None:
    black = evaluate_shot(_render(tmp_path, "black", "black.mp4"), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    frozen = evaluate_shot(_render(tmp_path, "frozen", "frozen.mp4"), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    moving = evaluate_shot(_render(tmp_path, "moving", "moving.mp4"), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    assert "BLACK_FRAMES" in black["failure_codes"], black
    assert "FROZEN_CLIP" in frozen["failure_codes"], frozen
    assert moving["ok"] is True, moving


def test_produce_retries_failed_shot_and_succeeds(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", mock_fail_until_attempt=1, mock_fail_mode="black"),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", max_attempts=3, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0, manifest
    assert manifest["status"] == "passed"
    assert manifest["shipped"] is True
    attempts = [a for a in manifest["attempts"] if a["shot_id"] == "shot-001"]
    assert attempts[0]["status"] == "failed"
    assert "BLACK_FRAMES" in attempts[0]["failure_codes"]
    assert attempts[1]["status"] == "passed"
    assert attempts[1]["seed"] != attempts[0]["seed"]
    stats = attempts[0].get("qa_stats") or {}
    assert stats.get("black_ratio") is not None
    assert stats.get("motion") is not None
    assert stats.get("frozen_threshold") == 0.3
    assert stats.get("frame_count")
    assert stats.get("duration_s") is not None
    assert stats.get("fps") is not None
    assert stats.get("width")
    assert stats.get("height")
    validate_manifest(manifest)
    assert (out / "final.mp4").exists()
    assert (out / "manifest.json").exists()


def test_produce_all_fail_exits_3_and_does_not_ship(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", mock_always_fail=True, mock_fail_mode="frozen"),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", max_attempts=3, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 3
    assert manifest["status"] == "failed"
    assert manifest["shipped"] is False
    assert manifest["next_actions"]
    assert len(manifest["attempts"]) == 3
    assert all(a["status"] == "failed" for a in manifest["attempts"])
    assert not (out / "final.mp4").exists()
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["attempts"]
    frozen_stats = saved["attempts"][0].get("qa_stats") or {}
    assert frozen_stats.get("motion") is not None
    assert frozen_stats.get("motion") <= frozen_stats.get("frozen_threshold")
