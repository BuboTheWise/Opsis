"""Manifest adapter to ui-state/1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from opsis.ui_manifest import load_state
from opsis.ui_state import validate_state


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 4.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "profile": "24gb-3090",
        "shots": [
            {"id": "shot-001", "start_s": 0, "end_s": 2, "duration_s": 2, "seed": 1, "mode": "i2v"},
            {"id": "shot-002", "start_s": 2, "end_s": 4, "duration_s": 2, "seed": 2, "mode": "t2v"},
        ],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_storyboard_without_renders(tmp_path: Path) -> None:
    path = _board(tmp_path)
    before = path.read_bytes()
    state = load_state(path, tmp_path / "renders")
    validate_state(state)
    assert [item["status"] for item in state["items"]] == ["queued", "queued"]
    assert state["steps"][0]["status"] == "passed"
    assert path.read_bytes() == before


def test_passed_failed_reused_missing_clips(tmp_path: Path) -> None:
    path = _board(tmp_path)
    renders = tmp_path / "renders"
    shots = renders / "shots"
    shots.mkdir(parents=True)
    (shots / "shot-001-a1.mp4").write_bytes(b"clip")
    (shots / "shot-002-a1.mp4").write_bytes(b"clip")
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "failed",
        "backend": "mock",
        "quality": "draft",
        "attempts": [
            {"shot_id": "shot-001", "attempt": 1, "seed": 1, "status": "passed", "output": "shots/shot-001-a1.mp4", "backend_detail": "reused existing clip", "failure_codes": []},
            {"shot_id": "shot-002", "attempt": 2, "seed": 9, "status": "failed", "output": "shots/shot-002-a1.mp4", "failure_codes": ["RESOLUTION_MISMATCH"], "failure_details": ["RESOLUTION_MISMATCH (got 832x464, expected 832x480)"]},
        ],
        "selected_clips": {
            "shot-001": {"status": "passed", "output": "shots/shot-001-a1.mp4"},
            "shot-002": {"status": "failed", "output": "shots/shot-002-a1.mp4"},
        },
        "failed_shots": ["shot-002"],
    }
    (renders / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state = load_state(path, renders)
    by_id = {item["id"]: item for item in state["items"]}
    assert by_id["shot-001"]["status"] == "reused"
    assert by_id["shot-002"]["status"] == "failed"
    assert "RESOLUTION_MISMATCH" in (by_id["shot-002"]["error"] or "")
    assert state["steps"][2]["status"] == "failed"


def test_manifest_exposes_measured_duration_and_render_time(tmp_path: Path) -> None:
    path = _board(tmp_path)
    renders = tmp_path / "renders"
    shots = renders / "shots"
    shots.mkdir(parents=True)
    (shots / "shot-001-a2.mp4").write_bytes(b"clip")
    (shots / "shot-002-a1.mp4").write_bytes(b"clip")
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "failed",
        "backend": "mock",
        "quality": "draft",
        "attempts": [
            {
                "shot_id": "shot-001", "attempt": 1, "seed": 1, "status": "failed",
                "output": "shots/shot-001-a1.mp4", "wall_s": 40.0,
                "qa_probe": {"duration_s": 1.2}, "qa_expected": {"duration_s": 2.0},
                "failure_codes": ["DURATION_MISMATCH"],
            },
            {
                "shot_id": "shot-001", "attempt": 2, "seed": 2, "status": "passed",
                "output": "shots/shot-001-a2.mp4", "wall_s": 50.5,
                "qa_probe": {"duration_s": 2.01}, "qa_expected": {"duration_s": 2.0},
                "failure_codes": [],
            },
            {
                "shot_id": "shot-002", "attempt": 1, "seed": 9, "status": "failed",
                "output": "shots/shot-002-a1.mp4", "wall_s": 12.0,
                "qa_probe": {"duration_s": 1.1}, "qa_expected": {"duration_s": 2.0},
                "failure_codes": ["DURATION_MISMATCH"],
                "failure_details": ["DURATION_MISMATCH (got 1.10s, expected 2.00s)"],
            },
        ],
        "selected_clips": {
            "shot-001": {"status": "passed", "output": "shots/shot-001-a2.mp4"},
            "shot-002": {"status": "failed", "output": "shots/shot-002-a1.mp4"},
        },
        "failed_shots": ["shot-002"],
    }
    (renders / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state = load_state(path, renders)
    by_id = {item["id"]: item for item in state["items"]}
    assert by_id["shot-001"]["expected_duration_s"] == 2.0
    assert by_id["shot-001"]["measured_duration_s"] == 2.01
    assert by_id["shot-001"]["render_s"] == 90.5
    assert by_id["shot-002"]["measured_duration_s"] == 1.1
    assert by_id["shot-002"]["render_s"] == 12.0


def test_keyframe_records_and_job_input(tmp_path: Path) -> None:
    path = _board(tmp_path)
    kf = tmp_path / "keyframes"
    kf.mkdir()
    (kf / "shot-001.png").write_bytes(b"png")
    (kf / "manifest.json").write_text(json.dumps({
        "status": "passed",
        "skipped": ["shot-001"],
        "keyframes": {
            "shot-001": {"status": "passed", "output": "shot-001.png", "generation": 1, "seed": 1},
            "shot-002": {"status": "failed", "error": "boom", "generation": 2},
        },
    }), encoding="utf-8")
    state = load_state(path, tmp_path / "renders", step="keyframes")
    by_id = {item["id"]: item for item in state["items"]}
    assert by_id["shot-001"]["status"] == "reused"
    assert by_id["shot-002"]["status"] == "failed"
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"schema": "opsis-job/1", "storyboard": "shots.json", "backend": "mock"}), encoding="utf-8")
    job_state = load_state(job, tmp_path / "renders")
    assert job_state["options"]["backend"] == "mock"


def test_malformed_optional_manifest_and_invalid_input(tmp_path: Path) -> None:
    path = _board(tmp_path)
    renders = tmp_path / "renders"
    renders.mkdir()
    (renders / "manifest.json").write_text("{", encoding="utf-8")
    state = load_state(path, renders)
    assert state["warnings"]
    with pytest.raises(ValueError):
        load_state(tmp_path / "missing.json")
