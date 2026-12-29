"""Chained multi-window scenes: merge, resume, retry, seam QA, assemble."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.assemble import assemble_video, probe_duration_s
from opsis.backends import wangp_settings_for_shot
from opsis.cli import main
from opsis.qa import evaluate_scene_joins
from opsis.qa_loop import produce
from opsis.scenes import merge_shots, plan_scene_segments
from opsis.schema import validate_storyboard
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


def test_scene_merge_is_backward_compatible_and_atomic(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0),
        _shot("shot-003", 4.0, 6.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    code = main(["scene", "merge", str(path), "--shots", "001,002", "--dry-run", "--json"])
    assert code == 0
    assert json.loads(path.read_text())["shots"][1].get("continue_from") is None
    code = main(["scene", "merge", str(path), "--shots", "001,002", "--json"])
    assert code == 0
    merged = validate_storyboard(json.loads(path.read_text()))
    assert merged["shots"][1]["continue_from"] == "shot-001"
    assert merged["shots"][2].get("continue_from") is None
    listed = main(["scene", "list", str(path), "--json"])
    assert listed == 0
    # Unchained storyboards still validate.
    validate_storyboard(board)


def test_merge_warns_above_sixteen_seconds() -> None:
    board = _board([
        _shot("shot-001", 0.0, 9.0),
        _shot("shot-002", 9.0, 18.0),
    ])
    merged, warnings = merge_shots(board, ["shot-001", "shot-002"])
    assert merged["shots"][1]["continue_from"] == "shot-001"
    assert warnings and "18.00s" in warnings[0]


def test_draft_plan_chains_past_81_frames_for_scenes_only() -> None:
    scene = {
        "id": "shot-001",
        "chained": True,
        "start_s": 0.0,
        "end_s": 15.0,
        "duration_s": 15.0,
        "shots": [
            _shot("shot-001", 0.0, 7.5),
            _shot("shot-002", 7.5, 15.0),
        ],
    }
    draft = plan_scene_segments(scene, quality="draft", backend="wangp-cli")
    assert len(draft) >= 3
    assert all(int(seg["frames"]) <= 81 for seg in draft)
    fast = plan_scene_segments(scene, quality="fast", backend="wangp-cli")
    assert len(fast) >= 2
    unchained = dict(scene)
    unchained["chained"] = False
    unchained["shots"] = [scene["shots"][0]]
    mock = plan_scene_segments(unchained, quality="draft", backend="mock")
    assert len(mock) == 1


def test_wangp_continuation_settings_use_video_source() -> None:
    shot = _shot("shot-001", 0.0, 5.0)
    shot["_chained_scene"] = True
    shot["_window_frames"] = 81
    shot["_continuation"] = {
        "mode": "video",
        "video_source": "/tmp/prev.mp4",
        "image_end": "/tmp/key.png",
    }
    board = _board([shot])
    settings = wangp_settings_for_shot(shot, board, quality="draft")
    assert settings["model_type"] == "ti2v_2_2"
    assert settings["image_prompt_type"] == "V"
    assert settings["video_source"] == "/tmp/prev.mp4"
    assert settings["sliding_window_overlap"] == 1
    assert settings["sliding_window_size"] == 81
    assert "image_start" not in settings
    assert "image_end" not in settings


def test_produce_chained_scene_resume_and_segment_retry(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0, mock_fail_segment=2, mock_fail_segment_until_attempt=1, mock_fail_mode="black"),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
        _shot("shot-003", 4.0, 6.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", max_attempts=3, unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code == 0, manifest
    scene = manifest["scenes"]["shot-001"]
    assert scene["status"] == "passed"
    assert len(scene["segments"]) == 2
    attempts = [a for a in manifest["attempts"] if a.get("shot_id") == "shot-001" and a.get("segment") == 2]
    assert attempts[0]["status"] == "failed"
    assert attempts[1]["status"] == "passed"
    # Segment 1 was not redone after the segment-2 retry.
    seg1 = [a for a in manifest["attempts"] if a.get("shot_id") == "shot-001" and a.get("segment") == 1]
    assert len(seg1) == 1
    joined = out / "shots" / "shot-001-a1.mp4"
    assert joined.is_file()
    # Resume reuses the joined scene.
    manifest2, code2 = produce(path, out, backend_name="mock", resume=True, unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code2 == 0, manifest2
    assert "shot-001" in (manifest2.get("incremental") or {}).get("reused", [])


def test_resume_mid_scene_keeps_finished_segment(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code == 0, manifest
    seg1 = out / manifest["scenes"]["shot-001"]["segments"][0]["output"]
    digest = seg1.read_bytes()
    # Simulate a crash after segment 1: drop the join and later segment, keep the checkpoint.
    for extra in (out / "shots").glob("shot-001-a*.mp4"):
        extra.unlink()
    for extra in (out / "shots").glob("shot-001-seg02-*.mp4"):
        extra.unlink()
    man = json.loads((out / "manifest.json").read_text())
    man["status"] = "running"
    man["scenes"]["shot-001"]["status"] = "running"
    man["scenes"]["shot-001"]["segments"] = man["scenes"]["shot-001"]["segments"][:1]
    man["selected_clips"] = {}
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    manifest2, code2 = produce(path, out, backend_name="mock", resume=True, unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code2 == 0, manifest2
    assert seg1.read_bytes() == digest
    assert (out / "shots" / "shot-001-a1.mp4").is_file() or list((out / "shots").glob("shot-001-a*.mp4"))


def test_seam_qa_reports_numbers(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code == 0, manifest
    segs = [out / s["output"] for s in manifest["scenes"]["shot-001"]["segments"]]
    report = evaluate_scene_joins(segs)
    assert report["seams"]
    assert "luma_jump" in report["seams"][0]
    assert "motion_jump" in report["seams"][0]
    assert report["drift"]
    assert "similarity" in report["drift"][0]
    joined = next(a for a in manifest["attempts"] if a.get("segment") == "joined")
    assert joined["join_qa"]["details"]


def test_assemble_places_joined_scene_on_combined_slot(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
        _shot("shot-003", 4.0, 6.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(path, out, backend_name="mock", unload_ollama=False, no_audio=True, allow_t2v_fallback=True)
    assert code == 0, manifest
    clips = {
        "shot-001": out / manifest["selected_clips"]["shot-001"]["output"],
        "shot-003": out / manifest["selected_clips"]["shot-003"]["output"],
    }
    final = tmp_path / "final.mp4"
    assemble_video(board, clips, final, work_dir=tmp_path / ".assemble", contact_sheet=False, manifest_path=tmp_path / "amanifest.json")
    duration = probe_duration_s(final)
    assert duration is not None
    assert abs(duration - 6.0) <= 0.2, duration
    # Combined slot is retimed once; continuation shot is not trimmed separately.
    assert not (tmp_path / ".assemble" / "shot-002.trim.mp4").exists()
    assert (tmp_path / ".assemble" / "shot-001.trim.mp4").exists()


def test_tui_collapses_chained_scene_to_one_row(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 2.0),
        _shot("shot-002", 2.0, 4.0, continue_from="shot-001"),
        _shot("shot-003", 4.0, 6.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    state = load_state(path, tmp_path / "renders")
    ids = [item["id"] for item in state["items"]]
    assert ids == ["shot-001", "shot-003"]
    assert state["items"][0]["duration_s"] == 4.0
    # Default dashboard backend is wangp-cli. A 4 s chained scene fits one draft window.
    assert state["items"][0]["segment_progress"] == "seg 1/1"
