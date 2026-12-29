"""Chained multi-window scenes: merge, resume, retry, seam QA, assemble."""

from __future__ import annotations

import json
import subprocess
import sys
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


def test_joined_scene_duration_matches_plan_and_tui_reads_joined_clip(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 6.94),
        _shot("shot-002", 6.94, 12.32, continue_from="shot-001"),
        _shot("shot-003", 12.32, 20.0),
    ])
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "run"
    manifest, code = produce(
        path, out, backend_name="mock", unload_ollama=False, no_audio=True, assemble=False, allow_t2v_fallback=True
    )
    assert code == 0, manifest
    joined = out / manifest["selected_clips"]["shot-001"]["output"]
    measured = probe_duration_s(joined)
    assert measured is not None
    assert abs(measured - 12.32) <= (1.0 / 24.0) + 0.01, measured
    joined_attempt = next(a for a in manifest["attempts"] if a.get("segment") == "joined")
    assert abs(float(joined_attempt["qa_probe"]["duration_s"]) - 12.32) <= (1.0 / 24.0) + 0.01
    # Segment probes stay short; the dashboard must report the joined clip.
    first_segment = next(a for a in manifest["attempts"] if a.get("segment") == 1)
    assert float(first_segment["qa_probe"]["duration_s"]) < 8.0
    state = load_state(path, out)
    item = next(row for row in state["items"] if row["id"] == "shot-001")
    assert item["duration_s"] == 12.32
    assert item["measured_duration_s"] is not None
    assert abs(float(item["measured_duration_s"]) - 12.32) <= (1.0 / 24.0) + 0.01


def test_wangp_draft_tui_measures_joined_scene_not_first_window(tmp_path: Path, monkeypatch) -> None:
    wangp = tmp_path / "Wan2GP"
    wangp.mkdir()
    (wangp / "wgp.py").write_text(
        "import json, subprocess, sys\n"
        "from pathlib import Path\n"
        "queue = Path(sys.argv[sys.argv.index('--process') + 1])\n"
        "out = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "settings = json.loads(queue.read_text())\n"
        "frames = int(settings.get('video_length') or 81)\n"
        "fps = int(float(settings.get('force_fps') or settings.get('fps') or 16))\n"
        "w, h = str(settings.get('resolution') or '832x480').split('x')\n"
        "dest = out / (queue.stem + '.mp4')\n"
        "subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i',\n"
        "    f'testsrc2=size={w}x{h}:rate={fps}', '-frames:v', str(frames),\n"
        "    '-c:v', 'libx264', '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', str(dest)], check=True)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPSIS_WANGP_DIR", str(wangp))
    monkeypatch.setenv("OPSIS_WANGP_PYTHON", sys.executable)
    monkeypatch.setenv("OPSIS_QUIET", "1")
    monkeypatch.setenv("OPSIS_METRICS", "0")
    png = Path(__file__).resolve().parents[1] / "src" / "opsis" / "data" / "personas" / "claudia" / "claudia-face-sheet.png"
    kf = tmp_path / "keyframes"
    kf.mkdir()
    shots = [
        _shot("shot-001", 0.0, 6.94, keyframe="keyframes/shot-001.png"),
        _shot("shot-002", 6.94, 12.32, continue_from="shot-001", keyframe="keyframes/shot-002.png"),
    ]
    for shot in shots:
        (kf / f"{shot['id']}.png").write_bytes(png.read_bytes())
    board = _board(shots)
    board["width"] = 832
    board["height"] = 480
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    out = tmp_path / "renders"
    manifest, code = produce(
        path, out, backend_name="wangp-cli", quality="draft", unload_ollama=False, no_audio=True, assemble=False
    )
    assert code == 0, manifest
    first = next(a for a in manifest["attempts"] if a.get("segment") == 1)
    joined = next(a for a in manifest["attempts"] if a.get("segment") == "joined")
    assert abs(float(first["qa_probe"]["duration_s"]) - 5.0625) <= (1.0 / 16.0)
    planned = 12.32
    assert abs(float(joined["qa_probe"]["duration_s"]) - planned) <= (1.0 / 16.0) + 0.01
    state = load_state(path, out)
    item = next(row for row in state["items"] if row["id"] == "shot-001")
    assert item["duration_s"] == planned
    assert abs(float(item["measured_duration_s"]) - planned) <= (1.0 / 16.0) + 0.01


def test_assemble_refuses_short_chained_scene_clip(tmp_path: Path) -> None:
    board = _board([
        _shot("shot-001", 0.0, 6.94),
        _shot("shot-002", 6.94, 12.32, continue_from="shot-001"),
    ])
    short = tmp_path / "shot-001-a1.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=16",
            "-frames:v", "81",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(short),
        ],
        check=True,
    )
    try:
        assemble_video(
            board,
            {"shot-001": short, "shot-002": short},
            tmp_path / "final.mp4",
            work_dir=tmp_path / ".assemble",
            contact_sheet=False,
            manifest_path=tmp_path / "amanifest.json",
        )
    except Exception as exc:
        assert "chained scene clip" in str(exc)
        assert "refusing to stretch" in str(exc)
    else:
        raise AssertionError("assemble should fail a short chained scene clip")


def test_join_keeps_new_only_continuation_frames(tmp_path: Path) -> None:
    from opsis.qa import probe_video
    from opsis.scenes import join_segments

    def clip(path: Path, frames: int) -> Path:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=16",
                "-frames:v", str(frames),
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                str(path),
            ],
            check=True,
        )
        return path

    first = clip(tmp_path / "a.mp4", 81)
    second = clip(tmp_path / "b.mp4", 80)  # continuation already omitted the overlap frame
    dest = join_segments(
        [first, second],
        tmp_path / "joined.mp4",
        overlap_frames=1,
        fps=16.0,
        part_new_frames=[81, 80],
    )
    probe = probe_video(dest)
    assert probe["frame_count"] == 161
    assert abs(float(probe["duration_s"]) - (161 / 16.0)) <= (1.0 / 16.0)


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
