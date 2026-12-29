"""QA for InfiniteTalk aspect buckets, lip-sync motion, and slow shots."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.assemble import assemble_video
from opsis.backends import wangp_frame_plan, wangp_settings_for_shot
from opsis.qa import evaluate_shot


def _clip(path: Path, width: int, height: int, expr: str, fps: int = 25, duration: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=0x606060:s={width}x{height}:r={fps}:d={duration}",
            "-vf", f"geq=lum='{expr}':cb=128:cr=128",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


# Measured full-frame motion on these patterns is about 0.26, 0.34, and 0.01.
SUBTLE = "if(between(X,40+2*N,140+2*N)*between(Y,80,220),200,70)"
SLOW = "if(between(X,40+2*N,140+2*N)*between(Y,80,220),200,70)"
FROZEN = "if(between(X,40+0.2*N,90+0.2*N)*between(Y,80,140),160,70)"
STILL = "if(between(X,40,140)*between(Y,80,220),200,70)"


def _lipsync(**extra) -> dict:
    shot = {
        "id": "shot-032",
        "mode": "s2v",
        "lip_sync": True,
        "model": "wan2.2-s2v-14b",
        "duration_s": 5.8,
        "motion_prompt": "The singer performs quietly.",
    }
    shot.update(extra)
    return shot


def test_infinitetalk_aspect_bucket_passes_and_tiny_fails(tmp_path: Path) -> None:
    shot = _lipsync()
    for name, size in (("portrait.mp4", (480, 640)), ("landscape.mp4", (640, 480))):
        clip = _clip(tmp_path / name, size[0], size[1], SUBTLE)
        report = evaluate_shot(clip, expected_width=832, expected_height=480, shot=shot)
        assert "RESOLUTION_MISMATCH" not in report["failure_codes"], report
        assert report["ok"] is True, report

    tiny = _clip(tmp_path / "tiny.mp4", 160, 120, SUBTLE)
    report = evaluate_shot(tiny, expected_width=832, expected_height=480, shot=shot)
    assert "RESOLUTION_MISMATCH" in report["failure_codes"], report

    standard = _clip(tmp_path / "standard.mp4", 480, 640, SUBTLE)
    report = evaluate_shot(
        standard,
        expected_width=832,
        expected_height=480,
        shot={"mode": "i2v", "model": "wan2.2-i2v-a14b", "motion_prompt": "slow camera move"},
    )
    assert "RESOLUTION_MISMATCH" in report["failure_codes"], report


def test_lipsync_subtle_motion_passes_and_frozen_fails(tmp_path: Path) -> None:
    shot = _lipsync()
    subtle = _clip(tmp_path / "subtle.mp4", 832, 480, SUBTLE)
    report = evaluate_shot(subtle, expected_width=832, expected_height=480, shot=shot)
    motion = report["frames"]["motion"]
    assert 0.15 < motion < 0.8, report
    assert "FROZEN_CLIP" not in report["failure_codes"], report
    assert report["ok"] is True, report

    frozen = _clip(tmp_path / "frozen.mp4", 832, 480, FROZEN)
    report = evaluate_shot(frozen, expected_width=832, expected_height=480, shot=shot)
    assert report["frames"]["motion"] < 0.15, report
    assert "FROZEN_CLIP" in report["failure_codes"], report

    # The same subtle motion still fails the normal 0.30 frozen bar on a dynamic shot.
    dynamic = evaluate_shot(
        subtle,
        expected_width=832,
        expected_height=480,
        shot={"mode": "t2v", "model": "wan2.2-t2v-a14b", "motion_prompt": "fast camera move"},
    )
    assert "FROZEN_CLIP" in dynamic["failure_codes"], dynamic


def test_slow_still_shot_passes_and_frozen_fails(tmp_path: Path) -> None:
    shot = {
        "id": "shot-001",
        "mode": "t2v",
        "model": "wan2.2-t2v-a14b",
        "motion_prompt": "Very slow macro push-in. Still, quiet.",
    }
    slow = _clip(tmp_path / "slow.mp4", 832, 480, "if(between(X,40+2.6*N,140+2.6*N)*between(Y,80,220),200,70)")
    report = evaluate_shot(slow, expected_width=832, expected_height=480, shot=shot)
    motion = report["frames"]["motion"]
    assert 0.20 < motion < 0.8, report
    assert "FROZEN_CLIP" not in report["failure_codes"], report
    assert report["ok"] is True, report

    frozen = _clip(tmp_path / "still.mp4", 832, 480, STILL)
    report = evaluate_shot(frozen, expected_width=832, expected_height=480, shot=shot)
    assert report["frames"]["motion"] < 0.20, report
    assert "FROZEN_CLIP" in report["failure_codes"], report


def test_infinitetalk_draft_caps_one_window() -> None:
    shot = _lipsync()
    board = {"fps": 24, "width": 832, "height": 480, "shots": [shot]}
    draft_fps, draft_frames = wangp_frame_plan(shot, board, "draft")
    fast_fps, fast_frames = wangp_frame_plan(shot, board, "fast")
    final_fps, final_frames = wangp_frame_plan(shot, board, "final")
    assert draft_fps == 25
    assert draft_frames == 81
    assert fast_frames == 145
    assert final_frames == 145
    # With a single-frame portrait the shot stays on InfiniteTalk.
    shot["_attachments"] = {"image_start": "shot-032.png"}
    assert wangp_settings_for_shot(shot, board, quality="draft")["video_length"] == 81
    assert wangp_settings_for_shot(shot, board, quality="final")["video_length"] == final_frames


def test_assembly_pads_mixed_aspect_to_storyboard_size(tmp_path: Path) -> None:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 832,
        "height": 480,
        "shots": [
            {"id": "shot-032", "index": 0, "start_s": 0.0, "end_s": 2.0, "duration_s": 2.0, "seed": 1, "mode": "s2v"},
        ],
    }
    portrait = _clip(tmp_path / "portrait.mp4", 480, 640, SUBTLE)
    out = tmp_path / "final.mp4"
    assemble_video(board, {"shot-032": portrait}, out)
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)],
        check=True, capture_output=True, text=True,
    ).stdout)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert int(video["width"]) == 832
    assert int(video["height"]) == 480
