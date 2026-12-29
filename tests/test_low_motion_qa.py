"""Two-tier frozen / low-motion QA, CLI overrides, and requalify."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.cli import main
from opsis.qa import (
    FROZEN_CLIP,
    LOW_MOTION,
    evaluate_shot,
    format_qa_stats,
    set_qa_cli_overrides,
)
from opsis.qa_loop import produce
from opsis.requalify import requalify_shots


def _clip(path: Path, expr: str, *, fps: int = 24, duration: float = 2.0, width: int = 160, height: int = 96) -> Path:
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


# Measured motion is about 0.00 (still), 0.44 (low fade), and well above 0.80 (moving).
STILL = "if(between(X,40,90)*between(Y,30,70),160,70)"
LOW = "80+0.4*N"
MOVE = "if(between(X,10+6*N,60+6*N)*between(Y,20,80),200,60)"


def _board(tmp_path: Path, shot: dict | None = None) -> Path:
    shot = shot or {
        "id": "shot-001",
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
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": [shot],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def test_low_motion_warns_and_passes_while_still_fails(tmp_path: Path) -> None:
    still = evaluate_shot(_clip(tmp_path / "still.mp4", STILL), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    low = evaluate_shot(_clip(tmp_path / "low.mp4", LOW), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    moving = evaluate_shot(_clip(tmp_path / "move.mp4", MOVE), expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    assert still["frames"]["motion"] <= 0.30, still
    assert FROZEN_CLIP in still["failure_codes"], still
    assert still["ok"] is False
    motion = low["frames"]["motion"]
    assert 0.30 < motion <= 0.80, low
    assert low["ok"] is True, low
    assert LOW_MOTION in low["warning_codes"], low
    assert FROZEN_CLIP not in low["failure_codes"]
    text = format_qa_stats({
        "motion": motion,
        "frozen_threshold": 0.30,
        "low_motion_threshold": 0.80,
        "warnings": [LOW_MOTION],
    })
    assert "low (warn below 0.80, frozen below 0.30)" in text
    assert moving["ok"] is True, moving
    assert LOW_MOTION not in (moving.get("warning_codes") or [])


def test_cli_and_config_override_motion_bars(tmp_path: Path, monkeypatch) -> None:
    clip = _clip(tmp_path / "low.mp4", LOW)
    set_qa_cli_overrides({"frozen_motion": 0.90, "low_motion": 0.95})
    report = evaluate_shot(clip, expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    assert FROZEN_CLIP in report["failure_codes"], report

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"qa": {"frozen_motion": 0.90, "low_motion": 0.95}}), encoding="utf-8")
    monkeypatch.setenv("OPSIS_CONFIG", str(cfg))
    set_qa_cli_overrides(None)
    report = evaluate_shot(clip, expected_duration_s=2.0, expected_width=160, expected_height=96, expected_fps=24)
    assert FROZEN_CLIP in report["failure_codes"], report


def test_lipsync_frozen_bar_stays_below_default() -> None:
    from opsis.qa import frozen_threshold_for_shot, resolved_qa_bars

    set_qa_cli_overrides({"frozen_motion": 0.10, "frozen_motion_lipsync": 0.15, "frozen_motion_slow": 0.20})
    bars = resolved_qa_bars()
    assert bars["frozen_motion_lipsync"] <= bars["frozen_motion"]
    assert bars["frozen_motion_slow"] <= bars["frozen_motion"]
    assert frozen_threshold_for_shot({"mode": "s2v", "lip_sync": True}) <= 0.10


def test_requalify_promotes_failed_low_motion_without_rerender(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    clip_dir = out / "shots"
    clip_dir.mkdir(parents=True)
    clip = _clip(clip_dir / "shot-001-a1.mp4", LOW)
    before = clip.read_bytes()
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "failed",
        "shipped": False,
        "backend": "mock",
        "watermark": "none",
        "attempts": [{
            "shot_id": "shot-001",
            "attempt": 1,
            "status": "failed",
            "failure_codes": ["FROZEN_CLIP"],
            "failure_details": ["FROZEN_CLIP"],
            "output": "shots/shot-001-a1.mp4",
            "qa_stats": {"motion": 0.58, "frozen_threshold": 0.8},
        }],
        "selected_clips": {"shot-001": {"status": "failed", "output": "shots/shot-001-a1.mp4"}},
        "failed_shots": ["shot-001"],
        "outputs": {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    dry = requalify_shots(shots, out, dry_run=True)
    assert dry["changed"] == ["shot-001"]
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["status"] == "failed"
    payload = requalify_shots(shots, out)
    assert payload["changed"] == ["shot-001"]
    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved["status"] == "passed"
    assert saved["failed_shots"] == []
    assert saved["selected_clips"]["shot-001"]["status"] == "passed"
    assert saved["attempts"][0]["status"] == "passed"
    assert LOW_MOTION in (saved["attempts"][0].get("warnings") or [])
    assert saved["requalify"][-1]["thresholds"]["frozen_motion"] == 0.30
    assert clip.read_bytes() == before


def test_requalify_cli_and_passed_shots_untouched(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    produce(shots, out, backend_name="mock", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    passed = (out / "shots" / "shot-001-a1.mp4").read_bytes()
    code = main(["requalify", str(shots), "--out-dir", str(out), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["changed"] == []
    assert (out / "shots" / "shot-001-a1.mp4").read_bytes() == passed


def test_requalify_refuses_live_worker(tmp_path: Path, capsys) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({
        "schema": "opsis-manifest/1",
        "status": "failed",
        "attempts": [],
        "failed_shots": ["shot-001"],
        "watermark": "none",
    }), encoding="utf-8")
    proc = subprocess.Popen(["sleep", "30"])
    try:
        (out / ".produce.lock").write_text(json.dumps({"pid": proc.pid}), encoding="utf-8")
        code = main(["requalify", str(shots), "--out-dir", str(out), "--json"])
        payload = json.loads(capsys.readouterr().out)
        assert code == 2
        assert "refusing to requalify" in payload["error"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_fresh_produce_does_not_reuse_stale_attempt_file(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    clip_dir = out / "shots"
    clip_dir.mkdir(parents=True)
    stale = clip_dir / "shot-001-a3.mp4"
    # Different preset: longer, 16 fps, more frames than this 2 s / 24 fps mock request.
    _clip(stale, MOVE, fps=16, duration=5.0)
    stale_bytes = stale.read_bytes()
    manifest, code = produce(shots, out, backend_name="mock", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0, manifest
    assert stale.read_bytes() == stale_bytes
    chosen = manifest["selected_clips"]["shot-001"]["output"]
    assert chosen != "shots/shot-001-a3.mp4"
    assert (out / chosen).is_file()
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate,nb_frames", "-of", "json", str(out / chosen)],
        check=True, capture_output=True, text=True,
    ).stdout)
    rate = probe["streams"][0]["avg_frame_rate"]
    num, den = rate.split("/")
    assert abs(float(num) / float(den) - 24) < 1.5
