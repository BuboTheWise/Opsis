"""Assembly locks every shot to its exact storyboard slot (end_s - start_s)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.assemble import assemble_video, timing_filters
from opsis.cli import main, select_assembly_clips


def _probe_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(proc.stdout)["format"]["duration"])


def _make_clip(path: Path, seconds: float, *, fps: int = 16, size: str = "160x96", color: str = "red") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}:duration={seconds}",
            "-vf", f"hue=h={0 if color == 'red' else 120}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def _make_audio(path: Path, seconds: float) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", str(path)],
        check=True,
    )
    return path


def _board(slots: list[tuple[float, float]]) -> dict:
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": slots[-1][1],
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [
            {
                "id": f"shot-{i + 1:03d}",
                "index": i,
                "start_s": start,
                "end_s": end,
                "duration_s": round(end - start, 3),
                "seed": i + 1,
                "mode": "i2v",
            }
            for i, (start, end) in enumerate(slots)
        ],
    }


def test_short_draft_clips_are_retimed_to_storyboard_slots(tmp_path: Path) -> None:
    # Three 2.0 s "draft window" clips for slots of 3.5 s each: 10.0 s total.
    board = _board([(0.0, 3.5), (3.5, 7.0), (7.0, 10.0)])
    clips = {shot["id"]: _make_clip(tmp_path / f"{shot['id']}-a1.mp4", 2.0) for shot in board["shots"]}
    audio = _make_audio(tmp_path / "song.wav", 10.0)
    out = tmp_path / "final.mp4"
    assemble_video(board, clips, out, audio=audio, manifest_path=tmp_path / "manifest.json")
    for shot in board["shots"]:
        slot = shot["end_s"] - shot["start_s"]
        normalized = tmp_path / ".opsis-assemble" / f"{shot['id']}.trim.mp4"
        assert abs(_probe_duration(normalized) - slot) <= 0.06, (shot["id"], _probe_duration(normalized))
    total = _probe_duration(out)
    assert abs(total - 10.0) <= 0.15, total
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration", "-of", "json", str(out)],
        capture_output=True, text=True, check=True,
    ).stdout)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert abs(float(video["duration"]) - 10.0) <= 0.15, video


def test_very_short_clip_slows_then_holds_last_frame(tmp_path: Path) -> None:
    # 1.0 s clip for a 4.0 s slot: 2.5x slow-motion reaches 2.5 s, tpad holds the rest.
    board = _board([(0.0, 4.0)])
    clip = _make_clip(tmp_path / "shot-001-a1.mp4", 1.0)
    filters = timing_filters(1.0, 4.0, 24)
    assert filters[0] == "setpts=2.500000*PTS"
    from opsis.assemble import hold_filters
    assert any(f.startswith("tpad=stop_mode=clone") for f in hold_filters(1.0, 4.0, 24))
    out = tmp_path / "final.mp4"
    assemble_video(board, {"shot-001": clip}, out, manifest_path=tmp_path / "manifest.json")
    assert abs(_probe_duration(out) - 4.0) <= 0.1, _probe_duration(out)


def test_long_clip_is_trimmed_to_slot(tmp_path: Path) -> None:
    board = _board([(0.0, 3.0)])
    clip = _make_clip(tmp_path / "shot-001-a1.mp4", 6.0)
    assert timing_filters(6.0, 3.0, 24) == []
    out = tmp_path / "final.mp4"
    assemble_video(board, {"shot-001": clip}, out, manifest_path=tmp_path / "manifest.json")
    assert abs(_probe_duration(out) - 3.0) <= 0.1, _probe_duration(out)


def test_slot_uses_end_minus_start_not_duration_field(tmp_path: Path) -> None:
    board = _board([(0.0, 3.0), (3.0, 6.5)])
    board["shots"][1]["duration_s"] = 2.0  # stale duration_s must not shorten the slot
    clips = {shot["id"]: _make_clip(tmp_path / f"{shot['id']}-a1.mp4", 2.0) for shot in board["shots"]}
    out = tmp_path / "final.mp4"
    assemble_video(board, clips, out, manifest_path=tmp_path / "manifest.json")
    assert abs(_probe_duration(out) - 6.5) <= 0.15, _probe_duration(out)


def _overnight_run(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "renders-overnight"
    shots = run / "shots"
    board = _board([(0.0, 3.5), (3.5, 7.0)])
    for shot in board["shots"]:
        _make_clip(shots / f"{shot['id']}-a1.mp4", 2.0)
        _make_clip(shots / f"{shot['id']}-a2.mp4", 2.0)
    manifest = {
        "schema": "opsis-manifest/1",
        "status": "best_effort",
        "attempts": [
            {"shot_id": "shot-001", "attempt": 1, "status": "failed", "output": "shots/shot-001-a1.mp4"},
            {"shot_id": "shot-001", "attempt": 2, "status": "passed", "output": "shots/shot-001-a2.mp4"},
            {"shot_id": "shot-002", "attempt": 1, "status": "failed", "output": "shots/shot-002-a1.mp4"},
            {"shot_id": "shot-002", "attempt": 2, "status": "failed", "output": "shots/shot-002-a2.mp4"},
        ],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    board_path = tmp_path / "shots.json"
    board_path.write_text(json.dumps(board), encoding="utf-8")
    return shots, board_path


def test_assemble_cli_from_shots_dir_uses_parent_manifest_and_retimes(tmp_path: Path) -> None:
    shots, board_path = _overnight_run(tmp_path)
    board = json.loads(board_path.read_text())
    clips, sources, refusal = select_assembly_clips(board, shots)
    assert refusal is None
    assert clips["shot-001"].name == "shot-001-a2.mp4"
    assert sources["shot-001"] == "manifest:passed"
    # Never passed QA: best-effort keeps the last recorded attempt.
    assert clips["shot-002"].name == "shot-002-a2.mp4"

    audio = _make_audio(tmp_path / "song.wav", 7.0)
    out = shots.parent / "final-synced.mp4"
    code = main([
        "assemble", "--storyboard", str(board_path), "--clips-dir", str(shots),
        "--audio", str(audio), "--out", str(out),
        "--manifest", str(shots.parent / "manifest-synced.json"), "--json",
    ])
    assert code == 0
    assert abs(_probe_duration(out) - 7.0) <= 0.15, _probe_duration(out)
    # The produce manifest is left untouched.
    assert json.loads((shots.parent / "manifest.json").read_text())["status"] == "best_effort"


def test_assemble_cli_without_manifest_picks_latest_attempt(tmp_path: Path) -> None:
    shots, board_path = _overnight_run(tmp_path)
    (shots.parent / "manifest.json").unlink()
    board = json.loads(board_path.read_text())
    clips, sources, refusal = select_assembly_clips(board, shots)
    assert refusal is None
    assert clips["shot-001"].name == "shot-001-a2.mp4"
    assert clips["shot-002"].name == "shot-002-a2.mp4"
    assert set(sources.values()) == {"latest-attempt"}
