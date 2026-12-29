"""Attempt filenames stay unique across runs and mismatched clips are not reused."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.backends import WanGPCliBackend
from opsis.qa_loop import produce
from opsis.reuse import existing_clip


def _board(tmp_path: Path) -> Path:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "aspect": "16:9",
        "profile": "24gb-3090",
        "shots": [{
            "id": "shot-001",
            "index": 0,
            "start_s": 0.0,
            "end_s": 2.0,
            "duration_s": 2.0,
            "seed": 11,
            "keyframe_prompt": "original scene",
            "motion_prompt": "slow camera move",
            "mode": "i2v",
            "model": "wan2.2-ti2v-5b",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    return path


def _clip(path: Path, *, fps: int, duration: float) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={fps}:d={duration}",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_resume_does_not_reuse_clip_from_another_preset(tmp_path: Path) -> None:
    shots = _board(tmp_path)
    out = tmp_path / "renders"
    manifest, code = produce(shots, out, backend_name="mock", max_attempts=1, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 0
    clip = out / "shots" / "shot-001-a1.mp4"
    _clip(clip, fps=16, duration=5.0)
    board = json.loads(shots.read_text(encoding="utf-8"))
    found, status = existing_clip(manifest, out, board["shots"][0], board, backend="mock")
    assert found is None
    assert status == "missing"


def test_collect_result_does_not_steal_another_shots_clip(tmp_path: Path) -> None:
    backend = WanGPCliBackend(wangp_dir=tmp_path / "no-wangp", work_dir=tmp_path)
    shots = tmp_path / "shots"
    shots.mkdir()
    other = shots / "shot-002-a1.mp4"
    _clip(other, fps=24, duration=2.0)
    target = shots / "shot-001-a1.mp4"

    class Proc:
        returncode = 0
        stderr = ""
        stdout = ""

    result = backend._collect_result(Proc(), target, t0=0.0)
    assert result.ok is False
    assert other.is_file()
    assert not target.exists()
