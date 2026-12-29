"""WanGP I2V resolution snapping and detailed QA failure reporting."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from opsis.backends import wangp_qa_expectations, wangp_resolution_for
from opsis.qa import (
    RESOLUTION_MISMATCH,
    accepted_i2v_resolutions,
    evaluate_shot,
    format_qa_failure,
    wangp_i2v_dimensions,
)


def _clip(path: Path, width: int, height: int, fps: int = 16, duration: float = 2.0) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}:d={duration}",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "ultrafast",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def _png(path: Path, width: int, height: int) -> Path:
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c=red:s={width}x{height}",
            "-frames:v", "1", str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


def test_wangp_i2v_16x9_draft_snaps_to_832x464_or_848x480() -> None:
    assert wangp_i2v_dimensions(832, 480, 1280, 720, 0) == (848, 480)
    assert wangp_i2v_dimensions(832, 480, 1280, 720, 1) == (832, 464)
    assert wangp_i2v_dimensions(832, 480, 1280, 720, 2) == (832, 480)


def test_ti2v_draft_accepts_864x480_from_1280x704_keyframe(tmp_path: Path) -> None:
    """Draft TI2V-5B aligns to a 32-pixel block, so 1280x704 snaps to 864x480."""
    assert wangp_i2v_dimensions(832, 480, 1280, 704, 0, block=32) == (864, 480)
    keyframe = _png(tmp_path / "kf.png", 1280, 704)
    shot = {
        "mode": "i2v",
        "model": "wan2.2-i2v-a14b",
        "draft_model": "wan2.2-ti2v-5b",
        "_render_model": "wan2.2-ti2v-5b",
        "_attachments": {"image_start": str(keyframe)},
    }
    accepted = accepted_i2v_resolutions(832, 480, shot)
    assert (864, 480) in accepted
    clip = _clip(tmp_path / "draft-5b.mp4", 864, 480)
    report = evaluate_shot(clip, expected_width=832, expected_height=480, shot=shot)
    assert RESOLUTION_MISMATCH not in report["failure_codes"], report
    # The 14B block stays 16, so the same clip is not a legal 14B snap.
    shot_14b = dict(shot)
    shot_14b["_render_model"] = "wan2.2-i2v-a14b"
    report_14b = evaluate_shot(clip, expected_width=832, expected_height=480, shot=shot_14b)
    assert RESOLUTION_MISMATCH in report_14b["failure_codes"], report_14b


@pytest.mark.parametrize("quality,canvas", [("draft", (832, 480)), ("fast", (832, 480)), ("final", (1280, 720))])
def test_i2v_accepts_keyframe_snapped_sizes(tmp_path: Path, quality: str, canvas: tuple[int, int]) -> None:
    board = {"width": 1280, "height": 720, "fps": 24}
    assert wangp_resolution_for(board, quality) == canvas
    keyframe = _png(tmp_path / "kf.png", 1280, 720)
    shot = {
        "mode": "i2v",
        "model": "wan2.2-i2v-a14b",
        "_attachments": {"image_start": str(keyframe)},
    }
    snapped = wangp_i2v_dimensions(canvas[0], canvas[1], 1280, 720, 1)
    clip = _clip(tmp_path / f"{quality}.mp4", snapped[0], snapped[1])
    expected = wangp_qa_expectations(shot, board, quality)
    report = evaluate_shot(
        clip,
        expected_width=expected["expected_width"],
        expected_height=expected["expected_height"],
        expected_fps=16,
        expected_duration_s=2.0,
        shot=shot,
    )
    assert RESOLUTION_MISMATCH not in report["failure_codes"], report


@pytest.mark.parametrize("quality", ["draft", "fast", "final"])
def test_t2v_requires_requested_or_block_aligned_size(tmp_path: Path, quality: str) -> None:
    board = {"width": 1280, "height": 720, "fps": 24}
    width, height = wangp_resolution_for(board, quality)
    shot = {"mode": "t2v", "model": "wan2.2-t2v-a14b"}
    good = _clip(tmp_path / f"t2v-{quality}.mp4", width, height)
    report = evaluate_shot(good, expected_width=width, expected_height=height, shot=shot)
    assert RESOLUTION_MISMATCH not in report["failure_codes"], report
    bad = _clip(tmp_path / f"t2v-bad-{quality}.mp4", 832, 464)
    report = evaluate_shot(bad, expected_width=width, expected_height=height, shot=shot)
    assert RESOLUTION_MISMATCH in report["failure_codes"], report
    assert "got 832x464" in report["failure_details"][0]
    assert f"expected {width}x{height}" in report["failure_details"][0]


def test_lipsync_bucket_still_accepted(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "lip.mp4", 480, 640, fps=25)
    shot = {"mode": "s2v", "lip_sync": True, "model": "wan2.2-s2v-14b"}
    report = evaluate_shot(clip, expected_width=832, expected_height=480, shot=shot)
    assert RESOLUTION_MISMATCH not in report["failure_codes"], report


def test_i2v_without_keyframe_accepts_16x9_snap_but_not_tiny(tmp_path: Path) -> None:
    shot = {"mode": "i2v", "model": "wan2.2-i2v-a14b"}
    accepted = accepted_i2v_resolutions(832, 480, shot)
    assert (832, 464) in accepted
    assert (848, 480) in accepted
    clip = _clip(tmp_path / "snap.mp4", 832, 464)
    report = evaluate_shot(clip, expected_width=832, expected_height=480, shot=shot)
    assert RESOLUTION_MISMATCH not in report["failure_codes"], report
    tiny = _clip(tmp_path / "tiny.mp4", 160, 120)
    report = evaluate_shot(tiny, expected_width=832, expected_height=480, shot=shot)
    assert RESOLUTION_MISMATCH in report["failure_codes"], report


def test_resolution_mismatch_is_not_retried(tmp_path: Path) -> None:
    import json

    from opsis.backends import MockVideoBackend, RenderResult
    from opsis.qa_loop import produce

    class WrongSizeBackend(MockVideoBackend):
        def render_shot(self, shot, out_path, attempt, board):
            self.calls = getattr(self, "calls", 0) + 1
            _clip(Path(out_path), 200, 100, fps=int(board.get("fps") or 24), duration=float(shot["duration_s"]))
            return RenderResult(True, Path(out_path), self.name, "wrong size")

    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 2.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 2.0,
            "duration_s": 2.0,
            "seed": 1,
            "mode": "t2v",
            "keyframe_prompt": "a lantern on a bench",
            "motion_prompt": "slow push-in",
        }],
    }
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    engine = WrongSizeBackend()
    manifest, code = produce(
        path,
        tmp_path / "run",
        backend=engine,
        max_attempts=3,
        unload_ollama=False,
        allow_t2v_fallback=True,
        no_audio=True,
    )
    assert code != 0
    attempts = [item for item in manifest["attempts"] if item["shot_id"] == "shot-001"]
    assert len(attempts) == 1
    assert "RESOLUTION_MISMATCH" in attempts[0]["failure_codes"]
    assert engine.calls == 1


def test_resolution_mismatch_reports_got_and_expected(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "wrong.mp4", 640, 360)
    report = evaluate_shot(clip, expected_width=832, expected_height=480)
    assert RESOLUTION_MISMATCH in report["failure_codes"]
    assert report["failure_details"] == ["RESOLUTION_MISMATCH (got 640x360, expected 832x480)"]
    assert format_qa_failure(
        RESOLUTION_MISMATCH,
        probe={"width": 832, "height": 464},
        expected_width=832,
        expected_height=480,
    ) == "RESOLUTION_MISMATCH (got 832x464, expected 832x480)"
