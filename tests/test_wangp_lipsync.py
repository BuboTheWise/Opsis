"""Lip-sync settings for the pinned WanGP and non-retryable unknown model errors."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from opsis.backends import (
    RenderResult,
    VideoBackend,
    WANGP_MODEL_TYPES,
    WanGPCliBackend,
    unknown_wangp_model,
    wangp_qa_expectations,
    wangp_settings_for_shot,
)
from opsis.qa_loop import produce


def _shot(**extra) -> dict:
    shot = {
        "id": "shot-032",
        "start_s": 0.0,
        "end_s": 5.8,
        "duration_s": 5.8,
        "seed": 7,
        "mode": "s2v",
        "lip_sync": True,
        "model": "wan2.2-s2v-14b",
        "keyframe_prompt": "a singer",
        "motion_prompt": "The singer performs quietly.",
    }
    shot.update(extra)
    return shot


def _board(shot: dict) -> dict:
    return {"schema": "opsis-storyboard/1", "fps": 24, "width": 832, "height": 480, "shots": [shot]}


def test_all_wangp_model_keys() -> None:
    # defaults/<key>.json in Wan2GP commit 339dd1d7e6927d17ec4f2ef5838bf043996b3b58
    assert WANGP_MODEL_TYPES == {
        "wan2.2-i2v-a14b": "i2v_2_2",
        "wan2.2-t2v-a14b": "t2v_2_2",
        "wan2.2-ti2v-5b": "ti2v_2_2",
        "wan2.2-s2v-14b": "infinitetalk",
    }


@pytest.mark.parametrize("quality,frames", [("draft", 81), ("fast", 145), ("final", 145)])
def test_lipsync_exports_reference_image_and_audio(tmp_path: Path, quality: str, frames: int) -> None:
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"portrait")
    audio = tmp_path / "voice.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "6", str(audio)],
        check=True, capture_output=True,
    )
    shot = _shot(keyframe_image=str(portrait))
    backend = WanGPCliBackend(wangp_dir=tmp_path, work_dir=tmp_path / "work", audio_fallback=audio)
    backend.quality = quality
    queue = backend.export_queue(shot, _board(shot), tmp_path / "work" / "shot.wangp.json")
    settings = json.loads(queue.read_text(encoding="utf-8"))

    assert settings["model_type"] == "infinitetalk"
    assert settings["image_refs"] == [str(portrait.resolve())]
    assert settings["image_prompt_type"] == ""
    assert settings["video_prompt_type"] == "KI"
    assert "image_start" not in settings
    assert Path(settings["audio_guide"]).is_file()
    assert settings["audio_prompt_type"] == "A"
    assert settings["resolution"] == "832x480"
    assert settings["fps"] == 25
    assert settings["force_fps"] == "25"
    assert settings["video_length"] == frames
    assert settings["video_length"] % 4 == 1
    assert settings["sliding_window_size"] == 81
    assert settings["sliding_window_overlap"] == 9

    expected = wangp_qa_expectations(shot, _board(shot), quality)
    assert expected["expected_fps"] == 25.0
    assert expected["expected_duration_s"] == frames / 25.0
    metrics = backend._metrics_from_log("", queue, None, 1.0)
    assert metrics["model"] == "wan2.2-s2v-14b"


def test_lipsync_without_portrait_falls_back_to_t2v() -> None:
    shot = _shot()
    settings = wangp_settings_for_shot(shot, _board(shot), quality="draft")
    assert settings["model_type"] == "t2v_2_2"
    assert "image_refs" not in settings
    assert settings["fps"] == 16


@pytest.mark.parametrize("detail", [
    "[load_settings] Unknown model type: missing_model for task #1. Skipping.",
    "[ERROR] Unknown model type: missing_model",
    "Unknown model type 'missing_model'",
    "Unknown model type missing_model",
])
def test_parse_unknown_model(detail: str) -> None:
    assert unknown_wangp_model(detail) == "missing_model"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_unknown_model_stops_after_one_attempt(tmp_path: Path, exit_code: int) -> None:
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    calls = tmp_path / "calls.txt"
    (engine_dir / "wgp.py").write_text(
        "from pathlib import Path\n"
        f"with Path({str(calls)!r}).open('a') as f:\n"
        "    f.write('call\\n')\n"
        "print('[load_settings] Unknown model type: missing_model for task #1. Skipping.')\n"
        "print('[ERROR] Unknown model type: missing_model')\n"
        "print('x' * 1000)\n"
        f"raise SystemExit({exit_code})\n",
        encoding="utf-8",
    )
    # An earlier clip must not be mistaken for the output of the skipped task.
    out = tmp_path / "run"
    (out / "shots").mkdir(parents=True)
    old = out / "shots" / "old.mp4"
    old.write_bytes(b"old clip")

    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board(_shot())), encoding="utf-8")
    backend = WanGPCliBackend(wangp_dir=engine_dir, python_exe=sys.executable)
    manifest, code = produce(board, out, backend=backend, max_attempts=3, unload_ollama=False, allow_t2v_fallback=True)

    assert code == 3
    assert calls.read_text(encoding="utf-8") == "call\n"
    assert len(manifest["attempts"]) == 1
    attempt = manifest["attempts"][0]
    assert attempt["failure_codes"] == ["UNKNOWN_MODEL_TYPE"]
    assert "missing_model" in attempt["backend_detail"]
    assert manifest["shipped"] is False
    assert old.exists()
    assert "unknown model type missing_model" in manifest["next_actions"][0]


def test_other_backend_unknown_model_is_not_retried(tmp_path: Path) -> None:
    class Failing(VideoBackend):
        name = "mock"

        def __init__(self) -> None:
            self.calls = 0

        def render_shot(self, shot, out_path, attempt, board):
            self.calls += 1
            return RenderResult(False, out_path, self.name, "[ERROR] Unknown model type: missing_model")

    board = tmp_path / "shots.json"
    board.write_text(json.dumps(_board(_shot())), encoding="utf-8")
    backend = Failing()
    manifest, code = produce(board, tmp_path / "run", backend=backend, max_attempts=3, unload_ollama=False, allow_t2v_fallback=True)
    assert code == 3
    assert backend.calls == 1
    assert manifest["attempts"][0]["failure_codes"] == ["UNKNOWN_MODEL_TYPE"]
