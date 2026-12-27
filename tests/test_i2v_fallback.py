"""I2V without a start image falls back to T2V; retry hints do not stack; dark noir is not black."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from opsis.backends import WanGPCliBackend, wangp_settings_for_shot
from opsis.qa import evaluate_shot
from opsis.qa_loop import _adjust_failed_shot
from opsis.storyboard import prepare_board

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)

HINT = "Visible lighting, readable subject."


def _cache_persona(root: Path, pid: str = "claudia") -> Path:
    folder = root / "personas" / pid
    folder.mkdir(parents=True)
    (folder / "face.png").write_bytes(PNG)
    doc = {
        "schema_version": "opsis-persona/1",
        "id": pid,
        "name": "Singer",
        "identity_full": "a singer with a dark bob",
        "identity_short": "a singer",
        "reference_images": {"face_sheet": "face.png"},
        "looks": {},
    }
    (folder / "persona.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


def _shot(sid: str, **extra) -> dict:
    shot = {
        "id": sid,
        "start_s": 0.0,
        "end_s": 5.0,
        "duration_s": 5.0,
        "seed": 7,
        "mode": "i2v",
        "model": "wan2.2-i2v-a14b",
        "keyframe_image": f"keyframes/{sid}.png",
        "motion_prompt": "Very slow macro push-in toward the open frame.",
        "keyframe_prompt": "dark window",
    }
    shot.update(extra)
    return shot


def _board(shots: list[dict], **extra) -> dict:
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 1280,
        "height": 704,
        "shots": shots,
    }
    board.update(extra)
    return board


def _export(tmp_path: Path, board: dict, shot: dict) -> tuple[dict, dict, str]:
    backend = WanGPCliBackend(wangp_dir=tmp_path / "no-wangp", work_dir=tmp_path / "work")
    queue = tmp_path / "work" / "shots" / f"{shot['id']}-a1.wangp.json"
    backend.export_queue(shot, board, queue)
    settings = json.loads(queue.read_text(encoding="utf-8"))
    notes = json.loads(queue.with_name(queue.name.split(".")[0] + ".opsis-attachments.json").read_text(encoding="utf-8"))
    return settings, notes, ""


def test_i2v_without_image_start_falls_back_to_t2v(tmp_path: Path, capsys) -> None:
    project = tmp_path / "project"
    project.mkdir()
    board = _board([_shot("shot-001", persona=None)])
    prepared, _ = prepare_board(board, storyboard_dir=project)
    settings, notes, _ = _export(tmp_path, prepared, prepared["shots"][0])
    assert settings["model_type"] == "t2v_2_2"
    assert "image_start" not in settings
    assert "image_prompt_type" not in settings
    assert notes["image_start"] is None
    assert notes["model_fallback"] == {"from": "i2v_2_2", "to": "t2v_2_2", "reason": "no image_start"}
    assert any("falling back from i2v_2_2 -> t2v_2_2" in w for w in notes["warnings"])
    err = capsys.readouterr().err
    assert "[opsis] shot-001: no scene keyframe on disk; falling back from i2v_2_2 -> t2v_2_2" in err


def test_i2v_with_keyframe_stays_i2v(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "keyframes").mkdir(parents=True)
    (project / "keyframes" / "shot-001.png").write_bytes(PNG)
    board = _board([_shot("shot-001", persona=None)])
    prepared, _ = prepare_board(board, storyboard_dir=project)
    settings, notes, _ = _export(tmp_path, prepared, prepared["shots"][0])
    assert settings["model_type"] == "i2v_2_2"
    assert settings["image_start"].endswith("keyframes/shot-001.png")
    assert settings["image_prompt_type"] == "S"
    assert "model_fallback" not in notes


SKIP_WARNING = (
    "persona face_sheet is a multi-panel reference sheet; skipping as direct "
    "video image_start (generate per-shot keyframe first)"
)


def test_persona_shot_without_keyframe_skips_face_sheet_and_falls_back_to_t2v(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    persona_dir = _cache_persona(tmp_path / "cache", "claudia")
    assert (persona_dir / "face.png").is_file()
    project = tmp_path / "project"
    project.mkdir()
    board = _board(
        [_shot("shot-032", persona="claudia")],
        persona="claudia",
    )
    prepared, report = prepare_board(board, storyboard_dir=project)
    assert report["personas"]["claudia"]["found"] is True
    settings, notes, _ = _export(tmp_path, prepared, prepared["shots"][0])
    assert notes["image_start"] is None
    assert notes["image_start_source"] is None
    assert SKIP_WARNING in notes["warnings"]
    assert settings["model_type"] == "t2v_2_2"
    assert "image_start" not in settings
    assert "image_refs" not in settings
    assert "face.png" not in json.dumps(settings)
    # The persona identity still reaches the prompt.
    assert "dark bob" in settings["prompt"]
    assert notes["model_fallback"] == {"from": "i2v_2_2", "to": "t2v_2_2", "reason": "no image_start"}
    err = capsys.readouterr().err
    assert "[opsis] shot-032: no scene keyframe on disk; falling back from i2v_2_2 -> t2v_2_2" in err


def test_persona_lipsync_shot_without_keyframe_falls_back_to_t2v(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache", "claudia")
    project = tmp_path / "project"
    project.mkdir()
    board = _board([_shot("shot-032", persona="claudia", mode="s2v", lip_sync=True, model="wan2.2-s2v-14b")])
    prepared, _ = prepare_board(board, storyboard_dir=project)
    backend = WanGPCliBackend(wangp_dir=tmp_path / "no-wangp", work_dir=tmp_path / "work")
    backend.quality = "draft"
    queue = tmp_path / "work" / "shots" / "shot-032-a1.wangp.json"
    backend.export_queue(prepared["shots"][0], prepared, queue)
    settings = json.loads(queue.read_text(encoding="utf-8"))
    notes = json.loads(queue.with_name("shot-032-a1.opsis-attachments.json").read_text(encoding="utf-8"))
    assert notes["image_start"] is None
    assert SKIP_WARNING in notes["warnings"]
    assert settings["model_type"] == "t2v_2_2"
    for leaked in ("image_start", "image_refs", "audio_guide", "audio_prompt_type", "video_prompt_type", "image_prompt_type"):
        assert leaked not in settings, leaked
    assert "face.png" not in json.dumps(settings)
    assert settings["fps"] == 16
    assert settings["force_fps"] == "16"
    assert settings["resolution"] == "832x480"
    assert settings["num_inference_steps"] == 12
    assert settings["video_length"] == 81
    assert "dark bob" in settings["prompt"]
    assert notes["model_fallback"] == {"from": "infinitetalk", "to": "t2v_2_2", "reason": "no image_start"}
    err = capsys.readouterr().err
    assert "[opsis] shot-032: no scene keyframe on disk; falling back from infinitetalk -> t2v_2_2" in err
    from opsis.backends import wangp_qa_expectations

    expected = wangp_qa_expectations(prepared["shots"][0], prepared, "draft")
    assert expected["expected_fps"] == 16.0
    assert expected["expected_duration_s"] == 81 / 16.0


def test_persona_lipsync_shot_with_keyframe_stays_infinitetalk(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache", "claudia")
    project = tmp_path / "project"
    (project / "keyframes").mkdir(parents=True)
    (project / "keyframes" / "shot-032.png").write_bytes(PNG)
    board = _board([_shot("shot-032", persona="claudia", mode="s2v", lip_sync=True, model="wan2.2-s2v-14b")])
    prepared, _ = prepare_board(board, storyboard_dir=project)
    settings, notes, _ = _export(tmp_path, prepared, prepared["shots"][0])
    assert settings["model_type"] == "infinitetalk"
    assert [Path(p).name for p in settings["image_refs"]] == ["shot-032.png"]
    assert settings["video_prompt_type"] == "KI"
    assert settings["fps"] == 25
    assert "model_fallback" not in notes
    assert notes["image_start_source"] == "shot keyframe_image"


def test_persona_i2v_shot_with_keyframe_stays_i2v(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPSIS_CACHE_DIR", str(tmp_path / "cache"))
    _cache_persona(tmp_path / "cache", "claudia")
    project = tmp_path / "project"
    (project / "keyframes").mkdir(parents=True)
    (project / "keyframes" / "shot-032.png").write_bytes(PNG)
    board = _board([_shot("shot-032", persona="claudia")], persona="claudia")
    prepared, _ = prepare_board(board, storyboard_dir=project)
    settings, notes, _ = _export(tmp_path, prepared, prepared["shots"][0])
    assert settings["model_type"] == "i2v_2_2"
    assert settings["image_start"].endswith("keyframes/shot-032.png")
    assert "model_fallback" not in notes


def test_ti2v_without_image_stays_ti2v(tmp_path: Path) -> None:
    shot = _shot("shot-001", model="wan2.2-ti2v-5b")
    shot["_attachments"] = {}
    settings = wangp_settings_for_shot(shot, _board([shot]), quality="draft")
    assert settings["model_type"] == "ti2v_2_2"
    assert "image_start" not in settings


def test_retry_hint_is_not_stacked() -> None:
    shot = {
        "seed": 18200,
        "motion_prompt": "Very slow macro push-in toward the open frame. The ember LED flickers once.",
        "composed_prompt": "Very slow macro push-in toward the open frame. The ember LED flickers once.",
    }
    first = _adjust_failed_shot(shot, 1, ["BLACK_FRAMES"])
    second = _adjust_failed_shot(first, 2, ["BLACK_FRAMES"])
    third = _adjust_failed_shot(second, 3, ["BLACK_FRAMES"])
    assert first["motion_prompt"].count(HINT) == 1
    assert second["motion_prompt"].count(HINT) == 1
    assert third["motion_prompt"].count(HINT) == 1
    assert third["composed_prompt"].lower().count("visible lighting, readable subject.") == 1
    assert second["seed"] != first["seed"]


def _clip(path: Path, source: str, vf: str | None = None) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", source, "-t", "2"]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend(["-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)])
    subprocess.run(cmd, check=True, capture_output=True)
    return path


def test_black_frames_still_fail_and_dark_noir_with_highlight_passes(tmp_path: Path) -> None:
    black = evaluate_shot(_clip(tmp_path / "black.mp4", "color=c=black:s=320x180:r=16"))
    near = evaluate_shot(_clip(tmp_path / "near.mp4", "color=c=0x040404:s=320x180:r=16"))
    assert "BLACK_FRAMES" in black["failure_codes"], black
    assert "BLACK_FRAMES" in near["failure_codes"], near

    led = _clip(
        tmp_path / "led.mp4",
        "color=c=0x08080a:s=320x180:r=16",
        "geq=lum='if(between(X,140+4*N,158+4*N)*between(Y,80,98),200,lum(X,Y))':cb=128:cr=128",
    )
    noir = evaluate_shot(led)
    assert "BLACK_FRAMES" not in noir["failure_codes"], noir
    assert noir["frames"]["mean_luma"] < 16
