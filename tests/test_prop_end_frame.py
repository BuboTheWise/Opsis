"""Start and end keyframes for hero prop video shots."""

from __future__ import annotations

from pathlib import Path

from opsis.backends import wangp_settings_for_shot
from opsis.schema import SchemaError, validate_storyboard
import pytest

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board() -> dict:
    return {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 832,
        "height": 480,
        "duration_s": 5.0,
    }


def _shot(tmp_path: Path, **extra) -> dict:
    start = tmp_path / "shot-001.png"
    start.write_bytes(PNG)
    shot = {
        "id": "shot-001",
        "seed": 1,
        "duration_s": 5.0,
        "mode": "i2v",
        "model": "wan2.2-i2v-a14b",
        "motion_prompt": "slow camera move",
        "keyframe_prompt": "a lantern on the table",
        "props": [{"id": "lantern", "role": "hero"}],
        "_attachments": {"image_start": str(start)},
        "_attachment_notes": {},
        "_opsis": {"storyboard_dir": str(tmp_path)},
    }
    shot.update(extra)
    return shot


def test_hero_shot_with_end_keyframe_uses_se(tmp_path: Path) -> None:
    end = tmp_path / "keyframes"
    end.mkdir()
    (end / "shot-001-end.png").write_bytes(PNG)
    shot = _shot(tmp_path)
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings["model_type"] == "i2v_2_2"
    assert settings["image_prompt_type"] == "SE"
    assert settings["image_end"].endswith("shot-001-end.png")
    assert shot["_attachment_notes"]["prop_end_frame"] is True


def test_missing_end_keyframe_stays_s(tmp_path: Path) -> None:
    shot = _shot(tmp_path)
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings["image_prompt_type"] == "S"
    assert "image_end" not in settings
    assert shot["_attachment_notes"]["prop_end_frame"] is False


def test_non_hero_stays_s(tmp_path: Path) -> None:
    end = tmp_path / "keyframes"
    end.mkdir()
    (end / "shot-001-end.png").write_bytes(PNG)
    shot = _shot(tmp_path, props=[{"id": "lantern", "role": "supporting"}])
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings["image_prompt_type"] == "S"
    assert "image_end" not in settings


def test_model_without_end_image_stays_s(tmp_path: Path) -> None:
    end = tmp_path / "keyframes"
    end.mkdir()
    (end / "shot-001-end.png").write_bytes(PNG)
    shot = _shot(tmp_path)
    settings = wangp_settings_for_shot(shot, _board(), quality="draft")
    assert settings["image_prompt_type"] == "S"
    assert "image_end" not in settings


def test_continuation_v_and_ve_unchanged(tmp_path: Path) -> None:
    end = tmp_path / "keyframes"
    end.mkdir()
    (end / "shot-001-end.png").write_bytes(PNG)
    shot = _shot(tmp_path)
    shot["_chained_scene"] = True
    shot["_continuation"] = {"mode": "video", "video_source": "/tmp/prev.mp4"}
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings["image_prompt_type"] == "V"
    assert "image_end" not in settings
    shot["_continuation"] = {
        "mode": "video",
        "video_source": "/tmp/prev.mp4",
        "image_end": str(end / "shot-001-end.png"),
        "use_image_end": True,
    }
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings["image_prompt_type"] == "VE"


def test_lipsync_unchanged(tmp_path: Path) -> None:
    end = tmp_path / "keyframes"
    end.mkdir()
    (end / "shot-001-end.png").write_bytes(PNG)
    shot = _shot(tmp_path, lip_sync=True, mode="s2v", model="wan2.2-s2v-14b")
    settings = wangp_settings_for_shot(shot, _board(), quality="final")
    assert settings.get("image_prompt_type") != "SE"
    assert shot["_attachment_notes"]["prop_end_frame"] is False


def test_end_keyframe_must_be_string() -> None:
    board = _board()
    board["shots"] = [{
        "id": "shot-001",
        "start_s": 0.0,
        "end_s": 5.0,
        "duration_s": 5.0,
        "seed": 1,
        "mode": "i2v",
        "end_keyframe": 3,
    }]
    with pytest.raises(SchemaError, match="end_keyframe"):
        validate_storyboard(board)
