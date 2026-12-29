"""Prop reference background removal in keyframe settings."""

from __future__ import annotations

from pathlib import Path

import pytest

from opsis.keyframes import keyframe_settings
from opsis.schema import SchemaError, validate_storyboard

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _board(**extra) -> dict:
    board = {
        "schema": "opsis-storyboard/1",
        "duration_s": 5.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "shots": [{
            "id": "shot-001",
            "start_s": 0.0,
            "end_s": 5.0,
            "duration_s": 5.0,
            "seed": 1,
            "mode": "i2v",
            "keyframe_prompt": "a lantern on the table",
            "motion_prompt": "slow camera move",
        }],
    }
    board.update(extra)
    return board


def _shot_with_prop(tmp_path: Path, *, persona: bool) -> tuple[dict, dict]:
    prop = tmp_path / "lantern.png"
    prop.write_bytes(PNG)
    shot = {
        "id": "shot-001",
        "seed": 1,
        "keyframe_prompt": "a lantern on the table",
        "motion_prompt": "slow camera move",
        "prop_images": [str(prop)],
    }
    if persona:
        portrait = tmp_path / "portrait.png"
        portrait.write_bytes(PNG)
        shot["_opsis"] = {"persona": "lead", "portrait": str(portrait)}
    return shot, _board()


def test_persona_and_prop_removes_background(tmp_path: Path) -> None:
    shot, board = _shot_with_prop(tmp_path, persona=True)
    settings = keyframe_settings(shot, board, storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 1


def test_prop_only_removes_background(tmp_path: Path) -> None:
    shot, board = _shot_with_prop(tmp_path, persona=False)
    settings = keyframe_settings(shot, board, storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 1


def test_persona_only_keeps_background(tmp_path: Path) -> None:
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(PNG)
    shot = {
        "id": "shot-001",
        "seed": 1,
        "keyframe_prompt": "a person at a table",
        "motion_prompt": "slow camera move",
        "_opsis": {"persona": "lead", "portrait": str(portrait)},
    }
    settings = keyframe_settings(shot, _board(), storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 0


def test_storyboard_false_disables_removal(tmp_path: Path) -> None:
    shot, board = _shot_with_prop(tmp_path, persona=True)
    board["prop_ref_remove_background"] = False
    settings = keyframe_settings(shot, board, storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 0


def test_env_zero_overrides_storyboard_true(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shot, board = _shot_with_prop(tmp_path, persona=False)
    board["prop_ref_remove_background"] = True
    monkeypatch.setenv("OPSIS_PROP_REF_REMOVE_BG", "0")
    settings = keyframe_settings(shot, board, storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 0


def test_env_one_overrides_storyboard_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shot, board = _shot_with_prop(tmp_path, persona=False)
    board["prop_ref_remove_background"] = False
    monkeypatch.setenv("OPSIS_PROP_REF_REMOVE_BG", "1")
    settings = keyframe_settings(shot, board, storyboard_dir=tmp_path)
    assert settings["remove_background_images_ref"] == 1


def test_storyboard_field_must_be_boolean() -> None:
    validate_storyboard(_board(prop_ref_remove_background=False))
    with pytest.raises(SchemaError, match="prop_ref_remove_background"):
        validate_storyboard(_board(prop_ref_remove_background="no"))
