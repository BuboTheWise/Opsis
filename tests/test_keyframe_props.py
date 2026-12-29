"""Keyframe prop references, indexed instructions, and the reference cap."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.keyframes import keyframe_settings

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
)


def _project(tmp_path: Path) -> tuple[Path, dict]:
    story = tmp_path / "story"
    refs = story / "props" / "references"
    refs.mkdir(parents=True)
    for name in ("knife.png", "lantern.png", "mug.png"):
        (refs / name).write_bytes(PNG)
    bible = {
        "schema": "opsis-props/2",
        "props": {
            "fixed-blade-knife": {
                "name": "fixed-blade knife",
                "tier": "hero",
                "canonical_refs": [{"path": "references/knife.png", "angle": "side"}],
                "states": {
                    "held": {
                        "prompt": "a fixed-blade knife held in the right hand",
                        "grip": "grips the knife by the handle",
                        "ref_key": "side",
                        "negative_prompt": "extra knife",
                    }
                },
            },
            "lantern": {
                "name": "lantern",
                "tier": "supporting",
                "canonical_refs": ["references/lantern.png"],
                "states": {"resting": {"prompt": "a lantern on the table"}},
            },
            "mug": {
                "name": "mug",
                "tier": "background",
                "canonical_refs": ["references/mug.png"],
            },
        },
    }
    (story / "props" / "props.json").write_text(json.dumps(bible), encoding="utf-8")
    board = {
        "schema": "opsis-storyboard/1",
        "fps": 24,
        "width": 160,
        "height": 96,
        "props_bible": "props/props.json",
        "negative_prompt": "text",
    }
    return story, board


def _shot(**extra) -> dict:
    shot = {
        "id": "shot-001",
        "seed": 1,
        "keyframe_prompt": "a person at a workbench",
        "motion_prompt": "slow camera move across the bench",
        "props": [
            {"id": "lantern", "state": "resting"},
            {"id": "fixed-blade-knife", "state": "held", "role": "hero"},
        ],
    }
    shot.update(extra)
    return shot


def test_indexed_instructions_and_hero_order(tmp_path: Path) -> None:
    story, board = _project(tmp_path)
    portrait = story / "portrait.png"
    portrait.write_bytes(PNG)
    shot = _shot()
    shot["_opsis"] = {"persona": "lead", "portrait": str(portrait)}
    settings = keyframe_settings(shot, board, storyboard_dir=story)
    refs = settings["image_refs"]
    assert refs[0] == str(portrait.resolve())
    assert refs[1].endswith("knife.png")
    assert refs[2].endswith("lantern.png")
    assert "Image 2 shows fixed-blade knife (held): match its silhouette and colors." in settings["prompt"]
    assert "Image 3 shows lantern (resting): match its silhouette and colors." in settings["prompt"]
    assert "grips the knife by the handle" in settings["prompt"]
    assert "extra knife" in settings["negative_prompt"]
    assert "slow camera move" not in settings["prompt"]


def test_instruction_numbers_without_persona(tmp_path: Path) -> None:
    story, board = _project(tmp_path)
    settings = keyframe_settings(_shot(), board, storyboard_dir=story)
    assert settings["image_refs"][0].endswith("knife.png")
    assert "Image 1 shows fixed-blade knife (held)" in settings["prompt"]
    assert "Image 2 shows lantern (resting)" in settings["prompt"]


def test_cap_drops_third_prop_and_skips_body_sheet(tmp_path: Path) -> None:
    story, board = _project(tmp_path)
    portrait = story / "portrait.png"
    body = story / "body.png"
    portrait.write_bytes(PNG)
    body.write_bytes(PNG)
    shot = _shot(
        keyframe_prompt="full-length view of a person at a workbench",
        props=[
            {"id": "fixed-blade-knife", "state": "held", "role": "hero"},
            {"id": "lantern", "state": "resting"},
            {"id": "mug"},
        ],
    )
    shot["_opsis"] = {"persona": "lead", "portrait": str(portrait), "reference_sheet": str(body)}
    settings = keyframe_settings(shot, board, storyboard_dir=story)
    assert len(settings["image_refs"]) == 3
    assert str(body.resolve()) not in settings["image_refs"]
    assert shot["_opsis"]["prop_refs_dropped"] == ["mug"]


def test_motion_prompt_appended_only_without_keyframe_prompt(tmp_path: Path) -> None:
    story, board = _project(tmp_path)
    shot = _shot(keyframe_prompt="", props=[])
    settings = keyframe_settings(shot, board, storyboard_dir=story)
    assert "slow camera move across the bench" in settings["prompt"]
