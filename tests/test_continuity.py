"""Continuity prompt rules and opsis lint."""

from __future__ import annotations

import json
from pathlib import Path

from opsis.cli import main
from opsis.continuity import lint_storyboard
from opsis.storyboard import prepare_board


def _board(shot: dict) -> dict:
    base = {
        "id": "shot-001",
        "start_s": 0.0,
        "end_s": 6.0,
        "duration_s": 6.0,
        "seed": 1,
        "mode": "i2v",
        "lip_sync": False,
        "keyframe_prompt": "medium shot of Claudia at the bench",
        "motion_prompt": "Slow push-in. Claudia watches the ember.",
    }
    base.update(shot)
    return {
        "schema": "opsis-storyboard/1",
        "duration_s": 6.0,
        "fps": 24,
        "width": 160,
        "height": 96,
        "persona": "claudia",
        "look": "obsidian-trench",
        "custom_looks": {
            "obsidian-trench": "a matte-black trench coat, a thin black headset microphone at her cheek",
        },
        "shots": [base],
    }


def test_non_s2v_strips_singing_and_keeps_lips_closed(tmp_path: Path) -> None:
    board = _board({"motion_prompt": "Claudia sings throughout the vocal, mouth opens wide."})
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, persona="claudia")
    text = prepared["shots"][0]["composed_prompt"].lower()
    assert "sings" not in text
    assert "singing" not in text
    assert "lips closed" in text
    assert "open mouth" in prepared["shots"][0]["composed_negative_prompt"]


def test_s2v_may_describe_singing(tmp_path: Path) -> None:
    board = _board({
        "mode": "s2v",
        "lip_sync": True,
        "motion_prompt": "Claudia sings, mouth opens with the vocal.",
    })
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, persona="claudia")
    assert "sings" in prepared["shots"][0]["composed_prompt"].lower()


def test_headset_and_single_persona_rules(tmp_path: Path) -> None:
    board = _board({})
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, persona="claudia")
    shot = prepared["shots"][0]
    assert "one headset microphone" in shot["composed_prompt"]
    assert "only one woman" in shot["composed_prompt"]
    neg = shot["composed_negative_prompt"]
    for phrase in ("second microphone", "handheld microphone", "mic stand", "moustache", "facial hair", "twins", "duplicate person", "clone"):
        assert phrase in neg


def test_prop_handoff_and_bible_prop_and_grip(tmp_path: Path) -> None:
    refs = tmp_path / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "knife-side.png").write_bytes(b"knife")
    (tmp_path / "props" / "props.json").write_text(json.dumps({
        "schema": "opsis-props/2",
        "props": {
            "fixed-blade-knife": {
                "name": "fixed-blade knife",
                "tier": "hero",
                "canonical_refs": [{"path": "references/knife-side.png", "angle": "side"}],
                "states": {
                    "worn": {
                        "prompt": "a single sheathed knife worn horizontally",
                        "grip": "wears the knife on the belt",
                        "ref_key": "side",
                        "negative_prompt": "multiple blades",
                    }
                },
            }
        },
    }), encoding="utf-8")
    board = _board({
        "props_bible": "props/props.json",
        "props": [{"id": "fixed-blade-knife", "state": "worn"}],
        "prop_handoff": {"giver": "the lead", "receiver": "the neighbor", "prop": "a lit lantern"},
        "prop_grips": "holds the iron by the handle",
        "keyframe_prompt": "the lead holds a soldering iron",
        "background_extras": True,
    })
    board["props_bible"] = "props/props.json"
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, persona="claudia")
    shot = prepared["shots"][0]
    assert "the lead gives a lit lantern to the neighbor, the neighbor keeps it" in shot["composed_prompt"]
    assert "a single sheathed knife worn horizontally" in shot["composed_prompt"]
    assert "holds the iron by the handle" in shot["composed_prompt"]
    assert "multiple blades" in shot["composed_negative_prompt"]
    assert "handing it back" in shot["composed_negative_prompt"]
    assert "morphing props" in shot["composed_negative_prompt"]
    assert any("knife-side.png" in str(p) for p in shot["prop_images"])


def test_legacy_prop_flags_warn_and_keep_listed_images(tmp_path: Path) -> None:
    refs = tmp_path / "props" / "references"
    refs.mkdir(parents=True)
    (refs / "crossdraw-knife.jpg").write_bytes(b"knife")
    story = tmp_path / "tracks" / "song" / "video" / "cut"
    story.mkdir(parents=True)
    listed = ["../../../../props/references/crossdraw-knife.jpg"]
    board = _board({
        "uses_knife": True,
        "knife_visible": True,
        "prop_images": listed,
        "keyframe_prompt": "a single sheathed knife worn horizontally",
    })
    prepared, _ = prepare_board(board, storyboard_dir=story, persona="claudia")
    assert prepared["shots"][0]["prop_images"] == listed
    from opsis.continuity import lint_warnings
    from opsis.keyframes import resolve_prop_images

    found, missing = resolve_prop_images(prepared["shots"][0], story)
    assert missing == []
    assert found == [(refs / "crossdraw-knife.jpg").resolve()]
    (story / "keyframes").mkdir()
    (story / "keyframes" / "shot-001.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
        )
    )
    assert lint_storyboard(board, storyboard_dir=story) == []
    assert any("deprecated" in item for item in lint_warnings(board, storyboard_dir=story))


def test_legacy_flags_do_not_invent_a_prop_reference(tmp_path: Path) -> None:
    board = _board({
        "uses_knife": True,
        "knife_visible": True,
        "knife_reference": "props/references/missing-crossdraw.jpg",
        "keyframe_prompt": "a single sheathed knife worn horizontally",
    })
    (tmp_path / "keyframes").mkdir()
    (tmp_path / "keyframes" / "shot-001.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
        )
    )
    assert lint_storyboard(board, storyboard_dir=tmp_path) == []
    prepared, _ = prepare_board(board, storyboard_dir=tmp_path, persona="claudia")
    assert not prepared["shots"][0].get("prop_images")


def test_lint_prescriptive_errors(tmp_path: Path) -> None:
    board = _board({
        "motion_prompt": "Claudia sings as she works beside two neighbors.",
        "keyframe_prompt": "Claudia and two neighbors, a knife on the bench, soldering iron in hand",
    })
    errors = lint_storyboard(board, storyboard_dir=tmp_path)
    joined = "\n".join(errors)
    assert "must not describe singing" in joined
    assert "background_extras" in joined
    assert "uses_knife" not in joined
    path = tmp_path / "shots.json"
    path.write_text(json.dumps(board), encoding="utf-8")
    assert main(["lint", str(path), "--json"]) == 1

    clean = _board({})
    (tmp_path / "keyframes").mkdir()
    (tmp_path / "keyframes" / "shot-001.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000d4944415478da63fcffff3f0300050001a5f645400000000049454e44ae426082"
        )
    )
    assert lint_storyboard(clean, storyboard_dir=tmp_path) == []
    path.write_text(json.dumps(clean), encoding="utf-8")
    assert main(["lint", str(path)]) == 0
